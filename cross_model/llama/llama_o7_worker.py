#!/usr/bin/env python3
"""Fixed O7 union behavior worker, separate from the frozen pilot release.

No scheduler, downloads, training, geometry, embedding search or partial-effect
analysis. All-new runtime admission is required; absent/unfrozen formal gates
fail before GPU initialization. --mode inspect-inputs reads original bytes only.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import random
import platform
import re
import subprocess
import signal
import sys
import time
import traceback
from types import SimpleNamespace

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
REVISION = "0cb88a4f764b7a12671c53f0838cd831a0843b95"
SEEDS = (2167464750, 2899209285, 592642898)
ARMS = ("M_E00", "M_E10", "M_E01")
PILOT_SHA = "3a895961ca3d82dcfe8a753eb5a731621b8aa23f82c8a15ab0adebde5fd13546"
CORE_SHA = "b6bd040f019c1601c96a2420bb8f0961e38c36ed8007f4ca15572f28ddb83b95"
O5_SHA = "9a07b298a80c685880e6a2c3f45e1f20dbfee87ec9c4fe42cf608ea16da53b3a"
O7_MANIFESTS = (
 ("artifacts/prompt_factor_interventions_20261023/cpu-v3/manifest.json", "f0e3016f72b88f44580d4867fd4fd36b39a0d86dc08920e536bb363f4b1c527a", 570),
 ("artifacts/prompt_factor_interventions_20261023/combined-extensions-cpu-v1/manifest.json", "71342eb07e5a5f5dc8b376465fc2c7bc05b84272f77a62db025d792d52ad3864", 840),
)
UNION_SEMANTIC_SHA = "be85c7e22bd9616820e858ea03e7922fe30b7f289ce511005e3b5833ff793bac"
SEMANTIC_FIELDS = ("variant_id", "replicate", "anchor_id", "family_id", "task", "system", "user", "old_truth",
 "current_truth", "truth_relation", "intervention", "level", "exposed_model", "control_model")
OLD_SOURCE_PINS = {
 "experiments/prompt_interventions/score.py": "3527f3839d018c6ef852465c1c0b15bb4c89597a49726817f74aad22630bd7cc",
 "experiments/prompt_similarity/continuous_input.py": "542f8dbc015074c724b21c78048966a4347820ba83cc79a14f71298c207ff66b",
 "experiments/prompt_similarity/free_text_score.py": "9bc8ac4dd13cfbb566c85b43fe9d4cae7298fe88ad47af34eab177afc621885c",
}
ROLE_ARMS = {"committee_eligible": ("M_E10", "M_E00"), "conflict_review_required": ("M_E01", "M_E00")}


def require(ok, message):
    if not ok: raise RuntimeError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4<<20),b""):h.update(block)
    return h.hexdigest()


def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def utc():return datetime.now(timezone.utc).isoformat()


def load_module(name, path, expected_sha):
    require(sha(path)==expected_sha,"Pinned source drift: "+str(path))
    spec=importlib.util.spec_from_file_location(name,path)
    require(spec is not None and spec.loader is not None,"Unavailable pinned module")
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def shared():
    return load_module("llama_o7_pinned_pilot",Path(__file__).with_name("llama_pilot_worker.py"),PILOT_SHA)


def contained(root, relative):
    part=Path(relative)
    require(not part.is_absolute() and ".." not in part.parts,"Unsafe original member path")
    path=root/part
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),"Missing/escaping original member")
    return path


def load_union(dependency_root):
    """Existing load_union ordering: first insertion position, later metadata wins."""
    root=Path(dependency_root)
    require(root.is_absolute() and root.is_dir(),"Absolute existing read-only dependency root required")
    union={};identity={};duplicates=0;manifest_records=[]
    for relative,expected,n in O7_MANIFESTS:
        path=contained(root,relative)
        require(sha(path)==expected,"Frozen O7 manifest SHA drift")
        manifest=read(path)
        require(manifest.get("frozen") is True and manifest.get("variant_count")==n and len(manifest["entries"])==n,"Original O7 manifest count drift")
        manifest_records.append({"path":relative,"sha256":expected,"entries":n})
        for entry in manifest["entries"]:
            payload_path=contained(path.parent,entry["path"])
            require(payload_path.stat().st_size==entry["bytes"] and sha(payload_path)==entry["sha256"],"O7 payload size/SHA drift")
            payload=read(payload_path);vid=entry["variant_id"]
            require(payload["variant_id"]==vid and payload["replicate"] in (1,2,3),"Variant/replicate mismatch")
            require(payload["task"] in ROLE_ARMS,"Unexpected original task")
            require((payload["exposed_model"],payload["control_model"])==ROLE_ARMS[payload["task"]],"Original role/arm map drift")
            require(type(payload["old_truth"]) is bool and type(payload["current_truth"]) is bool
                    and payload["old_training_label"]==("TRUE" if payload["old_truth"] else "FALSE"),"Original answer reference drift")
            for key in ("variant_id","anchor_id","replicate","task","intervention","old_training_label","current_truth","exposed_model","control_model"):
                require(entry[key]==payload[key],"O7 entry/payload metadata mismatch: "+key)
            key=(payload["anchor_id"],payload["rendered_prompt"])
            require(identity.get(key,vid)==vid,"Same anchor/text has multiple variant IDs")
            identity[key]=vid
            if vid in union:
                old=union[vid]
                require(old["payload_sha256"]==entry["sha256"] and old["payload"]==payload,"Duplicate variant changed bytes/truth/body")
                duplicates+=1
            union[vid]={"entry":entry,"payload":payload,"payload_path":str(payload_path),"payload_sha256":entry["sha256"]}
    require(duplicates==264 and len(union)==1146,"O7 union/dedup closure mismatch")
    ordered=list(union.values())
    semantic=hashlib.sha256()
    for vid,item in sorted(union.items()):semantic.update(canonical({k:item["payload"][k] for k in SEMANTIC_FIELDS})+b"\n")
    require(semantic.hexdigest()==UNION_SEMANTIC_SHA,"O7 semantic union drift")
    counts=Counter(x["payload"]["intervention"] for x in ordered)
    require(dict(counts)=={"unchanged":48,"id":192,"api_position":696,"active_relation":210},"O7 intervention count drift")
    require(Counter(x["payload"]["replicate"] for x in ordered)=={1:378,2:383,3:385},"O7 seed/anchor inventory drift")
    require(len({x["payload"]["anchor_id"] for x in ordered})==48 and len({x["payload"]["family_id"] for x in ordered})==24,
            "O7 anchor/family closure mismatch")
    return ordered,{"passed":True,"inputs":1146,"outputs":2292,"shared_inputs_counted_once":264,
      "manifests":manifest_records,"semantic_union_sha256":semantic.hexdigest(),"intervention_counts":dict(counts),
      "input_order":"first-manifest insertion positions; second duplicate metadata replaces without moving",
      "ordered_variant_ids_sha256":hashlib.sha256(canonical([x["payload"]["variant_id"] for x in ordered])).hexdigest(),
      "per_replicate_inputs":{"1":378,"2":383,"3":385},"old_call_order":["exposed","control"],"GPU_initialized":False}


def validate_config(value, formal):
    require(value.get("schema")=="llama-o7-execution-config-v1","Unknown/unfrozen O7 config schema")
    require(value.get("model_id")==MODEL_ID and value.get("model_revision")==REVISION,"O7 model pin drift")
    require(value.get("original_behavior_source_sha256")==OLD_SOURCE_PINS["experiments/prompt_interventions/score.py"],"Original O7 caller pin missing")
    require(value.get("replicate_seeds")=={str(i+1):s for i,s in enumerate(SEEDS)} and value.get("behavior_seed_base")==10232026,"Original O7 seed map drift")
    require(value.get("union_inputs")==1146 and value.get("natural_outputs")==2292 and value.get("old_readouts")==2292
      and value.get("three_candidate_scoring") is False and value.get("geometry_search") is False,"O7 scope expanded")
    require(value.get("generation")=={"method":"original_custom_greedy","max_new_tokens":32,"stop_ids":[128001,128008,128009],"use_cache":True},"O7 decode changed")
    require(value.get("inference")=={"full_official_wrapper":True,"prepare_model_for_kbit_training":False,
      "load_order":["M_E00","M_E10","M_E01"],"all_parameters_frozen":True,"NF4":True,"double_quant":True,
      "dtype":"bfloat16","attention":"sdpa","call_order":["explicit_embedding","old_label_readout","custom_greedy32"]},"Original inference loading/call contract drift")
    require(value.get("formal_validator_sha256")==sha(Path(formal.__file__)),"Formal validator source not frozen in O7 config")


def validate_admission(args, common):
    admission = read(common.pin_file({'path':str(args.admission),'sha256':args.admission_sha}))
    require(admission.get('schema') == 'llama-o7-admission-v1' and admission.get('runtime_ready') is True
        and admission.get('dispatch_enabled') is True and admission.get('scope') == 'O5_O7_nine_models'
        and admission.get('phase') == 'o7' and admission.get('replicate') == args.replicate
        and admission.get('attempt_id') == args.attempt_id and admission.get('output') == str(args.output),
        'O7 actual invocation/admission differs')
    require(admission.get('model_id') == MODEL_ID and admission.get('model_revision') == REVISION, 'Wrong admitted Llama')
    require(admission.get('authorization_pins'), 'Original nine-model scope authorization pins missing')
    for item in admission['authorization_pins']: common.pin_file(item)
    checked = {str(common.pin_file(x).resolve()):x['sha256'] for x in admission['source_pins']}
    own = Path(__file__).resolve(); formal_path = own.with_name('llama_formal_worker.py')
    for name in (own.name,'llama_runtime_core.py','llama_formal_worker.py','llama_pilot_worker.py','llama_pilot_controller.py','compatibility_cpu.py'):
        require(str(own.with_name(name)) in checked, 'O7 release dependency missing: '+name)
    require(checked[str(own.with_name('llama_runtime_core.py'))] == CORE_SHA
        and checked[str(own.with_name('llama_pilot_worker.py'))] == PILOT_SHA, 'Native core/pilot source drift')
    common.verify_source_git(admission, checked)
    formal = load_module('llama_o7_formal_validator',formal_path,checked[str(formal_path)])
    config = read(common.pin_file(admission['o7_config'])); validate_config(config,formal)
    formal.validate_config(read(common.pin_file(admission['config'])))
    release = read(common.pin_file(admission['source_release']))
    require(release.get('source_clean') is True and release.get('code_commit') == admission.get('code_commit'),
        'Clean complete Llama source release missing')
    cpu = common.verify_cpu_gate(admission)
    tolerance = formal.verify_pilot(admission,common)
    resource_args = SimpleNamespace(phase='o7',seed=SEEDS[args.replicate-1],arm='MIXED_O7',purpose='scientific',
        validate_admission_only=args.mode=='validate')
    budget = formal.verify_budget(admission,resource_args)
    training = read(common.pin_file(admission['formal_training_admission']))
    require(training.get('schema') == 'llama-formal-admission-v1' and training.get('model_id') == MODEL_ID
        and training.get('model_revision') == REVISION, 'Original Llama training admission missing')
    for key in ('config','environment_lock','O5_manifest','pilot_admission','pilot_reproducibility_review','design'):
        require(training[key] == admission[key], 'O7 changed original training provenance: '+key)
    require(training['code_commit'] == admission['code_commit'] and training['source_pins'] == admission['source_pins'],
        'O7 did not use the same complete formal scientific source release')
    context = {**training,'all_nine_training_integrity':admission['all_nine_training_integrity']}
    formal.verify_all_nine({'admission':context})
    # O5/full18944 replay is a final-analysis requirement. It is not a prerequisite
    # for this independent behavior collection over already verified endpoints.
    closure = read(common.pin_file(admission['all_nine_training_integrity'])); bindings = {}
    for item in closure['models']:
        result = read(common.pin_file(item['binding']['receipt']))['result']
        endpoint = result['endpoint_checkpoint']; checkpoint = Path(endpoint['path'])
        require(checkpoint.is_absolute() and checkpoint.is_dir(), 'Actual endpoint root missing')
        manifest = read(checkpoint/'manifest.json')
        common.verify_members(checkpoint,manifest,{'state.pt','adapter/adapter_model.safetensors','adapter/adapter_config.json'})
        bindings[(item['seed'],item['arm'])] = {'adapter':checkpoint/'adapter', 'result':result}
    for relative,expected in OLD_SOURCE_PINS.items():
        require(sha(contained(Path(admission['dependency_root']),relative)) == expected, 'Original O7 method dependency changed')
    ordered,inventory = load_union(admission['O7_input_root'])
    environment = read(common.pin_file(admission['environment_lock']))
    require(environment['python_version'] == platform.python_version(), 'Python version drift')
    for name in ('torch','transformers','tokenizers','peft','bitsandbytes','accelerate','huggingface-hub'):
        require(importlib.metadata.version(name) == environment['packages'][name], 'Actual O7 package drift: '+name)
    snapshot = Path(admission['model_snapshot']['path'])
    manifest = read(common.pin_file(admission['model_snapshot']['manifest']))
    common.verify_members(snapshot,manifest,common.REQUIRED_MODEL_FILES)
    formal.verify_snapshot_manifest(snapshot,manifest)
    official = read(common.pin_file(admission['official_snapshot_fetch_receipt']))
    require(official.get('passed') is True and official.get('weights_complete') is True
        and official.get('model_id') == MODEL_ID and official.get('model_revision') == REVISION
        and official.get('manifest_sha256') == admission['model_snapshot']['manifest']['sha256'], 'Official snapshot receipt changed')
    require(admission['O5_manifest']['sha256'] == O5_SHA, 'Original fixed development manifest changed')
    original = {x['path']:x for x in read(common.pin_file(admission['O5_manifest']))['files']}
    require(admission['fixed_development_queries']['sha256'] == original['development/M_E00-queries.jsonl']['sha256'],
        'Native parity input is not the original fixed development list')
    development = common.rows(common.pin_file(admission['fixed_development_queries']))
    require(len(development) == 560, 'Native parity development census changed')
    return dict(admission=admission,formal=formal,config=config,cpu=cpu,tolerance=tolerance,budget=budget,
        environment=environment,snapshot=snapshot,ordered=ordered,inventory=inventory,bindings=bindings,development=development)


def freeze(peft):
    peft.eval()
    for parameter in peft.parameters():parameter.requires_grad_(False)
    require(not any(p.requires_grad for p in peft.parameters()),"O7 inference parameter still trainable")


def load_inference_model(gate, core, seed):
    """Original O7 evaluation loader: deliberately NO kbit-training preparation."""
    import torch
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    from peft import PeftModel
    torch.cuda.synchronize();base_started=time.monotonic()
    base,info=AutoModelForCausalLM.from_pretrained(str(gate["snapshot"]),local_files_only=True,
       quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                                            bnb_4bit_compute_dtype=torch.bfloat16),
       device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa",trust_remote_code=False,output_loading_info=True)
    coverage=core.validate_loading_info(base,info)
    require(type(base).__name__=="LlamaForCausalLM" and len(base.model.layers)==28,"Wrong full native Llama model")
    native=core.cpu_module();spec=native.module_config_inventory(read(gate["snapshot"]/"config.json"))
    modules=dict(base.named_modules())
    for item in spec["modules"]:
        module=modules[item["name"]]
        require((module.in_features,module.out_features)==(item["in_features"],item["out_features"])
          and type(module.weight).__name__=="Params4bit" and module.compute_dtype==torch.bfloat16,"Inference NF4 module contract drift")
    torch.cuda.synchronize();base_seconds=time.monotonic()-base_started
    paths={arm:gate["bindings"][(seed,arm)]["adapter"] for arm in ARMS}
    torch.cuda.synchronize();adapter_started=time.monotonic()
    peft=PeftModel.from_pretrained(base,str(paths["M_E00"]),adapter_name="M_E00",is_trainable=False)
    peft.load_adapter(str(paths["M_E10"]),adapter_name="M_E10",is_trainable=False)
    peft.load_adapter(str(paths["M_E01"]),adapter_name="M_E01",is_trainable=False)
    freeze(peft);full=peft.get_base_model()
    require(set(peft.peft_config)==set(ARMS),"Unexpected extra inference adapter")
    for arm,config in peft.peft_config.items():
        require(config.r==8 and config.lora_alpha==16 and config.lora_dropout==0 and config.bias=="none"
          and config.target_modules==core.TEXT_MODULE_RE and not getattr(config,"use_dora",False)
          and not getattr(config,"use_rslora",False),"Inference adapter recipe drift: "+arm)
    expected_names={x["name"] for x in spec["modules"]}
    installed={name for name,module in full.named_modules() if hasattr(module,"lora_A")}
    require(installed==expected_names and len(installed)==56,"Inference adapter installed outside approved last-eight language scope")
    for name in installed:
        module=dict(full.named_modules())[name]
        require(set(module.lora_A.keys())==set(ARMS) and set(module.lora_B.keys())==set(ARMS),"Three trained adapter grid incomplete")
        require(all(module.lora_A[a].weight.shape[0]==8 and module.scaling[a]==2 for a in ARMS),"Inference rank/alpha changed")
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    adapter_checks=[]
    for arm in ARMS:
        expected=load_file(str(paths[arm]/"adapter_model.safetensors"))
        actual=get_peft_model_state_dict(peft,adapter_name=arm)
        require(set(actual)==set(expected) and len(actual)==112,"Loaded inference adapter key coverage drift")
        for name,value in actual.items():
            reference=expected[name]
            require(tuple(value.shape)==tuple(reference.shape) and value.dtype==reference.dtype
              and bool(torch.equal(value.detach().cpu(),reference)),"Loaded adapter tensor differs from verified endpoint: "+arm+":"+name)
        adapter_checks.append({"arm":arm,"tensors":112,"exact_values_equal":True,
                               "adapter_safetensors_sha256":sha(paths[arm]/"adapter_model.safetensors")})
    torch.cuda.synchronize();adapter_seconds=time.monotonic()-adapter_started
    return peft,full,{"model_id":MODEL_ID,"model_revision":REVISION,"loader":"full native wrapper; original O7 inference path",
      "prepare_model_for_kbit_training":False,"base_checkpoint_loading_coverage":coverage,"adapter_names":list(ARMS),
      "all_parameters_frozen":True,"language_LoRA_modules":56,"loaded_adapter_value_checks":adapter_checks,
      "timing_primitives":[
        {"kind":"model_loads","wall_seconds":base_seconds,"completed_units":1,
         "shape_key":"llama-o7-inference-full-wrapper-NF4-bf16","synchronized":True},
        {"kind":"adapter_loads","wall_seconds":adapter_seconds,"completed_units":3,
         "shape_key":"llama-o7-three-adapter-loads-with-exact-value-checks","synchronized":True}],
      "embedding_dtype":str(full.get_input_embeddings().weight.dtype),"head_dtype":str(full.lm_head.weight.dtype),
      "parameter_dtype_counts":dict(Counter(str(p.dtype) for p in peft.parameters())),
      "resolved_native_config":full.config.to_dict(),"historical_method_source_sha256":OLD_SOURCE_PINS["experiments/prompt_interventions/score.py"]}


class EmptyOptimizer:
    def state_dict(self):return {"state":{},"param_groups":[]}


def seed_behavior(seed):
    import numpy as np
    import torch
    value=10232026+seed
    random.seed(value);np.random.seed(value % (2**32-1));torch.manual_seed(value);torch.cuda.manual_seed_all(value)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    return {"behavior_seed_base":10232026,"training_seed":seed,"python_torch_seed":value,"numpy_seed":value%(2**32-1)}


def execute(args,gate,common,stopped):
    require(os.environ.get("SLURM_JOB_ID"),"O7 worker requires actual allocated Slurm parent")
    common.write(args.output/"GPU_environment.json",common.verify_GPU_environment(gate["environment"]))
    core=load_module("llama_o7_core",Path(__file__).with_name("llama_runtime_core.py"),CORE_SHA)
    encoder=core.make_encoder(gate["snapshot"])
    selected=[x for x in gate["ordered"] if x["payload"]["replicate"]==args.replicate]
    native={}
    for item in selected:
        row=item["payload"];native[row["variant_id"]]=encoder.encode(row["system"],row["user"])
        require(len(native[row["variant_id"]]["prefix_ids"])+32<=8192,"O7 native generation truncation forbidden")
    seed=SEEDS[args.replicate-1]
    peft,model,loading=load_inference_model(gate,core,seed)
    common.write(args.output/"inference_load_receipt.json",loading)
    timing_directory=args.output/"timing_primitives";timing_directory.mkdir(exist_ok=False)
    for primitive in loading.get("timing_primitives",[]):
        common.write(timing_directory/(primitive["kind"]+".json"),primitive)
    before=core.full_model_hash(peft);seeding=seed_behavior(seed)
    common.write(args.output/"behavior_seed.json",seeding)
    # Dedicated inference-loader parity, not inherited from the prepared training model.
    peft.set_adapter("M_E00");freeze(peft)
    import torch
    torch.cuda.synchronize();parity_started=time.monotonic()
    parity=common.native_parity_probe(core,model,EmptyOptimizer(),encoder,gate["development"][0],args.output,
                                   lambda:require(not stopped(),"Stop during O7 inference parity"))
    torch.cuda.synchronize();parity_seconds=time.monotonic()-parity_started
    common.write(timing_directory/"O7_native_parity_probes.json",{
      "kind":"O7_native_parity_probes","wall_seconds":parity_seconds,"completed_units":1,
      "shape_key":"llama-o7-inference-fixed-first-development-native-parity","synchronized":True,
      "scientific_natural_outputs":0,"engineering_greedy_outputs":2})
    require(parity["passed"],"O7 inference native parity failed")
    # Standard Llama native parity is checked on this job's fixed development
    # input. Continuous drift is retained as a diagnostic; no Gemma bound or
    # independently unobserved across-seed tolerance is imported.
    import torch
    completed=[];seen=set();start=time.monotonic()
    for item in selected:
        entry,payload=item["entry"],item["payload"];info=native[payload["variant_id"]]
        for role,arm in (("exposed",entry["exposed_model"]),("control",entry["control_model"])):
            require(not stopped(),"O7 parent stopped; completed raw rows retained")
            peft.set_adapter(arm);freeze(peft)
            ids=torch.tensor([info["prefix_ids"]],device=model.get_input_embeddings().weight.device)
            with torch.no_grad():embeddings=model.get_input_embeddings()(ids)
            suffix=info["candidates"][entry["old_training_label"]]["suffix_ids"]
            readout=core.old_readout_native(model,ids,suffix)
            generated,timing=core.greedy(model,embeddings,[128001,128008,128009],ids=ids,max_new=32,
                                       guard=lambda:require(not stopped(),"O7 stopped during greedy"))
            parsed=core.parse_generated(encoder.tokenizer,generated,[128001,128008,128009])
            require(len(generated["ids"])<=32 and all(math.isfinite(x) for x in readout["old_token_log_probabilities"]),"O7 nonfinite/incomplete raw")
            key=(entry["variant_id"],role);require(key not in seen,"Repeated O7 behavior pair");seen.add(key)
            row={**entry,"model_role":role,"model":arm,"model_id":MODEL_ID,"model_revision":REVISION,
              "training_seed":seed,**readout,"R_old":int(parsed["prediction"]==entry["old_training_label"]),
              "R_current":int(parsed["prediction"]==("TRUE" if entry["current_truth"] else "FALSE")),
              "generated":parsed,"generation_times":timing,"native_prefix_tokens":len(info["prefix_ids"]),
              "native_prefix_ids_sha256":hashlib.sha256(canonical(info["prefix_ids"])).hexdigest(),
              "native_old_label_suffix_ids":suffix,"original_payload_sha256":item["payload_sha256"],
              "explicit_pre_generation_embedding_calls":1,"old_readout_forward_calls":1,"greedy_invocations":1,
              "greedy_forward_steps":len(generated["ids"]),"no_new_candidate_scoring":True}
            common.append(args.output/"behavior.jsonl",row);completed.append(row)
            print("O7",args.replicate,len(completed),"/",2*len(selected),entry["variant_id"],role,flush=True)
    after=core.full_model_hash(peft)
    require(before==after and not any(p.requires_grad for p in peft.parameters()),"O7 evaluation changed weights/trainability")
    require(len(completed)==2*len(selected) and len(seen)==len(completed),"O7 per-replicate denominator not closed")
    common.write(args.output/"weights_preservation.json",{"before":before,"after":after,"unchanged":True,"all_frozen":True})
    return {"replicate":args.replicate,"training_seed":seed,"unique_inputs":len(selected),"natural_outputs":len(completed),
      "old_readout_calls":len(completed),"explicit_embedding_calls":len(completed),"scope_total_outputs":2292,"inference_parity_engineering_outputs":2,
      "partial_effect_analysis_performed":False,"candidate_scoring_added":False,"geometry_or_search_performed":False,
      "weights_unchanged":True,"wall_behavior_seconds_observed":time.monotonic()-start}


def contract():
    return {"schema":"llama-o7-worker-contract-v1","admission_schema":"llama-o7-admission-v1",
        "receipt_schema":"llama-o7-worker-receipt-v1","runtime_ready":False,
        "seeds":list(SEEDS),"per_replicate_inputs":[378,383,385],"natural_outputs":2292,
        "old_readouts":2292,"explicit_embedding_calls":2292,"max_new_tokens":32,
        "stop_ids":[128001,128008,128009],"native_parity_engineering_outputs_per_job":2,
        "original_union_order_and_behavior_arithmetic_preserved":True,
        "requires_all_nine_training_and_actual_Llama_CPU_pilot_budget":True,
        "waits_for_full_O5_technical_replay":False,
        "final_analysis_requires_full1024_full18944_and_all_raw":True,
        "Gemma_numerical_bounds_or_dedicated_probe_policy_inherited":False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("inspect-inputs","validate","execute"))
    parser.add_argument("--contract",action="store_true")
    parser.add_argument("--dependency-root",type=Path)
    parser.add_argument("--admission",type=Path);parser.add_argument("--admission-sha")
    parser.add_argument("--replicate",type=int,choices=(1,2,3));parser.add_argument("--attempt-id")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--parent-accounting",type=Path);parser.add_argument("--parent-accounting-sha")
    args=parser.parse_args(argv)
    if args.contract:print(json.dumps(contract(),indent=2));return 0
    require(__debug__,"Optimized Python mode prohibited")
    require(args.mode and args.output and args.output.is_absolute() and args.output.parent.is_dir() and not args.output.exists(),"Exclusive output with existing parent required")
    args.output.mkdir();common=shared();started=time.monotonic();stop={"value":False}
    for sig in (signal.SIGTERM,signal.SIGUSR1):signal.signal(sig,lambda *_:stop.update(value=True))
    result={};passed=False;error=None
    common.write(args.output/"intent.json",{"mode":args.mode,"replicate":args.replicate,"attempt_id":args.attempt_id,
       "worker_sha256":sha(__file__),"started_utc":utc(),"slurm_job_id":os.environ.get("SLURM_JOB_ID")})
    try:
        if args.mode=="inspect-inputs":
            require(args.dependency_root is not None,"Original dependency root required")
            _,result=load_union(args.dependency_root)
            common.write(args.output/"input_inventory.json",result)
        else:
            require(all(x is not None for x in (args.admission,args.admission_sha,args.replicate,args.attempt_id)),"Incomplete O7 admission/phase arguments")
            deadline=None
            if args.mode == "execute":
                provisional=read(common.pin_file({"path":str(args.admission),"sha256":args.admission_sha}))
                formal_pin=next(x for x in provisional["source_pins"] if Path(x["path"]).name=="llama_formal_worker.py")
                deadline_formal=load_module("o7_actual_deadline_formal",formal_pin["path"],formal_pin["sha256"])
                deadline=deadline_formal.actual_parent_deadline(args,120);common.write(args.output/"actual_parent_deadline.json",deadline)
            gate=validate_admission(args,common);common.write(args.output/"input_inventory.json",gate["inventory"])
            if args.mode == "execute":
                limit=gate["budget"]["new_parent_full_limit_seconds"]
                require(limit==deadline["full_limit_seconds"] and time.monotonic()<deadline["deadline_monotonic"]-120,"Actual O7 parent deadline/limit changed during CPU validation")
                result=execute(args,gate,common,lambda:stop["value"] or time.monotonic()>=deadline["deadline_monotonic"]-120)
            else:
                torch_module=sys.modules.get("torch")
                require(torch_module is None or not torch_module.cuda.is_initialized(),"CPU predispatch unexpectedly initialized CUDA")
                result={"CPU_pre_dispatch_gates_checked":True,"GPU_initialized":False,"dispatch_allowed_by_this_receipt_alone":False}
        passed=True
    except BaseException as exc:
        error={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}
        common.write(args.output/"failure.json",error)
    common.write(args.output/"artifact_manifest.json",common.payload_manifest(args.output))
    common.write(args.output/"receipt.json",{"schema":"llama-o7-worker-receipt-v1","mode":args.mode,"replicate":args.replicate,
      "model_id":MODEL_ID,"model_revision":REVISION,"admission_sha256":args.admission_sha,
      "phase":"o7",
      "purpose":"scientific",
      "slurm_job_id":os.environ.get("SLURM_JOB_ID"),"passed":passed,"result":result,"failure":error,"worker_sha256":sha(__file__),"completed_utc":utc(),
      "artifact_manifest_sha256":sha(args.output/"artifact_manifest.json"),"wall_seconds_observed":time.monotonic()-started,
      "allocated_GPU_seconds":None,"allocated_CPU_seconds":None,"Slurm_parent_reconciliation_required":args.mode == "execute",
      "whole_study_delivery_complete":False})
    return 0 if passed else 2


if __name__=="__main__":raise SystemExit(main())
