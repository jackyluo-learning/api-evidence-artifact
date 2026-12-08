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

MODEL_ID = "google/gemma-3-4b-it"
REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
SEEDS = (2167464750, 2899209285, 592642898)
ARMS = ("M_E00", "M_E10", "M_E01")
PILOT_SHA = "5b4f071d4c62e4e950bf3c5abe186181e8d4b087342e89d8a6cce68f8ad4e09a"
CORE_SHA = "960c00e8e03e1fa54ab3dcd5787dfb5bcaffac9e251291d1310a36d66bf455b2"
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
    return load_module("gemma_o7_pinned_pilot",Path(__file__).with_name("gemma_pilot_worker.py"),PILOT_SHA)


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
    require(value.get("schema")=="gemma-o7-execution-config-v1","Unknown/unfrozen O7 config schema")
    require(value.get("model_id")==MODEL_ID and value.get("model_revision")==REVISION,"O7 model pin drift")
    require(value.get("original_behavior_source_sha256")==OLD_SOURCE_PINS["experiments/prompt_interventions/score.py"],"Original O7 caller pin missing")
    require(value.get("replicate_seeds")=={str(i+1):s for i,s in enumerate(SEEDS)} and value.get("behavior_seed_base")==10232026,"Original O7 seed map drift")
    require(value.get("union_inputs")==1146 and value.get("natural_outputs")==2292 and value.get("old_readouts")==2292
      and value.get("three_candidate_scoring") is False and value.get("geometry_search") is False,"O7 scope expanded")
    require(value.get("generation")=={"method":"original_custom_greedy","max_new_tokens":32,"stop_ids":[1,106],"use_cache":True},"O7 decode changed")
    require(value.get("inference")=={"full_official_wrapper":True,"prepare_model_for_kbit_training":False,
      "load_order":["M_E00","M_E10","M_E01"],"all_parameters_frozen":True,"NF4":True,"double_quant":True,
      "dtype":"bfloat16","attention":"sdpa","call_order":["explicit_embedding","old_label_readout","custom_greedy32"]},"Original inference loading/call contract drift")
    require(value.get("formal_validator_sha256")==sha(Path(formal.__file__)),"Formal validator source not frozen in O7 config")


def validate_admission(args, common):
    admission=read(common.pin_file({"path":str(args.admission),"sha256":args.admission_sha}))
    require(admission.get("schema")=="gemma-o7-admission-v1" and admission.get("runtime_ready") is True
      and admission.get("dispatch_enabled") is True and admission.get("scope")=="O5_O7_nine_models"
      and admission.get("phase") in ("o7","o7_probe") and admission.get("replicate")==args.replicate
      and admission.get("attempt_id")==args.attempt_id and admission.get("output")==str(args.output),"O7 admission missing/wrong intent")
    require(args.mode != "execute" or admission["phase"] == "o7", "Wrong scientific O7 phase")
    require(args.mode != "inference-probe" or (admission["phase"] == "o7_probe" and args.replicate == 1),
            "Engineering inference probe is fixed first replicate, not an extra model sweep")
    require(admission.get("model_id")==MODEL_ID and admission.get("model_revision")==REVISION,"Wrong O7 admitted model")
    checked={str(common.pin_file(x).resolve()):x["sha256"] for x in admission["source_pins"]}
    own=Path(__file__).resolve();formal_path=own.with_name("gemma_formal_worker.py")
    for name in (own.name,"gemma_runtime_core.py","gemma_formal_worker.py","gemma_pilot_worker.py","compatibility_cpu_gemma.py","compatibility_cpu.py"):
        require(str(own.with_name(name)) in checked,"O7 source release omits a runtime dependency")
    require(checked[str(own.with_name("gemma_runtime_core.py"))]==CORE_SHA and checked[str(own.with_name("gemma_pilot_worker.py"))]==PILOT_SHA,"Core/pilot drift")
    formal=load_module("gemma_o7_formal_validator",formal_path,checked[str(formal_path)])
    require("admission" in inspect.signature(formal.validate_training_terminal).parameters,
            "Formal endpoint validator has not implemented cross-source/input/finite admission; refuse GPU")
    scientific_config=read(common.pin_file(admission["config"]));formal.validate_config(scientific_config)
    config=read(common.pin_file(admission["o7_config"]));validate_config(config,formal)
    release=read(common.pin_file(admission["source_release"]))
    require(release.get("code_commit")==admission.get("code_commit") and release.get("source_clean") is True,"Clean O7 release missing")
    require(re.fullmatch(r"[0-9a-f]{40}",admission["code_commit"]),"Invalid clean source commit")
    checkout=Path(admission["source_checkout"])
    require(checkout.is_absolute() and checkout.is_dir() and own.is_relative_to(checkout.resolve()),"Worker outside admitted source checkout")
    for name in (own.name,"gemma_runtime_core.py","gemma_formal_worker.py","gemma_pilot_worker.py","compatibility_cpu_gemma.py","compatibility_cpu.py"):
        relative=str(own.with_name(name).relative_to(checkout.resolve()))
        require(subprocess.run(["git","ls-files","--error-unmatch","--",relative],cwd=checkout,capture_output=True).returncode==0,
                "O7 executable source not tracked in clean release")
    require(subprocess.check_output(["git","rev-parse","HEAD"],cwd=checkout,text=True).strip()==admission["code_commit"]
      and not subprocess.check_output(["git","status","--porcelain"],cwd=checkout,text=True).strip(),"O7 execution checkout dirty/drifted")
    cpu=common.verify_cpu_gate(admission)
    tolerance=formal.verify_pilot(admission,common)
    resource_args=SimpleNamespace(phase=admission["phase"],seed=SEEDS[args.replicate-1],arm="MIXED_O7",
      purpose="scientific" if admission["phase"]=="o7" else "engineering_probe")
    work_key="%s:%s:%s:%s" % (resource_args.phase,resource_args.purpose,resource_args.seed,resource_args.arm)
    require(hasattr(formal,"expected_work_plan") and work_key in formal.expected_work_plan(),
            "O7 inference-probe engineering work/reservations not implemented and frozen in whole-budget plan; refuse GPU")
    budget=formal.verify_budget(admission,resource_args)
    # This invokes actual terminal/Slurm/member/trajectory/LoRA+AdamW finite verification for all nine.
    training_admission=read(common.pin_file(admission["formal_training_admission"]))
    require(training_admission.get("schema")=="gemma-formal-admission-v1"
      and training_admission.get("model_id")==MODEL_ID and training_admission.get("model_revision")==REVISION,
      "Original formal training admission missing")
    for field in ("config","environment_lock","O5_manifest"):
        require(training_admission[field]["sha256"]==admission[field]["sha256"],"O7 changed original training config/environment/data")
    for field in ("reproduction_acceptance_revision","pilot_failure_evidence_audit","score_tolerance_review"):
        require(training_admission.get(field)==admission.get(field) and admission.get(field),
                "O7 changed/omitted original independent statistical acceptance scope/evidence: "+field)
    # Add only the post-training integrity reference to a validation view; never mutate the original artifact.
    training_context={**training_admission,"all_nine_training_integrity":admission["all_nine_training_integrity"]}
    formal.verify_all_nine({"admission":training_context})
    formal.verify_full_technical_training_review(admission)
    formal.verify_full_technical_O5_review(admission)
    closure=read(common.pin_file(admission["all_nine_training_integrity"]))
    bindings={}
    for item in closure["models"]:
        # Full terminal/member/finite verification already ran once for all nine; reread the same pinned receipt only.
        receipt=read(common.pin_file(item["binding"]["receipt"]));result=receipt["result"]
        endpoint=result["endpoint_checkpoint"]
        checkpoint=Path(endpoint["path"])
        require(checkpoint.is_absolute() and checkpoint.is_dir(),"Endpoint checkpoint path invalid")
        manifest=read(checkpoint/"manifest.json")
        common.verify_members(checkpoint,manifest,{"state.pt","adapter/adapter_model.safetensors","adapter/adapter_config.json"})
        bindings[(item["seed"],item["arm"])]=dict(adapter=checkpoint/"adapter",receipt=receipt,result=result)
    for relative,expected in OLD_SOURCE_PINS.items():
        require(sha(contained(Path(admission["dependency_root"]),relative))==expected,"Original O7 method source drift")
    ordered,inventory=load_union(admission["dependency_root"])
    environment=read(common.pin_file(admission["environment_lock"]))
    require(environment["python_version"]==platform.python_version(),"Python version drift")
    for name in ("torch","transformers","tokenizers","peft","bitsandbytes","accelerate","huggingface-hub"):
        require(importlib.metadata.version(name)==environment["packages"][name],"O7 runtime package drift: "+name)
    snapshot=Path(admission["model_snapshot"]["path"])
    model_manifest=read(common.pin_file(admission["model_snapshot"]["manifest"]))
    require(model_manifest.get("schema")=="gemma_original_snapshot_manifest_v1" and model_manifest.get("model_id")==MODEL_ID
      and model_manifest.get("model_revision")==REVISION and model_manifest.get("full_native_vision_and_text_retained") is True,"Original model snapshot identity drift")
    common.verify_members(snapshot,model_manifest,common.REQUIRED_MODEL_FILES)
    dev_pin=common.pin_file(admission["fixed_development_queries"])
    O5=read(common.pin_file(admission["O5_manifest"]))
    require(admission["O5_manifest"]["sha256"]==O5_SHA,"Original O5 dev source manifest drift")
    entries={x["path"]:x for x in O5["files"]}
    require(entries["development/M_E00-queries.jsonl"]["sha256"]==admission["fixed_development_queries"]["sha256"],"Parity input not original fixed dev list")
    development=common.rows(dev_pin);require(len(development)==560,"Parity development input inventory changed")
    inference_review=None
    if admission["phase"]=="o7":
        probe,probe_root,probe_seen=formal.verify_attempt(admission["o7_inference_probe"],expected_phase="o7_probe",expected_purpose="engineering_probe")
        require(probe.get("schema")=="gemma-o7-worker-receipt-v1" and probe.get("worker_sha256")==sha(__file__)
          and probe["result"].get("inference_probe_only") is True and probe["result"].get("natural_outputs")==0,"Actual dedicated inference probe missing")
        require("native_parity_probe.json" in probe_seen,"Inference raw parity artifact not SHA covered")
        parity=read(probe_root/"native_parity_probe.json")
        require(parity.get("passed") is True and parity.get("training_state_unchanged") is True
          and parity.get("full_model_state_unchanged") is True,"Inference-loader parity/preservation failed")
        inference_review=read(common.pin_file(admission["o7_inference_numerical_review"]))
        require(inference_review.get("schema")=="gemma-o7-inference-parity-review-v1" and inference_review.get("reviewed") is True
          and inference_review.get("core_sha256")==CORE_SHA and inference_review.get("worker_sha256")==sha(__file__)
          and inference_review.get("probe_receipt_sha256")==admission["o7_inference_probe"]["receipt"]["sha256"]
          and inference_review.get("category_agreement")=="exact","Independent inference numerical review not bound to actual probe")
        for field in ("max_logits_absolute_drift","max_logits_relative_drift"):
            bound=inference_review.get(field)
            require(type(bound) in (int,float) and math.isfinite(bound) and bound>=0,"Invalid inference numerical bound")
            require(all(x[field]<=bound for x in parity["head"]),"Actual inference probe exceeds reviewed bound")
    return dict(admission=admission,formal=formal,config=config,cpu=cpu,tolerance=tolerance,budget=budget,environment=environment,
      snapshot=snapshot,ordered=ordered,inventory=inventory,bindings=bindings,development=development,inference_review=inference_review)


def freeze(peft):
    peft.eval()
    for parameter in peft.parameters():parameter.requires_grad_(False)
    require(not any(p.requires_grad for p in peft.parameters()),"O7 inference parameter still trainable")


def load_inference_model(gate, core, seed):
    """Original O7 evaluation loader: deliberately NO kbit-training preparation."""
    import torch
    from transformers import Gemma3ForConditionalGeneration,BitsAndBytesConfig
    from peft import PeftModel
    torch.cuda.synchronize();base_started=time.monotonic()
    base,info=Gemma3ForConditionalGeneration.from_pretrained(str(gate["snapshot"]),local_files_only=True,
       quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                                            bnb_4bit_compute_dtype=torch.bfloat16),
       device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa",trust_remote_code=False,output_loading_info=True)
    coverage=core.validate_loading_info(base,info)
    require(type(base).__name__=="Gemma3ForConditionalGeneration" and len(base.model.language_model.layers)==34,"Wrong full native Gemma model")
    native=core.cpu_module();spec=native.module_config_inventory(read(gate["snapshot"]/"config.json"),base.config.to_dict())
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
    vision_calls={"vision":0,"projector":0}
    def reject(name):
        def hook(_module,_args):
            vision_calls[name]+=1
            raise RuntimeError("Vision forward prohibited in text-only O7")
        return hook
    full.model.vision_tower.register_forward_pre_hook(reject("vision"))
    full.model.multi_modal_projector.register_forward_pre_hook(reject("projector"))
    return peft,full,{"model_id":MODEL_ID,"model_revision":REVISION,"loader":"full native wrapper; original O7 inference path",
      "prepare_model_for_kbit_training":False,"base_checkpoint_loading_coverage":coverage,"adapter_names":list(ARMS),
      "all_parameters_frozen":True,"language_LoRA_modules":56,"loaded_adapter_value_checks":adapter_checks,
      "timing_primitives":[
        {"kind":"model_loads","wall_seconds":base_seconds,"completed_units":1,
         "shape_key":"gemma-o7-inference-full-wrapper-NF4-bf16","synchronized":True},
        {"kind":"adapter_loads","wall_seconds":adapter_seconds,"completed_units":3,
         "shape_key":"gemma-o7-three-adapter-loads-with-exact-value-checks","synchronized":True}],"vision_forward_guard_installed":True,"vision_calls":vision_calls,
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
    core=load_module("gemma_o7_core",Path(__file__).with_name("gemma_runtime_core.py"),CORE_SHA)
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
      "shape_key":"gemma-o7-inference-fixed-first-development-native-parity","synchronized":True,
      "scientific_natural_outputs":0,"engineering_greedy_outputs":2})
    require(parity["passed"],"O7 inference native parity failed")
    if args.mode=="inference-probe":
        after=core.full_model_hash(peft)
        require(before==after,"Inference engineering probe changed weights")
        return {"inference_probe_only":True,"natural_outputs":0,"O7_old_readout_calls":0,
          "engineering_parity_probe":parity,"engineering_probe_generated_outputs":2,
          "weights_unchanged":True,"replicate":args.replicate,"training_seed":seed,
          "whole_study_dispatch_allowed_by_this_receipt_alone":False}
    review=gate["inference_review"]
    for field in ("max_logits_absolute_drift","max_logits_relative_drift"):
        require(all(x[field]<=review[field] for x in parity["head"]),"Current inference parity exceeds frozen reviewed bound")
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
            generated,timing=core.greedy(model,embeddings,[1,106],ids=ids,max_new=32,
                                       guard=lambda:require(not stopped(),"O7 stopped during greedy"))
            parsed=core.parse_generated(encoder.tokenizer,generated,[1,106])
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
    return {"status":"planned_not_frozen; no actual O7 admission/results", "CLI":"--mode inspect-inputs|validate|inference-probe|execute --dependency-root ABS --output ABS_NEW [--admission ABS --admission-sha SHA --replicate 1|2|3 --attempt-id ID]",
      "admission_schema":"gemma-o7-admission-v1","requires_actual_gates":["all four original terminal pilot attempts and Slurm accounting, original FAILED/result={} preserved",
       "reproduction_acceptance_revision and complete fail-aware CPU audit bound to independent actual statistical review",
       "independently reviewed score tolerance","whole measured projection and parent reservation","all nine finite complete training checkpoints",
       "clean independent source release","dedicated inference-loader head/cache parity and independent bounds"],
      "input_count":1146,"output_count":2292,"O7_three_candidate_scoring":False,
      "formal_validator_API":"validate_training_terminal(..., admission=original_training_admission); verify_all_nine; verify_pilot; verify_budget; own strict clean-checkout/package gates",
      "missing_or_unfrozen_fields_fail_closed":True,
      "current_known_blocker":"actual four-phase pilot/numerical/whole-budget and all-nine training proofs remain mandatory; latest formal helper/API must be independently reviewed and pinned in this new source release","source_pins":OLD_SOURCE_PINS}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("inspect-inputs","validate","inference-probe","execute"))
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
            if args.mode in ("execute","inference-probe"):
                provisional=read(common.pin_file({"path":str(args.admission),"sha256":args.admission_sha}))
                formal_pin=next(x for x in provisional["source_pins"] if Path(x["path"]).name=="gemma_formal_worker.py")
                deadline_formal=load_module("o7_actual_deadline_formal",formal_pin["path"],formal_pin["sha256"])
                deadline=deadline_formal.actual_parent_deadline(args,120);common.write(args.output/"actual_parent_deadline.json",deadline)
            gate=validate_admission(args,common);common.write(args.output/"input_inventory.json",gate["inventory"])
            if args.mode in ("execute","inference-probe"):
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
    common.write(args.output/"receipt.json",{"schema":"gemma-o7-worker-receipt-v1","mode":args.mode,"replicate":args.replicate,
      "model_id":MODEL_ID,"model_revision":REVISION,"admission_sha256":args.admission_sha,
      "phase":("o7_probe" if args.mode=="inference-probe" else "o7"),
      "purpose":("engineering_probe" if args.mode=="inference-probe" else "scientific"),
      "slurm_job_id":os.environ.get("SLURM_JOB_ID"),"passed":passed,"result":result,"failure":error,"worker_sha256":sha(__file__),"completed_utc":utc(),
      "artifact_manifest_sha256":sha(args.output/"artifact_manifest.json"),"wall_seconds_observed":time.monotonic()-started,
      "allocated_GPU_seconds":None,"allocated_CPU_seconds":None,"Slurm_parent_reconciliation_required":args.mode in ("execute","inference-probe"),
      "whole_study_delivery_complete":False})
    return 0 if passed else 2


if __name__=="__main__":raise SystemExit(main())
