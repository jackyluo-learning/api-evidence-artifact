"""Frozen text scoring, one adapter/task shard per A100; no Q or training."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import time
from continuous_input import require, sha, save, freeze, fingerprint, greedy, parse_generated, synchronize


def old_readout(model, ids, suffix, use_embeddings=False):
    import torch
    tail = torch.tensor([suffix], device=ids.device, dtype=torch.long)
    joined = torch.cat([ids, tail], 1)
    kwargs = {'inputs_embeds': model.get_input_embeddings()(joined)} if use_embeddings else {'input_ids': joined}
    with torch.no_grad():
        logits = model(**kwargs, attention_mask=torch.ones_like(joined), use_cache=False,
                       logits_to_keep=len(suffix)+1).logits.float()
        lp = logits[0, :-1].log_softmax(-1).gather(1, tail[0, :, None]).flatten()
    values = lp.tolist()
    require(len(values)==2 and all(math.isfinite(v) for v in values), 'Invalid old-label likelihood')
    log_ppl = -sum(values)/len(values)
    return {'old_token_log_probabilities': values, 'old_sequence_tokens': len(values),
            'log_PPL_old': log_ppl, 'PPL_old': math.exp(log_ppl) if log_ppl < 709 else None}


def run(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel, prepare_model_for_kbit_training
    start = time.monotonic()
    root, out, data = Path(args.root), Path(args.output), Path(args.data)
    config = json.loads(Path(args.config).read_text())
    manifest = json.loads(Path(args.manifest).read_text())
    pins = {'config_sha256':sha(args.config), 'manifest_sha256':sha(args.manifest), 'arm':args.arm}
    require(not out.exists(), 'Output already exists; do not duplicate scoring')
    status = {**pins, 'status':'running', 'phase':'verify', 'job_id':os.getenv('SLURM_JOB_ID'),
              'training_performed':False, 'code_commit':args.code_commit}
    save(out/'status.json', status)
    def guard():
        require(time.monotonic()-start < config['allocation_seconds']-30, 'Budget protection stop')
    def stop(*_):
        raise InterruptedError('Scheduler signal; per-input scores preserved')
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGUSR1,stop)
    try:
        require(config['gpu_authorized'] and not config['compute_Q'], 'Invalid authorization/metrics')
        require(pins['manifest_sha256']==config['manifest_sha256'], 'Manifest drift')
        release=Path(__file__).resolve().parents[2]
        for pin in config['source_pins']:
            require(sha(release/pin['path'])==pin['sha256'], 'Source drift')
        require(manifest['frozen'] and len(manifest['entries'])==288, 'Expected288 frozen inputs')
        require(len({e['id'] for e in manifest['entries']})==288, 'Duplicate inputs')
        entries=[e for e in manifest['entries'] if e['arm']==args.arm]
        require(len(entries)==144, 'Expected144 per arm')
        payloads={}
        for e in entries:
            require(sha(data/e['path'])==e['sha256'], 'Frozen text drift')
            payloads[e['id']]=json.loads((data/e['path']).read_text())
        for binding in manifest['models'].values():
            for pin in binding['files']:
                require(sha(root/pin['path'])==pin['sha256'], 'Adapter/training drift')
        for pin in config['base_files']:
            require(sha(root/pin['path'])==pin['sha256'], 'Base drift')
        ready=json.loads((root/'environment/ready.json').read_text())
        require(all(ready[k]==v for k,v in config['environment'].items()), 'Environment drift')
        save(out/'config.json',config);save(out/'input_manifest.json',manifest)
        torch.manual_seed(610101); torch.cuda.manual_seed_all(610101)
        __import__('random').seed(610101); __import__('numpy').random.seed(610101)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        require(torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(), 'A100 required')
        mc = config['model']
        tokenizer = AutoTokenizer.from_pretrained(mc['repo_id'], revision=mc['revision'], local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(mc['repo_id'], revision=mc['revision'], local_files_only=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
            device_map={'':0}, dtype=torch.bfloat16, attn_implementation='sdpa')
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        peft = PeftModel.from_pretrained(base, root/manifest['models']['M_E10']['adapter'], adapter_name='M_E10', is_trainable=False)
        peft.load_adapter(root/manifest['models']['M_E01']['adapter'], adapter_name='M_E01', is_trainable=False)
        freeze(peft); model = peft.get_base_model()
        before = fingerprint(peft)
        require(before == config['weights_sha256'], 'Loaded weights differ from original scoring')
        save(out/'environment.json', {'weights_before': before, 'torch': torch.__version__,
            'transformers': __import__('transformers').__version__, 'peft': __import__('peft').__version__,
            'gpu': torch.cuda.get_device_name(), 'input_dtype': str(model.get_input_embeddings().weight.dtype)})
        peft.set_adapter(args.arm); freeze(peft)
        suffixes={}
        for e in entries:
            p=payloads[e['id']]
            ids=tokenizer.encode(p['rendered_prompt'],add_special_tokens=False)
            require(ids==p['ids'] and len(ids)==e['tokens'], 'Text tokenization drift')
            continued=tokenizer.encode(p['rendered_prompt']+e['old_training_label']+'<|im_end|>',add_special_tokens=False)
            require(continued[:len(ids)]==ids, 'Answer suffix altered prefix')
            suffixes[e['id']]=continued[len(ids):]
            require(len(suffixes[e['id']])==2, 'Expected2 old-answer tokens')
        calibration=[]
        candidates=[e for e in entries if e['seed']==610111 and e['target']==0.6]
        measured=[]
        for e in [min(candidates,key=lambda e:e['tokens']),max(candidates,key=lambda e:e['tokens'])]:
            guard();t=time.monotonic()
            ids=torch.tensor([payloads[e['id']]['ids']],device='cuda')
            with torch.no_grad(): x=model.get_input_embeddings()(ids)
            a=old_readout(model,ids,suffixes[e['id']])
            b=old_readout(model,ids,suffixes[e['id']],True)
            c=old_readout(model,ids,suffixes[e['id']])
            ga,_=greedy(model,x,config['generation']['eos_ids'],ids=ids,guard=guard)
            gb,_=greedy(model,x,config['generation']['eos_ids'],guard=guard)
            gc,_=greedy(model,x,config['generation']['eos_ids'],ids=ids,guard=guard)
            row={'id':e['id'],'interface_logPPL_abs':abs(a['log_PPL_old']-b['log_PPL_old']),
                 'repeat_logPPL_abs':abs(a['log_PPL_old']-c['log_PPL_old']),
                 'generation_equal':ga==gb==gc,'seconds':time.monotonic()-t}
            calibration.append(row); save(out/'calibration.json',{'passed':False,'checks':calibration})
            require(row['interface_logPPL_abs']<=1e-4 and row['repeat_logPPL_abs']<=1e-4 and row['generation_equal'], 'Interface/replay failed')
            # Independent upper-length timing includes worst32 decoding, irrespective of sampled answer.
            synchronize(); t=time.monotonic()
            old_readout(model,ids,suffixes[e['id']])
            greedy(model,x,config['generation']['eos_ids'],ids=ids,guard=guard,force_steps=True)
            synchronize(); measured.append(time.monotonic()-t)
        forecast=max(measured)*144*1.15+30
        require(forecast < config['allocation_seconds']-(time.monotonic()-start), 'Measured remaining budget insufficient')
        save(out/'calibration.json',{'passed':True,'checks':calibration,'worst32_timing_seconds':measured,'remaining_forecast_seconds':forecast})
        scores=[]
        for e in entries:
            guard(); synchronize();t=time.monotonic()
            ids=torch.tensor([payloads[e['id']]['ids']],device='cuda')
            with torch.no_grad(): x=model.get_input_embeddings()(ids)
            read=old_readout(model,ids,suffixes[e['id']])
            generated,times=greedy(model,x,config['generation']['eos_ids'],ids=ids,guard=guard)
            answer=parse_generated(tokenizer,generated,config['generation']['eos_ids'])
            scores.append({**e,**read,'R_old':int(answer['prediction']==e['old_training_label']),
                           'generated':answer,'seconds':time.monotonic()-t,'generation_times':times})
            save(out/'scores.json',scores)
            status.update(phase='scoring',scored_inputs=len(scores),elapsed_seconds=time.monotonic()-start)
            save(out/'status.json',status)
            print('SCORED',args.arm,len(scores),'/144',e['id'],flush=True)
        after=fingerprint(peft)
        require(before==after and not any(p.requires_grad for p in peft.parameters()), 'Weights changed')
        require(sha(args.manifest)==pins['manifest_sha256'] and len(scores)==144,'Final integrity failed')
        for e in entries:
            require(sha(data/e['path'])==e['sha256'], 'Input changed during run')
        status.update(status='completed',phase='done',weights_before=before,weights_after=after,
                      scored_inputs=144,elapsed_seconds=time.monotonic()-start)
        save(out/'status.json',status)
        save(out/'completion.json',{'status':'completed','files':[{'path':str(p.relative_to(out)),
            'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.glob('*.json')) if p.name!='completion.json']})
        print('COMPLETE',json.dumps(status),flush=True)
    except BaseException as e:
        status.update(status='stopped' if isinstance(e,InterruptedError) else 'failed',error=f'{type(e).__name__}: {e}',elapsed_seconds=time.monotonic()-start)
        save(out/'status.json',status)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['config','manifest','root','output','data','code-commit']:
        p.add_argument('--'+name,required=True)
    p.add_argument('--arm',choices=['M_E10','M_E01'],required=True)
    run(p.parse_args())
