"""Pinned CPU environment and bounded pilot; main remains behind separate approval."""
from __future__ import annotations
from pathlib import Path
import importlib.metadata,json,math,os,random,shutil,signal,subprocess,time,uuid
from .common import *
from .scoring import candidate_tokens,score_one,CANDIDATES
from .prepare import train_records

def tokenizer_for():
 from transformers import AutoTokenizer
 b,_=configuration();print('TOKENIZER: fixed revision, no model weights',flush=True)
 t=AutoTokenizer.from_pretrained(b['model']['repo_id'],revision=b['model']['tokenizer_revision'],trust_remote_code=False,local_files_only=True);t.pad_token=t.eos_token
 return t

def environment(gpu=False):
 import torch
 b,_=configuration();pk={name:importlib.metadata.version(name) for name in ('torch','transformers','peft','bitsandbytes','accelerate','huggingface-hub','tokenizers')}
 expected=b['runtime']['expected_environment_reference']
 for name,key in [('torch','expected_torch'),('transformers','expected_transformers'),('peft','expected_peft'),('bitsandbytes','expected_bitsandbytes')]:
  require(pk[name].split('+')[0]==expected[key].split('+')[0],f'Runtime package mismatch: {name}')
 if gpu:
  require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Exactly one CUDA GPU required')
  name=torch.cuda.get_device_name(0);require('A100' in name and '80' in name,'Expected A10080GB')
 else:name=None
 lock=Path(os.environ.get('EXPOSURE_ENV_ROOT','/path/to/project/environment'))/'ready.json'
 info={'python':os.sys.version,'executable':os.sys.executable,'packages':pk,'gpu':name,'cuda':torch.version.cuda,'runtime_archive':read(lock) if lock.exists() else None,'lock_sha256':file_hash(lock) if lock.exists() else None,'actual_package_freeze':sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()),'captured_at':utc()}
 if gpu:info['driver']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
 return info

def cpu_environment_and_license():
 from huggingface_hub import hf_hub_download
 b,_=configuration();env=environment(False);out=output_root()
 write(out/'audits/environment_cpu.json',env)
 card=Path(hf_hub_download(b['model']['repo_id'],'README.md',revision=b['model']['revision'],local_files_only=False))
 text=card.read_text();import re
 match=re.search(r'^license:\s*([^\n]+)',text,re.MULTILINE)
 require(match is not None,'Pinned model card license missing')
 lic={'repo_id':b['model']['repo_id'],'revision':b['model']['revision'],'license_tag':match.group(1).strip(),'README_sha256':file_hash(card),'source':f"https://huggingface.co/{b['model']['repo_id']}/blob/{b['model']['revision']}/README.md",'use':'internal synthetic research, no third-party PII or public weights publication','verified_at':utc()}
 require(lic['license_tag'] in ('apache-2.0','mit'),'Model use license needs review before GPU')
 write(out/'audits/model_license.json',lic)
 (out/'audits/model_card.md').write_text(text)
 return env,lic

def seed_everything(bundle):
 import numpy as np,torch
 streams=bundle['streams'];random.seed(streams['python']);np.random.seed(streams['numpy']);torch.manual_seed(streams['torch_cpu']);torch.cuda.manual_seed_all(streams['torch_cuda'])
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True,warn_only=True)
 require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','cuBLAS workspace flag not set before startup')
 # Initialization uses the arm-shared adapter-init substream; dropout is disabled.
 torch.manual_seed(streams['adapter_init']);torch.cuda.manual_seed_all(streams['adapter_init'])

def load_model(base):
 import torch
 from transformers import AutoModelForCausalLM,BitsAndBytesConfig
 from peft import prepare_model_for_kbit_training,LoraConfig,get_peft_model
 quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
 model=AutoModelForCausalLM.from_pretrained(base['model']['repo_id'],revision=base['model']['revision'],local_files_only=True,trust_remote_code=False,quantization_config=quant,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa')
 model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False});c=base['training']['lora']
 model=get_peft_model(model,LoraConfig(r=c['rank'],lora_alpha=c['alpha'],lora_dropout=c['dropout'],bias=c['bias'],task_type='CAUSAL_LM',layers_to_transform=c['layers_to_transform'],target_modules=c['target_modules']))
 model.config.use_cache=False;return model

def parameter_hash(model):
 import hashlib
 h=hashlib.sha256()
 for name,p in model.named_parameters():
  if p.requires_grad:h.update(name.encode());h.update(p.detach().float().cpu().numpy().tobytes())
 return h.hexdigest()

def save_checkpoint(folder,model,optimizer,update,identity,cursor):
 import torch,numpy as np
 dest=folder/'checkpoints'/str(update);tmp=dest.with_name(dest.name+'.tmp');tmp.mkdir(parents=True,exist_ok=False)
 model.save_pretrained(tmp/'adapter',safe_serialization=True)
 state={'identity':identity,'update':update,'cursor':cursor,'optimizer':optimizer.state_dict(),'scheduler':None,'scaler':None,'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all()}}
 torch.save(state,tmp/'state.pt');write(tmp/'manifest.json',{'files':manifest(tmp),'update':update});tmp.rename(dest)
 periods=sorted([p for p in dest.parent.iterdir() if p.name.isdigit()],key=lambda p:int(p.name))
 for old in periods[:-2]:shutil.rmtree(old)
 return dest

def _check_code_and_data(base,pilot):
 gate=read(output_root()/'audits/cpu_gate.json')
 require(gate['passed'] and gate['token_audited'],'Full CPU/token gate missing; no GPU/model load')
 require(gate['source_hash']==source_hash(),'Source changed after CPU audit')
 require(gate['config_hash']==digest(base),'Config changed after CPU audit')
 require(gate['data_manifest_hash']==file_hash(output_root()/'data/manifest.json'),'Data manifest changed')
 for item in read(output_root()/'data/manifest.json')['files']:
  p=output_root()/'data'/item['path'];require(p.exists() and p.stat().st_size==item['bytes'] and file_hash(p)==item['sha256'],'Frozen data drift: '+item['path'])
 require(read(output_root()/'audits/model_license.json')['license_tag'] in ('apache-2.0','mit'),'License gate incomplete')
 dirty=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True)
 require(not dirty,'Remote execution checkout dirty')
 resolve=read(HOME/'configs/resolved/pilot.json' if pilot else HOME/'configs/resolved/main.json')
 expected=config_hash(base,'M_E00' if pilot else resolve['arm'],pilot)
 require(resolve['config_hash']==expected,'Resolved config hash mismatch')
 for section in ('model','training','data','evaluation','prompts','runtime','arms','pilot','execution','authorization'):
  require(resolve[section]==base[section],'Resolved configuration content drift: '+section)
 return gate,resolve

def execute(command,seed,arm):
 b,seeds=configuration();pilot=command=='pilot';start=time.perf_counter();out=output_root()
 require(b['authorization']['protocol_approved'],'Protocol not approved')
 if pilot:
  require(b['authorization']['pilot_approved'] and b['pilot']['approved'],'Pilot not approved')
  require(seed in (None,seeds['development']) and arm=='M_E00','Pilot seed/arm fixed')
  require(b['pilot']['proposed_total_accelerator_hours_ceiling']==1.0,'Pilot ceiling changed')
 else:
  require(b['authorization']['main_approved'] and b['execution']['main_ceiling'] is not None,'Main budget is not approved; no GPU/model imported')
  raise RuntimeError('Full sweep launcher must be separately frozen after measured pilot; main launch is disabled')
 gate,resolve=_check_code_and_data(b,pilot)
 identity={'study_id':b['study_id'],'arm':'M_E00','seed':seeds['development'],'role':'pilot','code_commit':code_pin(),'source_hash':source_hash(),'config_hash':resolve['config_hash'],'dataset_version':b['dataset_version'],'split_hash':gate['data_manifest_hash'],'seed_manifest_hash':file_hash(HOME/'configs/seeds.json'),'config_path':str(HOME/'configs/resolved/pilot.json'),'slurm_job_id':os.environ.get('SLURM_JOB_ID')}
 logical=f"{b['study_id']}__{identity['config_hash'][:8]}__s{seeds['development']}";attempt=logical+'__'+utc().replace(':','').replace('.','')+'__'+uuid.uuid4().hex[:8]
 dest=out/'runs'/logical/'attempts'/attempt;dest.mkdir(parents=True,exist_ok=False)
 identity.update(logical_run_id=logical,attempt_id=attempt)
 write(dest/'started.json',{'identity':identity,'started_at':utc()})
 interrupted=False
 def terminate(sig,frame):
  nonlocal interrupted
  interrupted=True
 signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGUSR1,terminate)
 train_start=None;load_s=0;encoded=[];trace=[]
 try:
  free=shutil.disk_usage(out).free/2**30;require(free>=100,'Free storage <100GiB')
  env=environment(True);write(dest/'environment.json',env);identity['env_lock']=str(dest/'environment.json');identity['environment_hash']=digest({k:v for k,v in env.items() if k!='captured_at'})
  dev=read(out/'data/development/database.json');seed_everything(dev);tok=tokenizer_for()
  training=list(rows(out/'data/development/M_E00-train.jsonl'));q=list(rows(out/'data/development/M_E00-queries.jsonl'))
  require(len(training)==128 and len(q)==560,'Pilot data count mismatch')
  encoded=[candidate_tokens(tok,r['system'],r['user'],r['answer']) for r in training]
  require(all(len(ids)<=8192 for ids,_ in encoded),'Pilot SFT too long')
  t=time.perf_counter();model=load_model(b);load_s=time.perf_counter()-t
  import torch
  cfg=b['training'];opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],betas=tuple(cfg['betas']),eps=cfg['eps'],weight_decay=cfg['weight_decay'])
  before=parameter_hash(model);device=model.get_input_embeddings().weight.device;train_start=time.perf_counter();model.train()
  for update in range(32):
   ustart=time.perf_counter();opt.zero_grad(set_to_none=True);losses=[]
   for ids,boundary in encoded[update*4:(update+1)*4]:
    x=torch.tensor([ids],device=device);labels=x.clone();labels[:,:boundary]=-100
    loss=model(input_ids=x,attention_mask=torch.ones_like(x),labels=labels,use_cache=False).loss
    require(math.isfinite(float(loss.item())),'Nonfinite training loss');(loss/4).backward();losses.append(float(loss.item()))
   require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad),'Nonfinite gradient')
   opt.step();row={'update':update+1,'loss':sum(losses)/4,'seconds':time.perf_counter()-ustart,'token_lengths':[len(ids) for ids,_ in encoded[update*4:(update+1)*4]],'at':utc()};trace.append(row)
   with (dest/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   print(f"TRAIN: {update+1}/32 loss={row['loss']:.6f} seconds={row['seconds']:.2f}",flush=True)
   if interrupted or time.perf_counter()-start>3300:
    save_checkpoint(dest,model,opt,update+1,identity,(update+1)*4);raise InterruptedError('Pilot deadline/preemption checkpoint saved')
  train_s=time.perf_counter()-train_start;after=parameter_hash(model);require(before!=after,'LoRA parameters did not change')
  t=time.perf_counter();checkpoint=save_checkpoint(dest,model,opt,32,identity,128);save_s=time.perf_counter()-t
  model.save_pretrained(dest/'final_adapter',safe_serialization=True)
  # Restore the saved adapter, optimizer and RNGs; verify actual parameter content.
  restore_start=time.perf_counter()
  state=torch.load(checkpoint/'state.pt',map_location='cpu',weights_only=False);require(state['update']==32 and state['cursor']==128 and state['identity']==identity,'Checkpoint state cannot be restored')
  from safetensors.torch import load_file
  from peft import set_peft_model_state_dict
  with torch.no_grad():next(p for p in model.parameters() if p.requires_grad).zero_()
  set_peft_model_state_dict(model,load_file(str(checkpoint/'adapter/adapter_model.safetensors')))
  require(parameter_hash(model)==after,'Checkpoint adapter restore changed trained parameters')
  opt.load_state_dict(state['optimizer'])
  import numpy as np
  random.setstate(state['rng']['python']);np.random.set_state(state['rng']['numpy'])
  torch.set_rng_state(state['rng']['torch_cpu']);torch.cuda.set_rng_state_all(state['rng']['torch_cuda'])
  restore_s=time.perf_counter()-restore_start
  results=[];score_start=time.perf_counter()
  with (dest/'predictions.jsonl').open('x') as f:
   for i,query in enumerate(q):
    require(not interrupted and time.perf_counter()-start<3300,'Pilot stopped before cap; preserve partial scores')
    r={**query,**score_one(model,tok,query,8192)};f.write(json.dumps(r,sort_keys=True)+'\n');f.flush();results.append(r)
    if (i+1)%20==0:print(f'SCORE: {i+1}/{len(q)} three candidates',flush=True)
  score_s=time.perf_counter()-score_start
  met={key:sum(r[key] for r in results)/len(results) for key in ('R','W','U','Q3')};require(abs(met['R']+met['W']+met['U']-1)<1e-12,'R/W/U not closed')
  elapsed=time.perf_counter()-start
  report={'identity':identity,'run_status':'completed','metrics':met,'queries':len(results),'candidate_sequences':3*len(results),'updates':32,'presentations':128,'load_seconds':load_s,'train_seconds':train_s,'score_seconds':score_s,'save_seconds':save_s,'restore_seconds':restore_s,'parameter_hash_before':before,'parameter_hash_after':after,'loss_first':trace[0]['loss'],'loss_last':trace[-1]['loss'],'checkpoint_state_restore_passed':True,'peak_vram_bytes':torch.cuda.max_memory_allocated(),'started_at':read(dest/'started.json')['started_at'],'completed_at':utc(),'wall_clock_s':elapsed,'accelerator_hours':elapsed/3600,'est_cost_usd':None,'scoring_bins':[{'max_tokens':r['max_tokens'],'three_candidate_seconds':r['score_seconds']} for r in results],'free_gib_before':free}
  write(dest/'completion.json',report);write(dest/'manifest.json',{'files':manifest(dest)});print('PILOT COMPLETE: '+str(met),flush=True);return report
 except BaseException as exc:
  status='preempted' if isinstance(exc,InterruptedError) else ('oom' if 'out of memory' in str(exc).lower() else 'failed')
  write(dest/'failure.json',{'identity':identity,'run_status':status,'error':repr(exc),'wall_clock_s':time.perf_counter()-start,'accelerator_hours':(time.perf_counter()-start)/3600,'completed_at':utc(),'partial_updates':len(trace),'load_seconds':load_s});write(dest/'manifest.json',{'files':manifest(dest)});raise

def collect():
 b,_=configuration();out=output_root();p=HOME/'results.json';ledger=read(p);seen={e['event_id'] for e in ledger['attempt_events']}
 for terminal in sorted(out.glob('runs/*/attempts/*/completion.json'))+sorted(out.glob('runs/*/attempts/*/failure.json')):
  r=read(terminal);ident=r['identity'];event_id=ident['attempt_id']+':terminal'
  if event_id in seen:continue
  event={'event_id':event_id,'identity':ident,**{k:v for k,v in r.items() if k!='identity'},'artifacts':manifest(terminal.parent)};ledger['attempt_events'].append(event);seen.add(event_id)
 write(p,ledger);return {'attempt_events':len(ledger['attempt_events']),'scientific_runs':len(ledger['runs']),'accelerator_hours':sum(e.get('accelerator_hours',0) for e in ledger['attempt_events'])}

def forecast():
 """Measured projection, not an authorization or scientific analysis."""
 out=output_root();reports=list(out.glob('runs/*/attempts/*/completion.json'));require(len(reports)==1,'Select exact single pilot record before forecast')
 r=read(reports[0]);require(r['identity']['role']=='pilot' and r['updates']==32,'Not the approved pilot')
 # Full actual token-length inventories will determine per-arm ratios at the forecast gate.
 bins={}
 for x in r['scoring_bins']:
  bucket=((x['max_tokens']+511)//512)*512;bins.setdefault(bucket,[]).append(x['three_candidate_seconds'])
 report={'measured_pilot_accelerator_hours':r['accelerator_hours'],'per_update_seconds':r['train_seconds']/32,'scoring_buckets':{str(k):{'n':len(v),'mean_three_candidate_seconds':sum(v)/len(v),'max_three_candidate_seconds':max(v)} for k,v in bins.items()},'main_budget_approved':False,'status':'measurement_available_formal_length_weighting_required','source_attempt':r['identity']['attempt_id'],'created_at':utc()}
 write(out/'audits/forecast_measurements.json',report);return report
