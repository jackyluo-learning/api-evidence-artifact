#!/usr/bin/env python3
"""Llama-only full O5/O7 rolling collection controller, host Python3.6.

This successor never changes the frozen pilot or Gemma study. Four independent
single-GPU parents are allowed. All33 measured work reservations remain present;
this entry dispatches nine scientific fits, their original O5/O7 matrix and
first-seed full technical replays. All-nine and full technical CPU gates are
collected automatically. Final scientific analysis remains a separate CPU stage. O7 has no dependency on completion of the O5 technical replay.
"""
import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import traceback

MODEL='meta-llama/Llama-3.2-3B-Instruct'
REVISION='0cb88a4f764b7a12671c53f0838cd831a0843b95'
STUDY='cross_model_llama_replication_20261116'
SEEDS=(2167464750,2899209285,592642898)
ARMS=('M_E00','M_E10','M_E01')
POLL=900
READY=1200
HELPER_SHA='f74cdbdb1d8f6fe64e06ded66aee1ff2f0abaf21743cef4d9ee23b0779ae8ea7'
_HELPER=None


def require(ok,message):
    if not ok:raise RuntimeError(message)


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):result.update(block)
    return result.hexdigest()


def helper():
    global _HELPER
    if _HELPER is None:
        path=Path(__file__).with_name('llama_pilot_controller.py')
        require(path.is_file() and not path.is_symlink() and sha(path)==HELPER_SHA,'Frozen Llama host helper changed')
        spec=importlib.util.spec_from_file_location('llama_frozen_pilot_host_helpers',str(path))
        _HELPER=importlib.util.module_from_spec(spec);spec.loader.exec_module(_HELPER)
    return _HELPER


def incomplete_startup_parent(job,raw):
    """Only the observed transient empty parent header; never resource proof."""
    rows=[line.split('|') for line in raw.splitlines() if line.strip()]
    parents=[row for row in rows if row[0]==str(job)]
    if parents!=[[str(job),'PENDING','0','0','','','0:0','']]:return False
    steps=[row for row in rows if row[0]!=str(job)]
    return len(steps)<=1 and all(len(row)==8 and row[0]==str(job)+'.extern'
      and row[1]=='RUNNING' and row[2].isdigit() and row[3]=='4'
      and row[4]=='billing=4,cpu=4,gres/gpu=1,mem=48G,node=1'
      and row[5:]==['','0:0',''] for row in steps)


def observe_parent(job,attempt_directory):
    """Retain each original RPC, then use the unchanged strict frozen parser."""
    H=helper();require(re.fullmatch('[0-9]+',str(job)),'Invalid actual parent job ID')
    captured=time.monotonic();captured_unix=time.time()
    argv=['sacct','-n','-P','-j',str(job),'--format=JobIDRaw,State,ElapsedRaw,AllocCPUS,AllocTRES,TimelimitRaw,ExitCode,ReqTRES']
    attempt={'job_id':str(job),'capture_monotonic':captured,'capture_unix_time':captured_unix,
      'capture_hostname':os.uname().nodename,'capture_precedes_sacct_RPC':True,'argv':argv}
    try:
        result=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True,encoding='utf-8',timeout=H.RPC)
        attempt.update(returncode=result.returncode,raw_sacct=result.stdout,stderr=result.stderr)
    except BaseException as exc:
        attempt.update(error_type=type(exc).__name__);raise
    finally:
        directory=Path(attempt_directory);directory.mkdir(exist_ok=True)
        path=directory/('RPC_%s_%s.json'%(os.getpid(),int(time.time()*1000000)))
        require(not path.exists(),'Original RPC attempt path already exists');H.write(path,attempt)
    require(result.returncode==0,'Actual sacct RPC failed; original attempt retained')
    if incomplete_startup_parent(job,result.stdout):
        observation={'job_id':str(job),'state':'ACCOUNTING_NOT_YET_VISIBLE','terminal':False,
          'raw_sacct':result.stdout,'incomplete_pending_parent_header':True,'usable_as_parent_accounting':False}
    else:observation=H.parse_parent(job,result.stdout,missing_ok=True)
    observation.update(capture_monotonic=captured,capture_unix_time=captured_unix,
      capture_hostname=os.uname().nodename,capture_precedes_sacct_RPC=True)
    return observation


def training_keys():return ['train:scientific:%s:%s'%(seed,arm) for seed in SEEDS for arm in ARMS]


def required_work_keys():
    keys=training_keys()+['train:technical:2167464750:M_E00']
    keys+=['o5:scientific:%s:%s'%(seed,arm) for seed in SEEDS for arm in ARMS]
    keys+=['o5:technical:2167464750:M_E00']+['o7:scientific:%s'%seed for seed in SEEDS]
    keys+=['recovery:scientific:%s:%s'%(seed,arm) for seed in SEEDS for arm in ARMS]
    return keys+['recovery:technical:2167464750:M_E00']


def partition_for_limit(seconds):
    require(type(seconds) is int and 0<seconds<=48*3600 and seconds%60==0,'Unsupported/unrounded full parent time')
    return 'gpu' if seconds<=12*3600 else 'gpu'


def read_parent(parent_pin,job=None):
    H=helper();data=H.read(H.checked(parent_pin));job=str(job if job is not None else data.get('job_id'))
    require(data.get('schema')=='slurm-parent-accounting-v1' and str(data.get('job_id'))==job,'Wrong actual physical parent pin')
    raw=data.get('raw_sacct');require(isinstance(raw,str),'Actual sacct bytes missing')
    selected='\n'.join(line for line in raw.splitlines() if line.split('|')[0]==job or line.split('|')[0].startswith(job+'.'))
    return H.parse_parent(job,selected)


def validate_config(config_pin,root):
    H=helper();config=H.read(H.checked(config_pin))
    require(config.get('schema')=='llama-formal-controller-admission-v1' and config.get('runtime_ready') is True
      and config.get('dispatch_enabled') is True and config.get('scope')=='O5_O7_complete_collection','Formal controller is disabled/out of scope')
    require(config.get('model_id')==MODEL and config.get('model_revision')==REVISION and config.get('runtime_root')==str(root)
      and root.is_absolute() and config.get('poll_seconds')==POLL and config.get('ready_deadline_seconds')==READY
      and config.get('max_single_GPU_parents')==4,'Wrong independent Llama root/model/slot/startup policy')
    for item in config['source_pins']:H.checked(item)
    require(sha(__file__)==next(p['sha256'] for p in config['source_pins'] if Path(p['path']).name=='llama_formal_controller.py'),
      'Executing formal controller source differs')
    require(next(p['sha256'] for p in config['source_pins'] if Path(p['path']).name=='llama_pilot_controller.py')==HELPER_SHA,
      'Frozen host helper identity absent')
    release=H.read(H.checked(config['source_release']))
    require(release.get('source_clean') is True and release.get('code_commit')==config['code_commit'],'Clean formal source release missing')
    template=H.read(H.checked(config['worker_template']))
    require(template.get('schema')=='llama-formal-admission-v1' and template.get('model_id')==MODEL
      and template.get('model_revision')==REVISION and template.get('source_checkout')==config['source_checkout']
      and template.get('source_pins')==config['source_pins'] and template.get('source_release')==config['source_release']
      and template.get('code_commit')==config['code_commit'],'Formal worker/controller source identity differs')
    pilot=H.read(H.checked(config['pilot_acceptance']))
    require(pilot.get('schema')=='llama-pilot-reproducibility-review-v1' and pilot.get('reviewed') is True
      and pilot.get('accepted') is True and pilot.get('scope')=='pilot_only' and pilot.get('model_id')==MODEL
      and pilot.get('model_revision')==REVISION and pilot.get('Gemma_tolerance_inherited') is False,
      'Actual new Llama pilot acceptance required; no inherited exception')
    baseline,projection=projection_basis(config)
    require(set(projection['parent_limits_seconds'])==set(required_work_keys()),'Original full33 work matrix changed')
    for value in projection['parent_limits_seconds'].values():partition_for_limit(value)
    require(projection['completed_pilot_phases']==sorted(('reference','from_scratch_replay','cold_resume','numerical'))
      and not projection['future_pilot_phases'] and projection['scheduled_parent_count']==0,
      'All four actual pilot parents must be complete before new formal training')
    require(all(row.get('work_key') is None and row['state'] in H.TERMINAL for row in baseline['actual_parents']),
      'Original new-Llama baseline already contains formal/active work; do not start duplicate')
    H.validate_container(config['launch'])
    return config,template,projection



def calculator(config):
    H=helper();source=H.checked(config['resource_projection_source'])
    require(any(x['path']==str(source) and x['sha256']==config['resource_projection_source']['sha256'] for x in config['source_pins']),
      'Budget calculator must be pinned in the current complete clean source release')
    spec=importlib.util.spec_from_file_location('llama_formal_measured_projection',str(source))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def projection_basis(config):
    H=helper();module=calculator(config);review=H.read(H.checked(config['resource_projection_review']))
    require(review.get('schema')=='llama-measured-resource-projection-independent-review-v1'
      and review.get('reviewed') is True and review.get('accepted') is True
      and review.get('model_id')==MODEL and review.get('model_revision')==REVISION
      and review.get('projection_source')==config['resource_projection_source'],
      'Actual independent immutable Llama measurement-basis review missing')
    for key,name in (('projection_input','resource_projection_input'),('projection_output','resource_projection_output')):
        require(review[key]==config[name],'Controller basis differs from independently reviewed immutable measurement basis')
    basis=H.read(H.checked(review['projection_input']));computed=module.audit_projection(basis,verify_evidence=True)
    saved=H.read(H.checked(review['projection_output']))
    require(all(saved.get(k)==v for k,v in computed.items()) and set(saved)<=set(computed)|{'input'},
      'Original measured projection does not mechanically reproduce')
    require(computed['passed'] and computed['parent_limits_seconds'].keys()==module.required_work_units().keys(),
      'Whole new-Llama complete33 workload exceeds the measured cap')
    return basis,computed


def normalize_actual(row,parent_pin,observation,work_key=None,pilot_phase=None,receipt=None):
    normalized=copy.deepcopy(row)
    normalized.update(job_id=observation['job_id'],work_key=work_key,pilot_phase=pilot_phase,
      state=observation['state'],elapsed_seconds=observation['elapsed_seconds'],allocated_GPUs=observation['allocated_GPUs'],
      allocated_CPUs=observation['allocated_CPUs'],full_limit_seconds=observation['limit_seconds'],exit_code=observation['exit_code'],
      requested_GPUs=1,requested_CPUs=4,parent_accounting=parent_pin,work_succeeded=receipt is not None)
    if receipt is not None:normalized['success_receipt']=receipt
    else:normalized.pop('success_receipt',None)
    return normalized


def projection_for_state(state,config):
    H=helper();basis,baseline=projection_basis(config);current=copy.deepcopy(basis);actual=[];seen=set()
    for row in basis['actual_parents']:
        observed=read_parent(row['parent_accounting'],row['job_id'])
        require(observed['terminal'] and observed['job_id'] not in seen,'Prior parent duplicate/nonterminal')
        seen.add(observed['job_id'])
        actual.append(normalize_actual(row,row['parent_accounting'],observed,pilot_phase=row.get('pilot_phase'),
          receipt=row.get('success_receipt') if row.get('work_succeeded') is True else None))
    for key,item in state['work'].items():
        require(item.get('job_id') and item['job_id'] not in seen and key in dispatch_work_keys(),'Uncertain/duplicate actual training intent')
        seen.add(item['job_id']);observation=item.get('observation',{})
        require(observation.get('state')!='ACCOUNTING_NOT_YET_VISIBLE' and item.get('parent_accounting'),
          'Actual parent clock pin required; never invent pending resources')
        verified=read_parent(item['parent_accounting'],item['job_id'])
        fields=('job_id','state','elapsed_seconds','allocated_GPUs','allocated_CPUs','limit_seconds','exit_code','terminal',
          'actual_observed_GPU_seconds','actual_observed_CPU_seconds','raw_AllocCPUS','raw_AllocTRES','raw_ReqTRES')
        require(all(verified[k]==observation[k] for k in fields),'State normalized parent differs from original raw accounting')
        actual.append(normalize_actual({},item['parent_accounting'],verified,work_key=key,
          receipt=item.get('receipt') if item.get('status')=='complete' else None))
    current['actual_parents']=actual;result=calculator(config).audit_projection(current,verify_evidence=True)
    require(result['passed'],'Actual Llama full parent reservations exceed measured internal cap')
    return current,result


def budget_record(state,config,projection=None):
    return projection_for_state(state,config)[1]



def work_identity(key):
    pieces=key.split(':');phase,purpose,seed=pieces[:3]
    return {'phase':phase,'purpose':'technical_replay' if purpose=='technical' else 'scientific',
      'seed':int(seed),'arm':pieces[3] if len(pieces)==4 else 'MIXED_O7'}


def dispatch_work_keys():
    return [key for key in required_work_keys() if not key.startswith('recovery:')]


def binding(item):
    require(item.get('status')=='complete' and item.get('receipt') and item.get('parent_accounting'),'Incomplete work cannot be a reference')
    return {'root':item['output'],'receipt':item['receipt'],'parent_accounting':item['parent_accounting']}


def complete(state,key):return state['work'].get(key,{}).get('status')=='complete'


def all_training_complete(state):return all(complete(state,key) for key in training_keys())


def eligible_work_keys(state):
    if not all_training_complete(state):return [key for key in training_keys() if key not in state['work']]
    if not state.get('gates',{}).get('all_nine_training_integrity'):return []
    first='o5:scientific:2167464750:M_E00'
    order=['train:technical:2167464750:M_E00',first]+['o7:scientific:%s'%seed for seed in SEEDS]
    order+=[key for key in dispatch_work_keys() if key.startswith('o5:scientific:') and key!=first]
    order+=['o5:technical:2167464750:M_E00']
    result=[]
    for key in order:
        if key in state['work']:continue
        if key=='o5:technical:2167464750:M_E00' and not (
          complete(state,'train:technical:2167464750:M_E00') and complete(state,first)
          and state['gates'].get('full_technical_training_review')):continue
        result.append(key)
    return result


def worker_arguments(config,item,admission_pin,parent_pin):
    H=helper();phase=item['phase']
    if phase=='o7':
        result=[H.source_name(config,'llama_o7_worker.py'),'--mode','execute','--replicate',str(SEEDS.index(item['seed'])+1)]
    else:
        result=[H.source_name(config,'llama_formal_worker.py'),'--phase',phase,'--seed',str(item['seed']),
          '--arm',item['arm'],'--purpose',item['purpose']]
    return result+['--admission',admission_pin['path'],'--admission-sha',admission_pin['sha256'],
      '--attempt-id',item['attempt_id'],'--output',item['output'],
      '--parent-accounting',parent_pin['path'],'--parent-accounting-sha',parent_pin['sha256']]



def publish_header(config_pin,config,root,intent,current_pin,projection,startup_deadline):
    H=helper();directory=Path(intent['handshake']);budget_dir=directory/'parent_budget';budget_dir.mkdir(exist_ok=False)
    state=H.read(root/'controller_state.json')
    require(state.get('controller_admission')==config_pin and state['work'][intent['work_key']]['job_id']==intent['job_id'],
      'Actual controller state/intended job identity changed')
    captures=[]
    for key,item in state['work'].items():
        require(item.get('job_id'),'Ambiguous peer submission cannot enter immutable parent budget')
        if item.get('status') in ('complete','failed') and item.get('observation',{}).get('terminal'):
            parent_pin=item['parent_accounting'];observation=read_parent(parent_pin,item['job_id'])
        elif item['job_id']==intent['job_id']:
            parent_pin=current_pin;observation=read_parent(parent_pin,item['job_id'])
        else:
            while True:
                require(time.monotonic()<startup_deadline,'Peer accounting lag exceeded original total startup deadline')
                observation=observe_parent(item['job_id'],budget_dir/'raw_RPC_attempts')
                if observation.get('state')!='ACCOUNTING_NOT_YET_VISIBLE':break
                time.sleep(1)
            path=budget_dir/('parent_'+item['job_id']+'.json');H.write(path,observation);parent_pin=H.pin(path)
        item['observation']=observation;item['parent_accounting']=parent_pin
        captures.append({'job_id':item['job_id'],'work_key':key,'parent_accounting':parent_pin,
          'status':item['status'],'worker_receipt':item.get('receipt')})
    current,summary=projection_for_state(state,config)
    input_path=budget_dir/'resource_projection_input.json';H.write(input_path,current)
    output_path=budget_dir/'resource_projection_output.json';H.write(output_path,summary)
    queue={'schema':'slurm-queue-snapshot-v1',
      'raw_squeue':H.command(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j|%T|%k']),
      'observed_unix_time':time.time(),'observed_utc':H.utc(),'scope':STUDY}
    known={row['job_id'] for row in captures}|{r['job_id'] for r in current['actual_parents'] if r['work_key'] is None}
    for line in queue['raw_squeue'].splitlines():
        row=line.split('|');require(len(row)>=4,'Malformed queue snapshot')
        if STUDY in row[-1] or row[1].startswith('cmllama'):require(row[0] in known,'Unrecorded new study queue parent')
    queue_path=budget_dir/'queue_snapshot.json';H.write(queue_path,queue)
    budget={**summary,'schema':'llama-formal-parent-budget-v1','is_static_projection':False,
      'current_job_id':intent['job_id'],'current_parent_accounting':current_pin,'new_work_key':intent['work_key'],
      'new_parent_full_limit_seconds':intent['full_limit_seconds'],'actual_parent_intents':captures,
      'prior_parent_accounting':[r['parent_accounting'] for r in current['actual_parents'] if r['work_key'] is None],
      'queue_snapshot':H.pin(queue_path),'full33_parent_limits_seconds':summary['parent_limits_seconds'],
      'resource_projection_input':H.pin(input_path),'resource_projection_output':H.pin(output_path),
      'resource_projection_review':config['resource_projection_review'],'resource_projection_source':config['resource_projection_source']}
    budget_path=budget_dir/'parent_budget_admission.json';H.write(budget_path,budget)
    admission=H.read(H.checked(config['o7_template'] if intent['phase']=='o7' else config['worker_template']))
    admission.update(passed=True,runtime_ready=True,dispatch_enabled=True,scope='O5_O7_nine_models',phase=intent['phase'],
      seed=intent['seed'],arm=intent['arm'],purpose=intent['purpose'],attempt_id=intent['attempt_id'],intent_id=intent['intent_id'],
      output=intent['output'],controller_admission=config_pin,parent_budget_admission=H.pin(budget_path),
      pilot_reproducibility_review=config['pilot_acceptance'],resource_projection_source=config['resource_projection_source'])
    admission=complete_header(admission,state,intent)
    path=directory/'worker_admission.json';require(not path.exists(),'Immutable worker header already exists')
    H.write(path,admission);return H.pin(path)



def batch_script(config_pin,config,directory,seed):
    H=helper();template=H.read(H.checked(config['worker_template']))
    database=H.read(H.checked(template['inputs'][str(seed)]['database']))
    lines=['#!/bin/bash','set -euo pipefail','export LC_ALL=C',
      'export LD_LIBRARY_PATH=/share/apps/rc/software/Singularity/3.5.2-GCC-5.4.0-2.26/lib:${LD_LIBRARY_PATH:-}']
    for key in ('SLURM_JOB_ID','SLURM_CPUS_PER_TASK','SLURM_MEM_PER_NODE','CUDA_VISIBLE_DEVICES'):
        lines+=['test -n "${'+key+':-}"','export SINGULARITYENV_'+key+'="$'+key+'"']
    values={'OMP_NUM_THREADS':'4','PYTHONHASHSEED':str(database['streams']['python']),'CUBLAS_WORKSPACE_CONFIG':':4096:8',
      'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','PYTHONUTF8':'1','HF_HUB_OFFLINE':'1',
      'TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1','GIT_OPTIONAL_LOCKS':'0'}
    for key,value in values.items():lines.append('export SINGULARITYENV_'+key+'='+shlex.quote(value))
    lines+=['export GIT_OPTIONAL_LOCKS=0','exec '+shlex.quote(config['launch']['host_python'])+' -B '+
      shlex.quote(H.source_name(config,'llama_formal_controller.py'))+' --bootstrap-job --controller-admission '+
      shlex.quote(config_pin['path'])+' --controller-admission-sha '+shlex.quote(config_pin['sha256'])+
      ' --handshake-dir '+shlex.quote(str(directory)),'']
    return '\n'.join(lines)



def bootstrap_job(config_pin,directory):
    H=helper();directory=Path(directory);started=time.monotonic();config=H.read(H.checked(config_pin));root=Path(config['runtime_root'])
    require(sha(__file__)==next(p['sha256'] for p in config['source_pins'] if Path(p['path']).name=='llama_formal_controller.py'),
      'Actual shared host bootstrap source differs')
    job=os.environ.get('SLURM_JOB_ID','')
    require(re.fullmatch('[0-9]+',job) and os.environ.get('SLURM_CPUS_PER_TASK')=='4'
      and os.environ.get('SLURM_MEM_PER_NODE')=='49152' and os.environ.get('CUDA_VISIBLE_DEVICES'),
      'Actual single-GPU parent environment absent')
    require(directory.is_dir() and not (directory/'startup.json').exists(),'Exclusive startup namespace required')
    H.write(directory/'startup.json',{'job_id':job,'started_monotonic':started,'ready_deadline_seconds':READY,'observed_utc':H.utc()})
    try:
        while time.monotonic()-started<READY:
            if (directory/'intent.json').is_file():
                intent=H.read(directory/'intent.json')
                require(intent['job_id']==job and intent['controller_admission']==config_pin,'Assigned job/header differs from actual parent')
                observation=observe_parent(job,directory/'raw_RPC_attempts')
                if observation.get('state')=='RUNNING':break
                require(not observation.get('terminal'),'Parent terminated during bounded startup')
            time.sleep(1)
        else:raise RuntimeError('No actual RUNNING parent within original startup deadline')
        require(observation['limit_seconds']==intent['full_limit_seconds'],'Actual full time limit differs')
        path=directory/'running_parent.json';H.write(path,observation);current=H.pin(path)
        projection=H.read(H.checked(config['resource_projection_output']))
        with (root/'admission_publication.lock').open('a+') as lock:
            while True:
                require(time.monotonic()-started<READY,'Publication lock exceeded original startup deadline')
                try:
                    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:time.sleep(1)
            require(time.monotonic()-started<READY,'Admission publication lock exceeded startup bound')
            admitted=publish_header(config_pin,config,root,intent,current,projection,started+READY)
        local=H.materialize_source(config)
        arguments=worker_arguments(config,intent,admitted,current)
        require(time.monotonic()-started<READY,'Source/header preparation exceeded original startup bound')
        H.write(directory/'handoff.json',{'job_id':job,'controller_admission':config_pin,'worker_admission':admitted,
          'worker_arguments':arguments,'started_monotonic':started,'parent_accounting':current,
          'ready_deadline_seconds':READY,'startup_included_in_full_parent_cost':True})
        argv=H.bound_container(config['launch']['container_prefix_gpu'],local,config['source_checkout'])+[
          config['launch']['python'],'-B',H.source_name(config,'llama_formal_controller.py'),'--launch-worker',
          '--controller-admission',config_pin['path'],'--controller-admission-sha',config_pin['sha256'],
          '--handshake-dir',str(directory)]
        os.execv(argv[0],argv)
    except BaseException as exc:
        H.write(directory/'bootstrap_failure.json',{'job_id':job,'failure_type':type(exc).__name__,'message':str(exc),
          'traceback':traceback.format_exc(),'elapsed_startup_seconds':time.monotonic()-started,'automatic_resubmit':False})
        raise


def launch_worker(config_pin,directory):
    H=helper();directory=Path(directory);config=H.read(H.checked(config_pin));handoff=H.read(directory/'handoff.json')
    require(handoff['job_id']==os.environ.get('SLURM_JOB_ID') and handoff['controller_admission']==config_pin
      and 0<=time.monotonic()-handoff['started_monotonic']<READY,'Actual startup deadline/job identity changed')
    clock=H.read(H.checked(handoff['parent_accounting']))
    require(clock.get('capture_hostname')==os.uname().nodename and clock.get('capture_precedes_sacct_RPC') is True
      and 0<=time.monotonic()-clock['capture_monotonic']<READY,'SIF hostname/monotonic actual parent clock differs')
    intent=H.read(directory/'intent.json');H.checked(handoff['worker_admission'])
    require(handoff['worker_arguments']==worker_arguments(config,intent,handoff['worker_admission'],handoff['parent_accounting']),
      'Actual executable command differs from immutable submitted intent')
    H.write(directory/'launcher_acceptance.json',{'job_id':handoff['job_id'],'worker_admission':handoff['worker_admission'],
      'elapsed_startup_seconds':time.monotonic()-handoff['started_monotonic'],'main_study_complete':False})
    os.execv(sys.executable,[sys.executable,'-B']+handoff['worker_arguments'])


def verify_training_receipt(config,item):
    H=helper();root=Path(item['output']);receipt_pin=H.pin(root/'receipt.json');receipt=H.read(H.checked(receipt_pin))
    admitted=H.pin(Path(item['handshake'])/'worker_admission.json');result=receipt.get('result',{})
    identity=result.get('science_identity',{})
    require(identity.get('model_id')==MODEL and identity.get('model_revision')==REVISION and identity.get('seed')==item['seed']
      and identity.get('arm')==item['arm'] and identity.get('code_commit')==config['code_commit']
      and identity.get('worker_sha256')==next(p['sha256'] for p in config['source_pins'] if Path(p['path']).name=='llama_formal_worker.py'),
      'Actual training science identity/source differs')
    require(receipt.get('schema')=='llama-formal-worker-receipt-v1' and receipt.get('passed') is True
      and receipt.get('failure') is None and str(receipt.get('slurm_job_id'))==item['job_id']
      and receipt.get('admission_sha256')==admitted['sha256'] and receipt.get('phase')=='train'
      and receipt.get('seed')==item['seed'] and receipt.get('arm')==item['arm']
      and receipt.get('purpose')==item['purpose'] and receipt.get('attempt_id')==item['attempt_id'],
      'Actual training receipt/source/physical intent identity differs')
    require(result.get('logical_total_updates')==1024 and result.get('logical_presentations')==4096
      and result.get('trajectory_rows')==1024 and result.get('frozen_base_unchanged') is True
      and result.get('scientific_new_model') is (item['purpose']=='scientific') and result.get('resume_count')==0,
      'Scientific complete1024/4096 training integrity missing')
    manifest=H.read(H.checked({'path':str(root/'artifact_manifest.json'),'sha256':receipt['artifact_manifest_sha256']}))
    seen=set()
    for part in manifest['files']:
        relative=Path(part['path']);path=root/relative
        require(not relative.is_absolute() and '..' not in relative.parts and str(relative) not in seen
          and H.inside(path,root) and path.is_file() and not path.is_symlink(),'Unsafe/duplicate own training member')
        seen.add(str(relative));require(path.stat().st_size==part['bytes'] and H.sha(path)==part['sha256'],'Training payload byte identity differs')
    require({'trajectory.jsonl','endpoint_tensor_finiteness.json','optimizer_parameter_order.json'}<=seen,'Mandatory complete training evidence absent')
    endpoint=result['endpoint_checkpoint'];endpoint_root=Path(endpoint['path'])
    require(H.inside(endpoint_root,root),'Scientific endpoint outside its own attempt')
    checkpoint=H.read(H.checked({'path':str(endpoint_root/'manifest.json'),'sha256':endpoint['manifest_sha256']}))
    require(checkpoint.get('update')==1024 and checkpoint.get('cursor')==4096
      and checkpoint.get('base_model_id')==MODEL and checkpoint.get('base_model_revision')==REVISION,'Wrong complete endpoint/model')
    finite=H.read(H.checked(result['endpoint_tensor_finiteness']))
    require(finite.get('passed') is True and finite.get('tensor_count')==448 and finite.get('nonfinite_count')==0
      and finite.get('checkpoint_manifest_sha256')==endpoint['manifest_sha256'],'Complete448 finite LoRA/Adam evidence missing')
    # This host collection check does not deserialize tensors. Independent actual
    # all-nine CPU verification is still required before evaluation admission.
    return receipt_pin,admitted


def reconcile(root,state,config):
    H=helper();failed=False
    for key,item in state['work'].items():
        require(item.get('job_id'),'Ambiguous prior submission: recover original intent, never resubmit')
        if item.get('status') in ('complete','failed') and item.get('observation',{}).get('terminal'):
            failed=failed or item['status']=='failed';continue
        captured=observe_parent(item['job_id'],root/'parent_accounting'/'raw_RPC_attempts');item['observation']=captured
        if captured.get('state')=='ACCOUNTING_NOT_YET_VISIBLE':continue
        require(captured['limit_seconds']==item['full_limit_seconds'],'Actual full parent limit drift')
        path=root/'parent_accounting'/('parent_%s_%s.json'%(item['job_id'],int(time.time()*1000000)))
        require(not path.exists(),'Original observation already exists');H.write(path,captured);item['parent_accounting']=H.pin(path)
        item['observation']=read_parent(item['parent_accounting'],item['job_id'])
        H.append(root/'Slurm_observations.jsonl',{'work_key':key,**captured})
        if not captured.get('terminal'):continue
        if captured['state']!='COMPLETED' or captured['exit_code']!='0:0':item['status']='failed';failed=True;continue
        item['receipt'],item['worker_admission']=verify_work_receipt(config,item);item['status']='complete'
    return failed



def submit_one(root,state,config_pin,config,projection,key):
    H=helper();require(key in eligible_work_keys(state) and key not in state['work'],'Work prerequisites are incomplete or already submitted')
    require(sum(not x.get('observation',{}).get('terminal',False) for x in state['work'].values())<4,'All four independent single-GPU slots occupied')
    require(not any(x.get('status')=='failed' for x in state['work'].values()),'Prior physical failure blocks new dispatch')
    known={x['job_id'] for x in state['work'].values() if x.get('job_id')}
    queue=H.command(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j|%T|%k'])
    for line in queue.splitlines():
        row=line.split('|');require(len(row)>=4,'Malformed queue before submission')
        if STUDY in row[-1] or row[1].startswith('cmllama-formal-'):
            require(row[0] in known,'Unrecorded queued study parent; never submit a duplicate')
    identity=work_identity(key);name=key.replace(':','_')
    directory=root/'handshakes'/name;directory.mkdir(exist_ok=False);batch=root/'jobs'/(name+'.sbatch')
    with batch.open('x') as stream:stream.write(batch_script(config_pin,config,directory,identity['seed']))
    limit=projection['parent_limits_seconds'][key]
    item={**identity,'work_key':key,'intent_id':'llama_'+name,'attempt_id':'llama_'+name,
      'output':str(root/'attempts'/name),'handshake':str(directory),'full_limit_seconds':limit,
      'controller_admission':config_pin,'status':'intent_before_submit','script_sha256':H.sha(batch)}
    state['work'][key]=item;H.write(root/'controller_state.json',state);H.append(root/'controller_events.jsonl',{'event':'intent_before_submit',**item})
    argv=['sbatch','--parsable','--account=ACCOUNT','--partition='+partition_for_limit(limit),'--nodes=1','--ntasks=1',
      '--cpus-per-task=4','--gres=gpu:ampere:1','--mem=48G','--time='+str(limit//60),'--signal=B:USR1@120','--no-requeue',
      '--job-name=cmllama-formal-'+name,'--comment='+STUDY+':'+key,'--output='+str(root/'logs'/(name+'-%j.out')),
      '--error='+str(root/'logs'/(name+'-%j.err')),str(batch)]
    answer=H.command(argv).strip();job=answer.split(';')[0];require(re.fullmatch('[0-9]+',job),'Ambiguous sbatch response retained; never repeat automatically')
    item.update(job_id=job,status='submitted',submission_reply=answer)
    H.write(directory/'intent.json',item);H.write(root/'controller_state.json',state)
    H.append(root/'controller_events.jsonl',{'event':'submitted','work_key':key,'job_id':job})



def run(config_pin,root,stage_only=False):
    require(not os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOBID'),'Persistent controller belongs on the login host, not a GPU allocation')
    H=helper();root.mkdir(parents=True,exist_ok=True)
    with (root/'controller.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (root/'controller_state.json').exists(),'Original state exists: inspect original PID; never duplicate its jobs')
        config,template,projection=validate_config(config_pin,root)
        o7=H.read(H.checked(config['o7_template']))
        require(o7.get('schema')=='llama-o7-admission-v1' and o7.get('model_id')==MODEL and o7.get('model_revision')==REVISION
          and all(o7.get(key)==template.get(key) for key in ('config','environment_lock','O5_manifest','pilot_admission',
            'pilot_reproducibility_review','design','code_commit','source_pins','source_checkout','source_release')),
          'O7 complete original formal source/provenance differs')
        require(config.get('technical_acceptance_policy')=='exact_zero_only_else_actual_independent_review',
          'Original complete technical acceptance policy must be frozen before results')
        static=H.read(H.checked(config['formal_source_CPU_readiness']));static_header=H.read(H.checked(config['formal_static_admission']))
        require(static.get('schema')=='llama-formal-static-admission-receipt-v1' and static.get('passed') is True
          and static.get('admission_sha256')==config['formal_static_admission']['sha256']
          and static_header.get('model_id')==MODEL and static_header.get('model_revision')==REVISION
          and static_header.get('code_commit')==config['code_commit'] and static_header.get('source_pins')==config['source_pins']
          and static.get('worker_sha256')==next(p['sha256'] for p in config['source_pins'] if Path(p['path']).name=='llama_formal_worker.py')
          and static.get('CUDA_initialized') is False and static.get('GPU_used') is False
          and static.get('model_weights_loaded') is False and static.get('full_measured_static_projection_checked') is True,
          'Actual complete new formal-source CPU static acceptance required')
        if stage_only:
            print(json.dumps({'stage':'stage_ready','actual_static_receipt':config['formal_source_CPU_readiness'],
              'GPU_parents_submitted':0,'scientific_effects_analyzed':False}));return 0
        for name in ('jobs','logs','attempts','handshakes','parent_accounting','CPU_tasks'):(root/name).mkdir(exist_ok=False)
        state={'schema':'llama-formal-workflow-controller-state-v2','PID':os.getpid(),'started_utc':H.utc(),
          'controller_admission':config_pin,'controller_source_sha256':sha(__file__),'work':{},'cpu_tasks':{},'gates':{},
          'stage':'scientific_training_collection','poll_seconds':POLL,'max_single_GPU_parents':4,
          'compute_done':False,'all_scientific_rows_CPU_audited':False,'unified_analysis_performed':False,'study_complete':False}
        H.write(root/'controller.pid.json',{'PID':os.getpid(),'source_sha256':sha(__file__),'started_utc':state['started_utc']})
        H.write(root/'controller_state.json',state)
        try:
            while True:
                failed=reconcile(root,state,config)
                unresolved=any(not x.get('parent_accounting') or x.get('observation',{}).get('state')=='ACCOUNTING_NOT_YET_VISIBLE' for x in state['work'].values())
                if unresolved:
                    H.write(root/'controller_state.json',state);time.sleep(POLL);continue
                state['budget']=budget_record(state,config,projection)
                require(state['budget']['passed'],'Actual spent plus every full remaining reservation exceeds measured cap')
                if failed:
                    state.update(stage='stopped_preserving_failed_parent_and_all_successes',ended_utc=H.utc());H.write(root/'controller_state.json',state);return 2
                advance_cpu(config_pin,config,root,state)
                if state['cpu_tasks'].get('all_nine',{}).get('status')=='failed':
                    state.update(stage='blocked_by_actual_allnine_CPU_failure',ended_utc=H.utc());H.write(root/'controller_state.json',state);return 2
                with (root/'admission_publication.lock').open('a+') as publication:
                    fcntl.flock(publication.fileno(),fcntl.LOCK_EX)
                    for key in eligible_work_keys(state):
                        if sum(not x.get('observation',{}).get('terminal',False) for x in state['work'].values())>=4:break
                        submit_one(root,state,config_pin,config,projection,key)
                if all(complete(state,key) for key in dispatch_work_keys()):
                    state['scientific_counts']=scientific_counts(state)
                    if all(state['gates'].get(key) for key in ('all_nine_training_integrity','full_technical_training_review','full_technical_O5_review')):
                        state.update(stage='all_collection_and_original_technical_CPU_gates_complete_awaiting_full_row_audit_and_analysis',
                          compute_done=True,ended_utc=H.utc(),O7_waited_for_full_O5_technical_replay=False,
                          unused_recovery_reservations=10,all_scientific_rows_CPU_audited=False,unified_analysis_performed=False)
                        H.write(root/'controller_state.json',state);return 0
                state['stage']='scientific_training_collection' if not all_training_complete(state) else (
                  'allnine_CPU_integrity' if not state['gates'].get('all_nine_training_integrity') else 'parallel_O5_O7_and_full_technical_collection')
                state['awaiting_independent_technical_reviews']={name:item.get('observations') for name,item in state['cpu_tasks'].items() if item.get('status')=='awaiting_independent_review'}
                H.write(root/'controller_state.json',state);time.sleep(POLL)
        except BaseException as exc:
            state.update(stage='stopped_preserving_all_evidence',failure={'type':type(exc).__name__,'message':str(exc),
              'traceback':traceback.format_exc()},ended_utc=H.utc());H.write(root/'controller_state.json',state);raise



def complete_header(admission,state,intent):
    H=helper();phase=intent['phase'];purpose=intent['purpose'];first=state['work'].get(training_keys()[0])
    if phase!='train' or purpose=='technical_replay':
        require(state.get('gates',{}).get('all_nine_training_integrity'),'Actual all-nine CPU integrity missing')
        admission['all_nine_training_integrity']=state['gates']['all_nine_training_integrity']
        admission['formal_training_admission']=first['worker_admission']
    if phase=='o7':
        admission['schema']='llama-o7-admission-v1';admission['replicate']=SEEDS.index(intent['seed'])+1
    elif phase=='o5':
        marker='technical' if purpose=='technical_replay' else 'scientific'
        admission['trained_endpoint']=binding(state['work']['train:%s:%s:%s'%(marker,intent['seed'],intent['arm'])])
    if purpose=='technical_replay':
        admission['scientific_reference']=binding(first)
        if phase=='o5':
            admission['technical_training_reference']=binding(state['work']['train:technical:2167464750:M_E00'])
            admission['scientific_O5_reference']=binding(state['work']['o5:scientific:2167464750:M_E00'])
            admission['full_technical_training_review']=state['gates']['full_technical_training_review']
    return admission


def verify_work_receipt(config,item):
    if item['phase']=='train':return verify_training_receipt(config,item)
    H=helper();root=Path(item['output']);receipt_pin=H.pin(root/'receipt.json');receipt=H.read(H.checked(receipt_pin))
    admitted=H.pin(Path(item['handshake'])/'worker_admission.json');result=receipt.get('result',{})
    require(receipt.get('passed') is True and receipt.get('failure') is None
      and str(receipt.get('slurm_job_id'))==item['job_id'] and receipt.get('admission_sha256')==admitted['sha256']
      and receipt.get('phase')==item['phase'] and receipt.get('purpose')==item['purpose'],'Actual evaluation receipt/parent/header differs')
    manifest=H.read(H.checked({'path':str(root/'artifact_manifest.json'),'sha256':receipt['artifact_manifest_sha256']}));seen=set()
    for part in manifest['files']:
        relative=Path(part['path']);path=root/relative
        require(not relative.is_absolute() and '..' not in relative.parts and str(relative) not in seen
          and H.inside(path,root) and path.is_file() and not path.is_symlink(),'Unsafe/duplicate evaluation member')
        seen.add(str(relative));require(path.stat().st_size==part['bytes'] and H.sha(path)==part['sha256'],'Actual evaluation payload SHA differs')
    intent=H.read(root/'intent.json');require(intent.get('attempt_id')==item['attempt_id'],'Actual evaluation attempt identity differs')
    if item['phase']=='o5':
        count=18944 if item['arm']=='M_E00' else 768;identity=result.get('science_identity',{})
        require(receipt.get('schema')=='llama-formal-worker-receipt-v1' and receipt.get('seed')==item['seed']
          and receipt.get('arm')==item['arm'] and identity.get('seed')==item['seed'] and identity.get('arm')==item['arm']
          and identity.get('model_id')==MODEL and identity.get('model_revision')==REVISION
          and identity.get('code_commit')==config['code_commit']
          and identity.get('worker_sha256')==next(p['sha256'] for p in config['source_pins'] if Path(p['path']).name=='llama_formal_worker.py'),
          'Actual O5 scientific source identity differs')
        require(result.get('scoring_queries')==count and result.get('candidate_sequences')==3*count
          and result.get('raw_complete') is True and result.get('all_nine_training_gate_checked') is True
          and result.get('model_training_performed') is False and 'predictions.jsonl' in seen,'Complete original O5 census missing')
        if item['purpose']=='technical_replay':
            require(result.get('technical_replay_queries')==18944 and 'technical_O5_comparisons.jsonl' in seen,'Full technical O5 pair incomplete')
    else:
        count={SEEDS[0]:756,SEEDS[1]:766,SEEDS[2]:770}[item['seed']]
        require(receipt.get('schema')=='llama-o7-worker-receipt-v1' and receipt.get('mode')=='execute'
          and receipt.get('replicate')==SEEDS.index(item['seed'])+1 and receipt.get('model_id')==MODEL
          and receipt.get('model_revision')==REVISION
          and receipt.get('worker_sha256')==next(p['sha256'] for p in config['source_pins'] if Path(p['path']).name=='llama_o7_worker.py'),
          'Actual O7 source/role/replicate identity differs')
        require(result.get('training_seed')==item['seed'] and result.get('unique_inputs')==count//2
          and result.get('natural_outputs')==count and result.get('old_readout_calls')==count
          and result.get('explicit_embedding_calls')==count and result.get('weights_unchanged') is True
          and {'behavior.jsonl','native_parity_probe.json','weights_preservation.json','input_inventory.json'}<=seen,
          'Complete O7 behavior/oldTF/embedding/native interface census missing')
    return receipt_pin,admitted


def cpu_request(config_pin,state,kind,review_pin=None):
    H=helper();first=state['work'][training_keys()[0]];first_header=first['worker_admission']
    context=H.read(H.checked(first_header));context['formal_training_admission']=first_header
    request={'schema':'llama-workflow-CPU-gate-request-v1','kind':kind,'controller_admission':config_pin,
      'controller_source_sha256':sha(__file__),'training_admission':first_header,'context':context}
    if kind=='all_nine':
        require(all_training_complete(state),'All-nine CPU audit cannot read partial training')
        request['models']=[{'seed':state['work'][key]['seed'],'arm':state['work'][key]['arm'],'binding':binding(state['work'][key])} for key in training_keys()]
    elif kind in ('full_training','verify_training'):
        context.update(scientific_reference=binding(first),technical_training_reference=binding(state['work']['train:technical:2167464750:M_E00']))
        if review_pin:context['full_technical_training_review']=review_pin
    elif kind in ('full_O5','verify_O5'):
        context.update(scientific_O5_reference=binding(state['work']['o5:scientific:2167464750:M_E00']),
          technical_O5_reference=binding(state['work']['o5:technical:2167464750:M_E00']))
        if review_pin:context['full_technical_O5_review']=review_pin
    else:raise RuntimeError('Unknown original CPU audit task')
    if review_pin:request['supplied_review']=review_pin
    return request


def exact_training_observation(actual,metrics,comparisons):
    rows=actual['observed_summary']['training_trajectory']
    if len(rows)!=1024 or [r.get('update') for r in rows]!=list(range(1,1025)):return False
    if any(r.get('loss_absolute_difference')!=0 or r.get('loss_symmetric_relative_difference')!=0 for r in rows):return False
    if len(comparisons)!=1024 or [r.get('update') for r in comparisons]!=list(range(1,1025)):return False
    for row in comparisons:
        reference=row.get('reference_training_hashes');paired=row.get('actual_training_hashes')
        if not isinstance(reference,dict) or reference!=paired:return False
        if any(not re.fullmatch('[0-9a-f]{64}',str(reference.get(key,''))) for key in ('parameters','optimizer','RNG','mode','combined')):return False
    tensors=metrics.get('per_tensor',[])
    if metrics.get('total_tensors')!=448 or len(tensors)!=448 or metrics.get('all_continuous_tensors_bitwise_equal') is not True:return False
    for row in tensors:
        if not re.fullmatch('[0-9a-f]{64}',str(row.get('reference_tensor_sha256',''))) or row.get('reference_tensor_sha256')!=row.get('actual_tensor_sha256'):return False
        if row.get('kind')=='discrete_AdamW_step':
            if row.get('exact_equal') is not True:return False
        elif row.get('bitwise_equal') is not True:return False
    return True


def exact_O5_observation(actual):
    obs=actual['observed_summary']
    return (obs.get('queries')==18944 and obs.get('candidate_sequences')==56832
      and obs.get('category_difference_count')==0 and obs.get('category_differences')==[]
      and obs.get('max_token_logp_absolute_drift')==0 and obs.get('max_candidate_logp_absolute_drift')==0)


def exact_review(kind,actual,core_sha):
    review=copy.deepcopy(actual)
    review.update(reviewed=True,accepted=True,core_sha256=core_sha,
      reviewer_kind='independently_source_reviewed_mechanical_exact_equality_only',
      acceptance_rationale='Complete original engineering pair is exactly equal under all original hard invariants; zero limits were fixed before results. No numerical/statistical equivalence beyond this exact pair is inferred.',
      pilot32_limits_reused=False,observed_max_rule_used=False)
    if kind=='full_training':
        review.update(schema='llama-full-technical-training-review-v1',review_scope='full1024_training_only',
          assessment_method='All1024 losses and full parameter/optimizer/RNG/mode hashes exact; all448 endpoint tensor SHA/bit identities exact.',
          limits={'training_trajectory':{'loss_absolute_difference':0.0,'loss_symmetric_relative_difference':0.0},
            'tensor_distances':{group:{key:0.0 for key in ('max_absolute_difference','max_symmetric_relative_difference','L2_difference','RMSE_difference')} for group in ('LoRA','AdamW_moments')}})
    else:
        review.update(schema='llama-full-technical-O5-review-v2',review_scope='full18944_O5_only',
          category_policy='cross_optimization_endpoint_independent_actual_statistical_review',
          category_assessment={'accepted_for_this_complete_full18944_only':True,'no_automatic_observed_max_rule':True,
            'observed_summary':actual['observed_summary'],'rationale':'All18944 paired categories and all56832 candidate/token scores are exactly equal; no inferential test or observed-value tolerance rule.'},
          limits={'max_token_logp_absolute_drift':0.0,'max_candidate_logp_absolute_drift':0.0})
    return review


def cpu_validator(config):
    H=helper();worker=H.source_name(config,'llama_formal_worker.py')
    expected=next(p['sha256'] for p in config['source_pins'] if p['path']==worker)
    require(H.sha(worker)==expected,'Original full formal CPU validator source changed')
    spec=importlib.util.spec_from_file_location('llama_actual_full_CPU_validator',worker)
    F=importlib.util.module_from_spec(spec);sys.modules[spec.name]=F;spec.loader.exec_module(F)
    return F,expected


def cpu_task(config_pin,request_pin,output):
    H=helper();require(not os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOBID'),'CPU audit cannot occupy a Slurm/GPU parent')
    config=H.read(H.checked(config_pin));request=H.read(H.checked(request_pin));output=Path(output)
    require(request.get('controller_admission')==config_pin and request.get('controller_source_sha256')==sha(__file__),
      'Actual CPU request/source/controller identity differs')
    require(output.is_absolute() and output.parent.is_dir() and not output.exists(),'Exclusive CPU output required');output.mkdir()
    import resource
    started=time.monotonic();before=resource.getrusage(resource.RUSAGE_SELF);children_before=resource.getrusage(resource.RUSAGE_CHILDREN);passed=accepted=False;result={};failure=None
    expected=None
    try:
        F,expected=cpu_validator(config)
        kind=request['kind'];context=request['context']
        if kind=='all_nine':
            models=request['models'];require(len(models)==9 and {(r['seed'],r['arm']) for r in models}=={(s,a) for s in SEEDS for a in ARMS},'All-nine source grid incomplete')
            paired={seed:[set(),set(),set()] for seed in SEEDS}
            for model in models:
                _,_,value=F.validate_training_terminal(model['binding'],model['seed'],model['arm'],admission=context)
                for bucket,token in zip(paired[model['seed']],(value['initial_adapter_sha256'],value['initial_full_model_sha256'],F.canonical(value['initial_training_state']))):bucket.add(token)
            require(all(len(values)==1 for buckets in paired.values() for values in buckets),'Original paired initial adapter/full/optimizer/RNG/mode differ')
            closure={'schema':'llama-all-nine-training-integrity-v1','passed':True,'models':models,
              'verification_method':'Original validate_training_terminal per model then original three paired initial invariants',
              'CPU_source_sha256':sha(__file__),'worker_source_sha256':expected,'GPU_used':False}
            path=output/'all_nine_training_integrity.json';H.write(path,closure);result['all_nine_training_integrity']=H.pin(path);accepted=True
        elif kind in ('full_training','full_O5'):
            actual=F.collect_full_technical_training(context) if kind=='full_training' else F.collect_full_technical_O5(context)
            path=output/'complete_observations.json';H.write(path,actual);result['observations']=H.pin(path)
            if kind=='full_training':
                vector=actual['evidence_bindings']['tensor_observation'];metrics=F.read(F.pin_file(vector['metrics']));comparisons=[]
                for part in actual['evidence_bindings']['technical_comparisons']:
                    comparisons += [row for row in F.rows(F.pin_file(part)) if row['update']<=part.get('through_update_inclusive',1024)]
                exact=exact_training_observation(actual,metrics,comparisons)
            else:exact=exact_O5_observation(actual)
            if exact:
                review=exact_review(kind,actual,F.CORE_SHA);path=output/'exact_only_review.json';H.write(path,review)
                field='full_technical_training_review' if kind=='full_training' else 'full_technical_O5_review'
                context={**context,field:H.pin(path)}
                if kind=='full_training':F.verify_full_technical_training_review(context)
                else:F.verify_full_technical_O5_review(context)
                result[field]=H.pin(path);accepted=True
            else:
                result['awaiting_actual_independent_review']=True
                result['no_numerical_bound_created']=True
        elif kind in ('verify_training','verify_O5'):
            if kind=='verify_training':F.verify_full_technical_training_review(context);field='full_technical_training_review'
            else:F.verify_full_technical_O5_review(context);field='full_technical_O5_review'
            result[field]=request['supplied_review'];accepted=True
        else:raise RuntimeError('Unknown original CPU task')
        torch_module=sys.modules.get('torch')
        require(torch_module is None or not torch_module.cuda.is_initialized(),'Original CPU verifier initialized CUDA')
        passed=True
    except BaseException as exc:failure={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
    after=resource.getrusage(resource.RUSAGE_SELF);children_after=resource.getrusage(resource.RUSAGE_CHILDREN)
    torch_module=sys.modules.get('torch');observed_CUDA=bool(torch_module is not None and torch_module.cuda.is_initialized())
    receipt={'schema':'llama-workflow-CPU-gate-receipt-v1','kind':request['kind'],'passed':passed,'accepted':accepted if passed else False,
      'request':request_pin,'controller_admission':config_pin,'controller_source_sha256':sha(__file__),'result':result,'failure':failure,
      'original_formal_worker_source_sha256':expected,
      'GPU_used':observed_CUDA,'CUDA_initialized':observed_CUDA,'model_forward_calls':0,'model_instantiated':False,
      'trusted_project_checkpoint_CPU_deserialization':request['kind'] in ('all_nine','full_training','verify_training'),'scientific_effect_analysis_performed':False,
      'allocated_CPU_seconds':None,'observed_user_CPU_seconds':after.ru_utime-before.ru_utime,
      'observed_system_CPU_seconds':after.ru_stime-before.ru_stime,
      'observed_children_user_CPU_seconds':children_after.ru_utime-children_before.ru_utime,
      'observed_children_system_CPU_seconds':children_after.ru_stime-children_before.ru_stime,'observed_wall_seconds':time.monotonic()-started,
      'peak_resident_set_platform_units':after.ru_maxrss,'main_study_analysis_performed':False}
    H.write(output/'receipt.json',receipt);return 0 if passed else 2


_CPU_PROCESSES={}


def start_cpu_once(config_pin,config,root,state,name,request):
    H=helper();require(name not in state['cpu_tasks'],'CPU task already has an immutable original attempt')
    directory=root/'CPU_tasks'/name;directory.mkdir(exist_ok=False);request_path=directory/'request.json';H.write(request_path,request)
    local=H.materialize_source(config);output=directory/'output'
    argv=H.bound_container(config['launch']['container_prefix_cpu'],local,config['source_checkout'])+[
      config['launch']['python'],'-B',H.source_name(config,'llama_formal_controller.py'),'--cpu-task',
      '--controller-admission',config_pin['path'],'--controller-admission-sha',config_pin['sha256'],
      '--request',str(request_path),'--request-sha',H.sha(request_path),'--output',str(output)]
    state['cpu_tasks'][name]={'kind':request['kind'],'status':'intent_before_spawn','request':H.pin(request_path),
      'output':str(output),'argv':argv,'started_monotonic':time.monotonic()};H.write(root/'controller_state.json',state)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',SINGULARITYENV_CUDA_VISIBLE_DEVICES='',
      PYTHONDONTWRITEBYTECODE='1',GIT_OPTIONAL_LOCKS='0',SINGULARITYENV_PYTHONDONTWRITEBYTECODE='1',
      SINGULARITYENV_GIT_OPTIONAL_LOCKS='0',SINGULARITYENV_OMP_NUM_THREADS='4',SINGULARITYENV_HF_HUB_OFFLINE='1',
      SINGULARITYENV_TRANSFORMERS_OFFLINE='1',SINGULARITYENV_USER=os.environ['USER'])
    with (directory/'stdout.log').open('xb') as stdout,(directory/'stderr.log').open('xb') as stderr:
        proc=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,env=env,start_new_session=True,close_fds=True)
    _CPU_PROCESSES[name]=proc;state['cpu_tasks'][name].update(status='running',PID=proc.pid)
    H.write(root/'controller_state.json',state)


def poll_cpu(root,state,config):
    H=helper()
    for name,item in state['cpu_tasks'].items():
        if item['status']!='running':continue
        require(name in _CPU_PROCESSES and _CPU_PROCESSES[name].pid==item['PID'],'CPU transport/lifecycle identity ambiguous; preserve original attempt')
        proc=_CPU_PROCESSES[name];code=proc.poll()
        if code is None and time.monotonic()-item['started_monotonic']>config.get('CPU_task_limit_seconds',1800):
            import signal
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            item.update(status='failed',reason='owned_CPU_process_group_timeout',returncode=proc.returncode);continue
        if code is None:continue
        item['returncode']=code
        receipt_path=Path(item['output'])/'receipt.json'
        if code!=0 or not receipt_path.is_file():item.update(status='failed',reason='CPU_child_failed_or_missing_receipt');continue
        receipt=H.read(receipt_path)
        require(receipt.get('schema')=='llama-workflow-CPU-gate-receipt-v1' and receipt.get('passed') is True
          and receipt.get('request')==item['request'] and receipt.get('controller_source_sha256')==sha(__file__)
          and receipt.get('GPU_used') is False and receipt.get('CUDA_initialized') is False and receipt.get('model_forward_calls')==0,'Actual CPU gate receipt/source/scope differs')
        item['receipt']=H.pin(receipt_path)
        if receipt['accepted']:
            item['status']='complete'
            for field,value in receipt['result'].items():
                if field in ('all_nine_training_integrity','full_technical_training_review','full_technical_O5_review'):
                    H.checked(value);state['gates'][field]=value;state['gates'][field+'_CPU_receipt']=item['receipt']
        else:item.update(status='awaiting_independent_review',observations=receipt['result']['observations'])


def advance_cpu(config_pin,config,root,state):
    H=helper();poll_cpu(root,state,config)
    if all_training_complete(state) and 'all_nine' not in state['cpu_tasks']:
        start_cpu_once(config_pin,config,root,state,'all_nine',cpu_request(config_pin,state,'all_nine'))
    if complete(state,'train:technical:2167464750:M_E00') and 'full_training' not in state['cpu_tasks']:
        start_cpu_once(config_pin,config,root,state,'full_training',cpu_request(config_pin,state,'full_training'))
    if complete(state,'o5:technical:2167464750:M_E00') and 'full_O5' not in state['cpu_tasks']:
        start_cpu_once(config_pin,config,root,state,'full_O5',cpu_request(config_pin,state,'full_O5'))
    for name,kind in (('full_training','verify_training'),('full_O5','verify_O5')):
        item=state['cpu_tasks'].get(name,{})
        if item.get('status')!='awaiting_independent_review' or kind in state['cpu_tasks']:continue
        supplied=config.get('external_technical_review_paths',{}).get(name)
        if supplied and Path(supplied).is_file() and not Path(supplied).is_symlink():
            start_cpu_once(config_pin,config,root,state,kind,cpu_request(config_pin,state,kind,H.pin(supplied)))


def scientific_counts(state):
    require(all(complete(state,key) for key in dispatch_work_keys()),'Full GPU collection incomplete')
    H=helper();O5=O7=oldTF=embeddings=0
    for key,item in state['work'].items():
        if item['purpose']!='scientific':continue
        result=H.read(H.checked(item['receipt']))['result']
        if item['phase']=='o5':O5+=result['scoring_queries']
        elif item['phase']=='o7':O7+=result['natural_outputs'];oldTF+=result['old_readout_calls'];embeddings+=result['explicit_embedding_calls']
    require((O5,O7,oldTF,embeddings)==(61440,2292,2292,2292),'Original scientific denominators changed')
    return {'scientific_training_models':9,'scientific_seed_count':3,'O5_queries':O5,'O5_candidate_sequences':3*O5,
      'O7_natural_outputs':O7,'O7_old_TF_calls':oldTF,'O7_explicit_embedding_calls':embeddings,
      'primary':O5+O7,'technical_repeats_in_scientific_n':False}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--controller-admission',required=True,type=Path)
    p.add_argument('--controller-admission-sha',required=True);p.add_argument('--root',type=Path);p.add_argument('--handshake-dir',type=Path)
    p.add_argument('--request',type=Path);p.add_argument('--request-sha');p.add_argument('--output',type=Path)
    modes=p.add_mutually_exclusive_group(required=True)
    for name in ('run','stage-ready','recover','bootstrap-job','launch-worker','cpu-task'):modes.add_argument('--'+name,action='store_true')
    args=p.parse_args(argv);require(__debug__,'Optimized Python prohibited');sys.dont_write_bytecode=True
    lib='/share/apps/rc/software/Singularity/3.5.2-GCC-5.4.0-2.26/lib'
    os.environ['LD_LIBRARY_PATH']=':'.join([lib]+[x for x in os.environ.get('LD_LIBRARY_PATH','').split(':') if x and x!=lib])
    config_pin={'path':str(args.controller_admission),'sha256':args.controller_admission_sha}
    if args.cpu_task:
        require(args.request is not None and args.request_sha is not None and args.output is not None,'Complete actual CPU task invocation required')
        return cpu_task(config_pin,{'path':str(args.request),'sha256':args.request_sha},args.output)
    if args.bootstrap_job:return bootstrap_job(config_pin,args.handshake_dir)
    if args.launch_worker:return launch_worker(config_pin,args.handshake_dir)
    require(args.root is not None and args.root.is_absolute(),'Absolute new formal runtime root required')
    if args.recover:
        H=helper();answer={'read_only':True,'controller_restarted':False,'sbatch_calls':0}
        for name in ('controller_state.json','controller.pid.json'):
            path=args.root/name
            if path.is_file():answer[name]=H.read(path)
        print(json.dumps(answer));return 0
    return run(config_pin,args.root,args.stage_ready)



if __name__=='__main__':raise SystemExit(main())
