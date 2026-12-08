#!/usr/bin/env python3
"""Planned single-writer Gemma formal dispatcher. No submission before real gates.

Workers own attempt payloads. This controller alone owns scheduler intents,
physical parent reconciliation, controller state and results. Stable polling is
900s; allocated batch launchers have a conservative 1200s admission deadline.
"""
import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import platform
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
import traceback
import tarfile
import tempfile

STUDY = 'cross_model_replication_20261113'
SINGULARITY = '/share/apps/rc/software/Singularity/3.5.2-GCC-5.4.0-2.26/bin/singularity'
POLL = 900
READY = 1200
RPC = 10


def require(ok, message):
    if not ok: raise RuntimeError(message)


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('x',encoding='utf-8') as f: json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def append(path,value):
    with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(value,sort_keys=True,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())


def pin(path):return {'path':str(Path(path).absolute()),'sha256':sha(path)}


def command(argv, *, timeout=RPC, cwd=None):
    result=subprocess.run(argv,cwd=cwd,universal_newlines=True,encoding="utf-8",stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
    require(result.returncode==0,'Command failed: '+str(argv[0])+': '+result.stderr[-2000:])
    return result.stdout


def module(path, expected):
    require(sha(path)==expected,'Pinned executable source changed')
    spec=importlib.util.spec_from_file_location('formal_controller_dependency_'+Path(path).stem,path)
    require(spec and spec.loader,'Source cannot be imported')
    value=importlib.util.module_from_spec(spec);sys.modules[spec.name]=value;spec.loader.exec_module(value)
    return value


def exact_parent(formal, job, output):
    raw=command(['sacct','-n','-P','-j',str(job),'--format=JobIDRaw,State,ElapsedRaw,AllocCPUS,AllocTRES,TimelimitRaw,ExitCode'])
    value={'schema':'slurm-parent-accounting-v1','job_id':str(job),'raw_sacct':raw,'observed_unix_time':time.time()}
    destination=Path(output)/('parent_'+str(job)+'_'+str(int(time.time()*1000000000))+'.json')
    write(destination,value)
    return pin(destination),formal.parent_observation(pin(destination),job)


def planned_intents(formal):
    result=[]
    for key,units in formal.expected_work_plan().items():
        phase,purpose,seed,arm=key.split(':')
        result.append({'intent_id':key,'work_key':key,'work_units':units,'phase':phase,'purpose':purpose,
          'seed':int(seed),'arm':arm,'status':'reserve' if phase=='resume-reserve' else 'planned',
          'job_id':None,'resume_count':0})
    return result


def work_limit(formal,item,rates):
    return int(math.ceil(formal.parent_work_bound(item['work_key'],item['work_units'],rates)/60))*60


def effective(state,key):
    matches=[x for x in state['intents'] if x.get('work_key')==key and not x.get('replacement_intent_id')]
    require(len(matches)==1,'Logical work has zero or multiple active intents')
    return matches[0]


def completed(state,key):return effective(state,key)['status']=='complete'


def science_keys(formal,phase):return [f'{phase}:scientific:{seed}:{arm}' for seed in formal.SEEDS for arm in formal.ARMS]


def eligible(state,formal):
    train=science_keys(formal,'train')
    if not all(completed(state,k) for k in train):
        return [effective(state,k) for k in train if effective(state,k)['status']=='planned']
    if not state.get('all_nine_training_integrity'):return []
    technical=f'train:technical_replay:{formal.SEEDS[0]}:M_E00'
    o5=science_keys(formal,'o5')
    choices=[]
    if effective(state,technical)['status']=='planned':choices.append(effective(state,technical))
    choices += [effective(state,k) for k in o5 if effective(state,k)['status']=='planned']
    technical_o5=f'o5:technical_replay:{formal.SEEDS[0]}:M_E00'
    if completed(state,technical) and state.get('full_technical_training_review') and completed(state,f'o5:scientific:{formal.SEEDS[0]}:M_E00') and effective(state,technical_o5)['status']=='planned':choices.append(effective(state,technical_o5))
    if choices:return choices
    if not all(completed(state,k) for k in [*o5,technical,technical_o5]):return []
    if not state.get('full_technical_O5_review'):return []
    probe=f'o7_probe:engineering_probe:{formal.SEEDS[0]}:MIXED_O7'
    if effective(state,probe)['status']=='planned':return [effective(state,probe)]
    if not completed(state,probe) or not state.get('o7_inference_numerical_review'):return []
    return [effective(state,f'o7:scientific:{s}:MIXED_O7') for s in formal.SEEDS
            if effective(state,f'o7:scientific:{s}:MIXED_O7')['status']=='planned']


def validate_container(config):
    gpu=config['container_prefix_gpu'];cpu=config['container_prefix_cpu']
    require(isinstance(gpu,list) and gpu and gpu[0]==SINGULARITY and '--nv' in gpu and '--cleanenv' in gpu,
            'Exact approved GPU container command required')
    require(cpu==[x for x in gpu if x!='--nv'],'CPU audit must use identical container without --nv')
    require(Path(config['python']).is_absolute(),'Pinned absolute container Python required')


def preflight(config_pin):
    config=read(config_pin['path']);require(sha(config_pin['path'])==config_pin['sha256'],'Controller admission SHA changed')
    require(config.get('schema')=='gemma-formal-controller-admission-v1' and config.get('runtime_ready') is True
      and config.get('dispatch_enabled') is True and config.get('scope')=='O5_O7_nine_models','Actual formal controller admission not enabled')
    sources={Path(x['path']).name:x for x in config['source_pins']}
    require(Path(__file__).name in sources and sha(__file__)==sources[Path(__file__).name]['sha256'],'Controller source not frozen')
    formal=module(sources['gemma_formal_worker.py']['path'],sources['gemma_formal_worker.py']['sha256'])
    for item in config['source_pins']:formal.pin_file(item)
    checkout=Path(config['source_checkout']);release=read(formal.pin_file(config['source_release']))
    require(checkout.is_absolute() and Path(__file__).resolve().is_relative_to(checkout.resolve())
      and release.get('source_clean') is True and release.get('code_commit')==config['code_commit'],'Controller clean release missing')
    require(command(['git','rev-parse','HEAD'],timeout=30,cwd=checkout).strip()==config['code_commit']
      and not command(['git','status','--porcelain'],timeout=30,cwd=checkout).strip(),'Controller checkout dirty/different HEAD')
    for item in config['source_pins']:
        path=Path(item['path']).resolve();require(path.is_relative_to(checkout.resolve()),'Executable source outside admitted checkout')
        command(['git','ls-files','--error-unmatch','--',str(path.relative_to(checkout.resolve()))],timeout=30,cwd=checkout)
    require(config.get('seeds')==list(formal.SEEDS),'Controller/O7 replicate seed map changed')
    base=read(formal.pin_file(config['formal_template']));o7=read(formal.pin_file(config['o7_template']))
    require(base.get('schema')=='gemma-formal-admission-v1' and o7.get('schema')=='gemma-o7-admission-v1','Wrong worker template schemas')
    require(base['code_commit']==config['code_commit'] and o7['code_commit']==config['code_commit'],'Mixed runtime source release')
    formal.validate_config(read(formal.pin_file(base['config'])))
    require(base.get('batch8_policy_revision')==o7.get('batch8_policy_revision') and base.get('batch8_policy_revision'), 'Mixed/absent approved primary scoring policy')
    for field in ('reproduction_acceptance_revision','pilot_failure_evidence_audit','score_tolerance_review'):
        require(base.get(field)==o7.get(field) and base.get(field), 'Mixed/absent actual statistical acceptance scope/evidence: '+field)
    pilot=module(sources['gemma_pilot_worker.py']['path'],sources['gemma_pilot_worker.py']['sha256'])
    pilot.verify_cpu_gate(base);formal.verify_pilot(base,pilot)
    projection=read(formal.pin_file(config['measured_full_projection']))
    require(projection.get('schema')=='gemma-measured-full-projection-v3' and projection.get('work_totals')==formal.WORK_TOTALS
      and projection.get('deterministic_parent_overheads')==formal.expected_deterministic_parent_overheads()
      and projection['deterministic_parent_overheads']['startup_handshake_seconds_per_parent']==READY,'Projection omits full deterministic ready/stop bound')
    review=read(formal.pin_file(config['final_projection_review']))
    require(review.get('schema')=='gemma-final-projection-review-v1' and review.get('reviewed') is True
      and review.get('projection_sha256')==config['measured_full_projection']['sha256']
      and review.get('formal_sha256')==sources['gemma_formal_worker.py']['sha256']
      and review.get('all_actual_measurement_sources_and_required_shapes_reviewed') is True,
      'Actual complete projection has not independently passed final review')
    components=projection.get('components',[])
    require(len(components)==len(formal.WORK_TOTALS) and {x['kind'] for x in components}==set(formal.WORK_TOTALS),'Projection work closure incomplete')
    rates={}
    for item in components:
        require(item.get('total_units')==formal.WORK_TOTALS[item['kind']] and item.get('margin_multiplier',0)>=1.30,'Projection units/margin changed')
        measured=formal.measurement_rate(item,base)
        require(math.isclose(item['upper_seconds_per_unit'],measured,rel_tol=1e-12,abs_tol=1e-9),'Projection rate not primitive-derived')
        rates[item['kind']]=measured*item['margin_multiplier']
    rates['__budget_verification_seconds']=formal.budget_verification_seconds(projection,base)
    validate_container(config['launch'])
    prior=[];seen=set()
    for entry in config['prior_parents']:
        observed=formal.parent_observation(entry['parent_accounting'])
        require(observed['terminal'] and observed['job_id'] not in seen,'Prior physical parents duplicated or active')
        seen.add(observed['job_id']);receipt=read(formal.pin_file(entry['receipt']))
        job=receipt.get('slurm_job_id') or receipt.get('result',{}).get('identity',{}).get('slurm_job_id')
        require(str(job)==observed['job_id'],'Prior receipt/raw parent differ')
        prior.append({'intent_id':'prior:'+observed['job_id'],'job_id':observed['job_id'],'phase':entry['role'],
          'accounting_only':True,'work_units':{},'status':'complete','full_limit_seconds':observed['limit_seconds'],
          'parent_accounting':entry['parent_accounting'],'reconciled_attempt':entry['receipt'],
          'admission_sha256':receipt.get('admission_sha256'),'observation':observed})
    # Independently require original prior failures, all four original phases
    # (including two preserved category-gate FAILED parents), and all
    # calibration measurement parents. No boolean "all prior included" bypass.
    required=set(formal.pilot_prior_parent_pins(base))
    for binding in base['pilot_evidence'].values():
        r=read(formal.pin_file(binding['receipt']));required.add(formal.receipt_parent_job_id(r))
    for component in components:
        measurement=read(formal.pin_file(component['measurement_receipt']))
        for item in measurement['observations']:
            r=read(formal.pin_file(item['attempt']['receipt']));required.add(str(r.get('slurm_job_id') or r['result']['identity']['slurm_job_id']))
    require(required<=seen,'Prior failure/pilot/development calibration allocation omitted')
    return config,formal,base,o7,rates,prior


def canonical_source(config,name):
    values=[x['path'] for x in config['source_pins'] if Path(x['path']).name==name]
    require(len(values)==1,'Canonical executable source missing/duplicated')
    return values[0]


def inside(path,root):
    return os.path.commonpath([str(Path(path).resolve()),str(Path(root).resolve())])==str(Path(root).resolve())


def materialize_source(config):
    archive=config['source_repo_archive'];path=Path(archive['path'])
    require(path.is_absolute() and path.is_file() and not path.is_symlink() and path.stat().st_size<=10*(1<<20)
      and sha(path)==archive['sha256'],'Clean complete Git repository archive missing/SHA changed')
    parent=Path(tempfile.mkdtemp(prefix='schema_gemma_clean_source_'));target=parent/'repo';target.mkdir()
    with tarfile.open(str(path),'r:*') as bundle:
        total=0;names=set()
        for item in bundle.getmembers():
            relative=Path(item.name)
            require(not relative.is_absolute() and '..' not in relative.parts and str(relative) not in names
              and (item.isfile() or item.isdir()),'Unsafe/duplicate/symlink clean source archive member')
            names.add(str(relative));total+=item.size
            require(total<=64*(1<<20) and inside(target/relative,target),'Source archive escapes bounded node-local repository')
        bundle.extractall(str(target))
    require((target/'.git').is_dir() and not (target/'.git/objects/info/alternates').exists(),
      'Archive must contain an independent complete .git, not a bundle/gitdir pointer/alternate')
    env=os.environ.copy();env['GIT_OPTIONAL_LOCKS']='0'
    for argv in (['git','rev-parse','HEAD'],['git','status','--porcelain']):
        result=subprocess.run(argv,cwd=str(target),env=env,universal_newlines=True,encoding="utf-8",stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
        require(result.returncode==0,'Node-local Git checkout verification failed')
        if argv[-1]=='HEAD':require(result.stdout.strip()==config['code_commit'],'Materialized Git HEAD differs')
        else:require(not result.stdout.strip(),'Materialized source checkout is not clean')
    canonical=Path(config['source_checkout'])
    for item in config['source_pins']:
        actual=target/Path(item['path']).relative_to(canonical)
        require(actual.is_file() and not actual.is_symlink() and sha(actual)==item['sha256'],'Materialized executable source SHA differs')
    write(parent/'source_materialization_receipt.json',{'schema':'gemma-node-local-clean-source-materialization-v1','passed':True,
      'source_archive_sha256':archive['sha256'],'code_commit':config['code_commit'],'all_source_SHAs_verified':True,
      'local_repo':str(target),'canonical_read_only_bind':config['source_checkout'],'GIT_OPTIONAL_LOCKS':'0'})
    return str(target)


def bound_container(prefix,local_repo,canonical):
    require(isinstance(prefix,list) and prefix and prefix[0]==SINGULARITY,'Wrong approved container prefix')
    # The final argument is the frozen image; insert the narrow child bind after
    # existing parent/env binds, preserving the canonical path seen by pathlib.
    require(prefix[-1].endswith('.sif'),'Explicit final image argument required')
    return prefix[:-1]+['--bind',str(local_repo)+':'+str(canonical)+':ro',prefix[-1]]


class HostFormal:
    """Python3.6-only arithmetic/metadata proxy; never imports formal/torch."""
    def __init__(self,export):
        self.SEEDS=tuple(export['seeds']);self.ARMS=tuple(export['arms']);self.CORE_SHA=export['core_sha256'];self.REVISION=export['model_revision']
        self.WORK_TOTALS=export['work_totals'];self.plan=export['work_plan'];self.fixed=export['deterministic_parent_overheads']
    def expected_work_plan(self):return self.plan
    def parent_work_bound(self,key,units,rates):
        require(key in self.plan and units==self.plan[key],'Host work key differs from CPU-verified plan')
        return sum(count*rates[kind] for kind,count in units.items())+self.fixed['startup_handshake_seconds_per_parent']+self.fixed['stop_guard_seconds_by_work_phase'][key.split(':')[0]]+rates.get('__budget_verification_seconds',0)
    def pin_file(self,value):
        path=Path(value['path']);require(path.is_absolute() and path.is_file() and not path.is_symlink() and sha(path)==value['sha256'],'Host source/artifact pin changed');return path
    def rows(self,path):
        with Path(path).open(encoding="utf-8") as stream:return [json.loads(line) for line in stream]
    def members(self,root,value):
        files=value.get('files');require(isinstance(files,list) and files,'Empty checkpoint member manifest')
        seen=set()
        for item in files:
            relative=Path(item['path']);path=Path(root)/relative
            require(not relative.is_absolute() and '..' not in relative.parts and str(relative) not in seen
              and inside(path,root) and path.is_file() and not path.is_symlink(),'Unsafe/missing checkpoint member')
            require(path.stat().st_size==item['bytes'] and sha(path)==item['sha256'],'Checkpoint SHA/size changed');seen.add(str(relative))
        return seen
    def parent_observation(self,value,expected_job=None):
        data=read(self.pin_file(value));job=str(data.get('job_id'))
        require(data.get('schema')=='slurm-parent-accounting-v1' and re.fullmatch('[0-9]+',job)
          and (expected_job is None or job==str(expected_job)),'Wrong exact parent identity')
        found=[row.split('|') for row in data['raw_sacct'].splitlines() if row.split('|')[0]==job]
        require(len(found)==1 and len(found[0])>=7,'Missing/duplicate actual exact parent')
        row=found[0];state=row[1].split()[0].rstrip('+');elapsed=int(row[2]);cpus=int(row[3]);limit=int(row[5])*60
        tres=dict(x.split('=',1) for x in row[4].split(',') if '=' in x)
        gpu=int(tres['gres/gpu']) if 'gres/gpu' in tres else sum(int(v) for k,v in tres.items() if k.startswith('gres/gpu:'))
        require(limit>0 and elapsed>=0 and ((state=='PENDING' and gpu==cpus==elapsed==0) or (gpu==1 and cpus==4)),
          'Actual parent differs from 1GPU/4CPU/full time contract')
        terminal=state in ('COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','PREEMPTED','OUT_OF_MEMORY','BOOT_FAIL','DEADLINE')
        return {'job_id':job,'state':state,'terminal':terminal,'elapsed_seconds':elapsed,'allocated_GPUs':gpu,'allocated_CPUs':cpus,
          'limit_seconds':limit,'exit_code':row[6],'actual_observed_GPU_seconds':elapsed*gpu,'actual_observed_CPU_seconds':elapsed*cpus}


def prepare_static(config_pin,output):
    gate=preflight(config_pin);config,formal,base,o7,rates,prior=gate
    output=Path(output);require(not output.exists(),'CPU static export must be new');output.mkdir()
    value={'schema':'gemma-formal-CPU-static-gates-v1','passed':True,'controller_admission_sha256':config_pin['sha256'],
      'controller_source_sha256':sha(__file__),'formal_source_sha256':sha(formal.__file__),'base':base,'o7':o7,'rates':rates,'prior':prior,
      'work_plan':formal.expected_work_plan(),'work_totals':formal.WORK_TOTALS,'deterministic_parent_overheads':formal.expected_deterministic_parent_overheads(),
      'seeds':list(formal.SEEDS),'arms':list(formal.ARMS),'model_revision':formal.REVISION,'core_sha256':formal.CORE_SHA,
      'actual_read_only_Git_and_primitive_measurements_reverified':True,'GPU_dispatch_by_this_export':False}
    write(output/'static_gates.json',value);return 0


def host_preflight(config_pin,root):
    require(sha(config_pin['path'])==config_pin['sha256'],'Host controller admission changed')
    config=read(config_pin['path'])
    require(config.get('schema')=='gemma-formal-controller-admission-v1' and config.get('runtime_ready') is True
      and config.get('dispatch_enabled') is True,'Actual controller dispatch not enabled')
    own=[x for x in config['source_pins'] if Path(x['path']).name=='gemma_formal_controller.py']
    require(len(own)==1 and sha(__file__)==own[0]['sha256'],'Host SHA-copy source differs from frozen archive')
    validate_container(config['launch']);local=materialize_source(config)
    config['host_local_clean_repo']=local;config['original_controller_admission']=config_pin
    output=Path(root)/('static_gates_'+str(int(time.time()*1000000000)))
    env=os.environ.copy();env.update(GIT_OPTIONAL_LOCKS='0',SINGULARITYENV_GIT_OPTIONAL_LOCKS='0',
      SINGULARITYENV_CUDA_VISIBLE_DEVICES='',CUDA_VISIBLE_DEVICES='')
    argv=bound_container(config['launch']['container_prefix_cpu'],local,config['source_checkout'])+[config['launch']['python'],'-B',
      canonical_source(config,'gemma_formal_controller.py'),'--prepare-static','--admission',config_pin['path'],'--admission-sha',config_pin['sha256'],'--output',str(output)]
    result=subprocess.run(argv,env=env,universal_newlines=True,encoding="utf-8",stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=config['CPU_static_limit_seconds'])
    require(result.returncode==0,'Actual container CPU static gates failed: '+result.stderr[-2000:])
    export=read(output/'static_gates.json')
    require(export.get('passed') is True and export.get('controller_admission_sha256')==config_pin['sha256']
      and export.get('controller_source_sha256')==own[0]['sha256'],'CPU static gate export source/admission differs')
    return config,HostFormal(export),export['base'],export['o7'],export['rates'],export['prior']


def bootstrap_batch(config_pin,handshake):
    require(sha(config_pin['path'])==config_pin['sha256'],'Batch bootstrap admission changed')
    config=read(config_pin['path']);started=time.time()
    captured=time.monotonic();raw=command(['sacct','-n','-P','-j',os.environ['SLURM_JOB_ID'],'--format=JobIDRaw,State,ElapsedRaw,AllocCPUS,AllocTRES,TimelimitRaw,ExitCode'])
    clock=Path(handshake)/'node_parent_clock.json'
    write(clock,{'schema':'slurm-parent-accounting-v1','job_id':os.environ['SLURM_JOB_ID'],'raw_sacct':raw,
      'capture_monotonic':captured,'capture_hostname':platform.node(),'capture_precedes_sacct_RPC':True})
    local=materialize_source(config)
    os.environ['SINGULARITYENV_GEMMA_BOOTSTRAP_START_UNIX_TIME']=str(started)
    os.environ['SINGULARITYENV_GIT_OPTIONAL_LOCKS']='0'
    argv=bound_container(config['launch']['container_prefix_gpu'],local,config['source_checkout'])+[config['launch']['python'],'-B',
      canonical_source(config,'gemma_formal_controller.py'),'--launch-worker','--handshake-dir',str(handshake),'--ready-deadline',str(READY)]
    os.execv(argv[0],argv)


def budget_operands(state,formal,rates,new=None):
    settled=reserved=observed_active=0;active=0
    for item in state['intents']:
        if item.get('job_id') is None:continue
        o=item['observation']
        if o['terminal']:settled+=o['actual_observed_GPU_seconds']
        else:reserved+=item['full_limit_seconds'];observed_active+=o['actual_observed_GPU_seconds'];active+=1
    remaining=0
    for item in state['intents']:
        if item.get('job_id') is None and item.get('work_units'):
            remaining+=formal.parent_work_bound(item['work_key'],item['work_units'],rates)
    if new:
        remaining-=formal.parent_work_bound(new['work_key'],new['work_units'],rates)
        reserved+=work_limit(formal,new,rates);active+=1
    require(active<=4 and settled+reserved+remaining+60<=360000,'Full physical parents/reservations/remaining matrix exceed budget or slots')
    return {'settled_GPU_seconds':settled,'active_pending_full_reserved_GPU_seconds':reserved,
      'remaining_required_matrix_upper_bound_seconds':remaining,'active_actual_GPU_seconds':observed_active,
      'active_parent_count':active,'total_bound_plus_buffer':settled+reserved+remaining+60}


def worker_arguments(item,admission_path,admission_sha,output,config):
    source={Path(x['path']).name:x['path'] for x in config['source_pins']}
    if item['phase'] in ('train','o5'):
        args=[source['gemma_formal_worker.py'],'--admission',str(admission_path),'--admission-sha',admission_sha,
          '--phase',item['phase'],'--seed',str(item['seed']),'--arm',item['arm'],'--purpose',item['purpose'],
          '--attempt-id',item['attempt_id'],'--output',str(output)]
        if item.get('resume_admission'):
            args += ['--resume-from',item['resume_checkpoint'],'--resume-receipt',item['resume_admission']['path'],
                     '--resume-receipt-sha',item['resume_admission']['sha256']]
        return args
    return [source['gemma_o7_worker.py'],'--mode','inference-probe' if item['phase']=='o7_probe' else 'execute',
      '--admission',str(admission_path),'--admission-sha',admission_sha,'--replicate',str(config['seeds'].index(item['seed'])+1),
      '--attempt-id',item['attempt_id'],'--output',str(output)]


def batch_script(config,item,handshake_dir):
    launch=config['launch'];database=read(read(config['formal_template']['path'])['inputs'][str(item['seed'])]['database']['path'])
    argv=[*launch['container_prefix_gpu'],launch['python'],'-B',canonical_source(config,'gemma_formal_controller.py'),'--launch-worker',
      '--handshake-dir',str(handshake_dir),'--ready-deadline',str(READY)]
    exports=['SLURM_JOB_ID','SLURM_CPUS_PER_TASK','SLURM_MEM_PER_NODE','CUDA_VISIBLE_DEVICES']
    script=['#!/bin/bash','set -euo pipefail','export LC_ALL=C',
      'export LD_LIBRARY_PATH=/share/apps/rc/software/Singularity/3.5.2-GCC-5.4.0-2.26/lib:${LD_LIBRARY_PATH:-}']
    for key in exports:
        script += [f'test -n "${{{key}:-}}"',f'export SINGULARITYENV_{key}="${key}"']
    values={'PYTHONHASHSEED':str(database['streams']['python']),'CUBLAS_WORKSPACE_CONFIG':':4096:8',
      'OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1','PYTHONUTF8':'1',
      'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1'}
    for key,value in values.items():script.append('export SINGULARITYENV_'+key+'='+shlex.quote(value))
    script += ['export GIT_OPTIONAL_LOCKS=0','export SINGULARITYENV_GIT_OPTIONAL_LOCKS=0',
      'exec '+shlex.quote(config['host_python'])+' -B '+shlex.quote(str(Path(__file__).resolve()))+
      ' --bootstrap-batch --controller-admission '+shlex.quote(config['original_controller_admission']['path'])+
      ' --controller-admission-sha '+shlex.quote(config['original_controller_admission']['sha256'])+
      ' --handshake-dir '+shlex.quote(str(handshake_dir)),'']
    return '\n'.join(script)


def launch_worker(directory,deadline):
    require(deadline==READY,'Launcher deadline differs from frozen projection')
    require(os.environ.get('SLURM_CPUS_PER_TASK')=='4' and os.environ.get('SLURM_MEM_PER_NODE')=='49152'
      and os.environ.get('CUDA_VISIBLE_DEVICES') and re.fullmatch(r'[0-9]+',os.environ.get('SLURM_JOB_ID','')),
      'Cleanenv lost actual Slurm CPU/memory/GPU/parent identity')
    start=time.monotonic();directory=Path(directory)
    bootstrap_start=float(os.environ.get('GEMMA_BOOTSTRAP_START_UNIX_TIME',str(time.time())))
    prior_startup_seconds=max(0.0,time.time()-bootstrap_start)
    require(directory.is_dir() and not (directory/'startup.json').exists(),'Startup handoff already exists')
    write(directory/'startup.json',{'job_id':os.environ['SLURM_JOB_ID'],'started_unix_time':bootstrap_start,
      'source_materialization_and_container_start_seconds_observed':prior_startup_seconds,
      'environment':{k:os.environ[k] for k in ('SLURM_JOB_ID','SLURM_CPUS_PER_TASK','SLURM_MEM_PER_NODE','CUDA_VISIBLE_DEVICES')},
      'deterministic_ready_deadline_seconds':deadline})
    while time.monotonic()-start+prior_startup_seconds<deadline:
        if (directory/'handoff.json').is_file():
            handoff=read(directory/'handoff.json')
            require(handoff['job_id']==os.environ['SLURM_JOB_ID'] and sha(handoff['admission']['path'])==handoff['admission']['sha256'],
                    'Handoff actual job/admission identity drift')
            args=handoff['worker_arguments'];require(isinstance(args,list) and args and Path(args[0]).name in ('gemma_formal_worker.py','gemma_o7_worker.py'),'Invalid worker executable')
            write(directory/'launcher_acceptance.json',{'job_id':os.environ['SLURM_JOB_ID'],
              'allocated_idle_wait_seconds_observed':time.monotonic()-start+prior_startup_seconds,'admission_sha256':handoff['admission']['sha256'],
              'Slurm_parent_elapsed_includes_this_wait_once':True})
            clock=directory/'node_parent_clock.json';require(clock.is_file(),'Actual node parent clock missing')
            args=args+['--parent-accounting',str(clock),'--parent-accounting-sha',sha(clock)]
            os.execv(sys.executable,[sys.executable,'-B',*args])
        time.sleep(1)
    write(directory/'launcher_failure.json',{'job_id':os.environ['SLURM_JOB_ID'],'allocated_idle_wait_seconds_observed':time.monotonic()-start+prior_startup_seconds,
      'reason':'No actual RUNNING-parent admission before deterministic deadline','never_resubmit_automatically':True})
    raise RuntimeError('Actual allocated startup admission deadline exceeded')


def binding(item):
    return {'receipt':item['worker_receipt'],'root':item['output'],'parent_accounting':item['parent_accounting']}


def publish_admission(root,state,item,gate):
    config,formal,base,o7,rates,_=gate
    require(item['observation']['state']=='RUNNING' and item['observation']['elapsed_seconds']<READY and item['observation']['allocated_GPUs']==1
      and item['observation']['allocated_CPUs']==4,'Unallocated PENDING observation cannot authorize worker')
    startup=read(Path(item['handshake'])/'startup.json')
    require(str(startup['job_id'])==str(item['job_id']) and time.time()-startup['started_unix_time']<READY,
            'Startup actual identity/deadline differs')
    snap=root/'snapshots'/('admission_'+str(item['job_id']));snap.mkdir()
    # Immutable snapshots remain valid while the live controller state advances.
    write(snap/'controller_state.json',state)
    queue={'schema':'gemma-squeue-snapshot-v1','raw_squeue':command(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j|%T|%k'])}
    write(snap/'queue.json',queue)
    ledger={'schema':'gemma-controller-intent-inventory-v1','scope':'O5_O7_nine_models','model_revision':formal.REVISION,
      'work_totals':formal.WORK_TOTALS,'intents':state['intents'],'controller_states':[pin(snap/'controller_state.json')],
      'queue_snapshot':pin(snap/'queue.json')}
    write(snap/'inventory.json',ledger)
    operands=budget_operands(state,formal,rates)
    parent_budget={'schema':'gemma-parent-budget-admission-v3','intent_id':item['intent_id'],'phase':item['phase'],
      'seed':item['seed'],'arm':item['arm'],'purpose':item['purpose'],'internal_total_cap_seconds':360000,'buffer_seconds':60,
      'allocated_GPUs':1,'allocated_CPUs':4,'memory_GiB':48,'measured_projection_sha256':config['measured_full_projection']['sha256'],
      'controller_intent_inventory':pin(snap/'inventory.json'),**{k:operands[k] for k in ('settled_GPU_seconds','active_pending_full_reserved_GPU_seconds','remaining_required_matrix_upper_bound_seconds')}}
    write(snap/'parent_budget.json',parent_budget)
    admission=copy.deepcopy(base if item['phase'] in ('train','o5') else o7)
    admission.update(runtime_ready=True,dispatch_enabled=True,intent_id=item['intent_id'],phase=item['phase'],seed=item['seed'],
      arm=item['arm'],purpose=item['purpose'],attempt_id=item['attempt_id'],output=item['output'],
      measured_full_projection=config['measured_full_projection'],parent_budget_admission=pin(snap/'parent_budget.json'))
    if state.get('all_nine_training_integrity'):admission['all_nine_training_integrity']=state['all_nine_training_integrity']
    reference=effective(state,f'train:scientific:{formal.SEEDS[0]}:M_E00')
    if item['phase']=='train' and item['purpose']=='technical_replay':admission['scientific_reference']=binding(reference)
    if item['phase']=='o5':
        endpoint=effective(state,f"train:{item['purpose']}:{item['seed']}:{item['arm']}")
        admission['trained_endpoint']=binding(endpoint)
        if item['purpose']=='technical_replay':
            admission['scientific_O5_reference']=binding(effective(state,f'o5:scientific:{formal.SEEDS[0]}:M_E00'))
            admission['scientific_reference']=binding(reference)
            admission['technical_training_reference']=binding(endpoint)
            admission['self_training_admission']=reference['worker_admission']
            admission['full_technical_training_review']=state['full_technical_training_review']
    if item['phase'] in ('o7','o7_probe'):
        admission['replicate']=formal.SEEDS.index(item['seed'])+1
        admission['formal_training_admission']=reference['worker_admission']
        admission['scientific_reference']=binding(reference)
        admission['technical_training_reference']=binding(effective(state,f'train:technical_replay:{formal.SEEDS[0]}:M_E00'))
        admission['full_technical_training_review']=state['full_technical_training_review']
        admission['scientific_O5_reference']=binding(effective(state,f'o5:scientific:{formal.SEEDS[0]}:M_E00'))
        admission['technical_O5_reference']=binding(effective(state,f'o5:technical_replay:{formal.SEEDS[0]}:M_E00'))
        admission['full_technical_O5_review']=state['full_technical_O5_review']
        if item['phase']=='o7':
            admission['o7_inference_probe']=binding(effective(state,f'o7_probe:engineering_probe:{formal.SEEDS[0]}:MIXED_O7'))
            admission['o7_inference_numerical_review']=state['o7_inference_numerical_review']
    write(snap/'worker_admission.json',admission);item['worker_admission']=pin(snap/'worker_admission.json')
    argv=worker_arguments(item,snap/'worker_admission.json',item['worker_admission']['sha256'],Path(item['output']),config)
    write(Path(item['handshake'])/'handoff.json',{'job_id':str(item['job_id']),'admission':item['worker_admission'],'worker_arguments':argv})
    item['status']='running';append(root/'events.jsonl',{'event':'actual_RUNNING_parent_admission_published','job_id':item['job_id'],'intent_id':item['intent_id']})


def submit(root,state,item,gate):
    config,formal,base,o7,rates,_=gate
    budget_operands(state,formal,rates,new=item)
    rawqueue=command(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j|%T|%k'])
    known={str(x['job_id']) for x in state['intents'] if x.get('job_id')}
    for line in rawqueue.splitlines():
        row=line.split('|')
        if len(row)>=4 and ('cmgemma' in row[1] or STUDY in row[3]):require(row[0] in known,'Unrecorded matching live parent; never duplicate submit')
    key=re.sub('[^a-zA-Z0-9_]','_',item['intent_id']);item['attempt_id']=key
    item['output']=str(root/'attempts'/key);item['handshake']=str(root/'handshakes'/key)
    require(not Path(item['output']).exists() and not Path(item['handshake']).exists(),'Attempt or startup namespace exists')
    Path(item['handshake']).mkdir();item['full_limit_seconds']=work_limit(formal,item,rates);item['status']='intended'
    write(root/'controller_state.json',state)
    script=root/'jobs'/(key+'.sbatch');script.write_text(batch_script(config,item,Path(item['handshake'])),encoding="utf-8")
    try:
        result=command(['sbatch','--parsable','--partition=gpu','--gres=gpu:ampere:1','--cpus-per-task=4','--mem=48G',
          '--time='+str(item['full_limit_seconds']//60),'--job-name=cmgemma_formal_'+key[:40],
          '--comment='+STUDY+':'+item['intent_id'],'--output='+str(root/'logs'/(key+'-%j.out')),
          '--error='+str(root/'logs'/(key+'-%j.err')),str(script)],timeout=30).strip()
        require(re.fullmatch(r'[0-9]+(?:;[A-Za-z0-9_.-]+)?',result),'Ambiguous sbatch acknowledgement; preserve intent and stop')
        item['job_id']=result.split(';')[0];item['status']='submitted'
        item['observation']={'job_id':item['job_id'],'terminal':False,'state':'PENDING','actual_observed_GPU_seconds':0}
        append(root/'events.jsonl',{'event':'sbatch_acknowledged','intent_id':item['intent_id'],'job_id':item['job_id']})
    except BaseException:
        item['status']='submission_ambiguous';write(root/'controller_state.json',state);raise
    write(root/'controller_state.json',state)


def once_resume(root,state,item,formal):
    require(item["phase"]=="train" and item["observation"]["state"] in ("PREEMPTED","TIMEOUT","NODE_FAIL")
            and item.get("resume_count",0)==0 and item.get("worker_admission"), "Not an allowed complete-checkpoint once-resume interruption")
    original=Path(item["output"]);identity_pin=pin(original/"science_identity.json");identity=read(identity_pin["path"])
    intent_pin=pin(original/"intent.json");intent=read(intent_pin["path"])
    require(str(intent.get("slurm_job_id"))==str(item["job_id"]) and intent.get("resume_count")==0,
            "Interrupted worker identity/resume count differs")
    checkpoints=[]
    for path in original.glob("checkpoint_*"):
        if not path.is_dir() or path.is_symlink() or ".partial" in path.name or not (path/"manifest.json").is_file():continue
        manifest=read(path/"manifest.json");update=manifest.get("update")
        if manifest.get("schema")!="Gemma_complete_LoRA_checkpoint_v1" or type(update) is not int or not 0<update<1024:continue
        require(manifest.get("identity")==identity and manifest.get("cursor")==4*update,"Saved recovery checkpoint source/cursor differs")
        seen=formal.members(path,manifest)
        require({"state.pt","adapter/adapter_model.safetensors","adapter/adapter_config.json"}<=seen,
                "Recovery checkpoint omits mandatory complete state")
        checkpoints.append((update,path))
    require(checkpoints,"No complete positive-update checkpoint exists; retain failed attempt and stop")
    update,checkpoint=max(checkpoints,key=lambda value:value[0])
    trace_pin=pin(original/"trajectory.jsonl");trace=formal.rows(formal.pin_file(trace_pin))
    require([x.get("update") for x in trace if x.get("update",1025)<=update]==list(range(1,update+1)),
            "Original retained recovery trajectory prefix incomplete")
    record=root/"snapshots"/("resume_"+str(item["job_id"]));record.mkdir()
    original_files={"schema":"gemma-preserved-interrupted-attempt-members-v1","files":[
      {"path":str(path.relative_to(original)),"bytes":path.stat().st_size,"sha256":sha(path)}
      for path in sorted(original.rglob("*")) if path.is_file() and not path.is_symlink()]}
    write(record/"preserved_original_members.json",original_files)
    receipt_path=original/"receipt.json"
    if receipt_path.is_file():
        reconciliation=pin(receipt_path)
    else:
        write(record/"interrupted_parent_reconciliation.json",{"schema":"gemma-interrupted-attempt-reconciliation-v1",
          "passed":False,"slurm_job_id":item["job_id"],"admission_sha256":item["worker_admission"]["sha256"],
          "actual_parent":item["parent_accounting"],"original_intent":intent_pin,
          "preserved_original_members":pin(record/"preserved_original_members.json"),"controller_does_not_claim_worker_success":True})
        reconciliation=pin(record/"interrupted_parent_reconciliation.json")
    new=copy.deepcopy(item)
    for field in ("job_id","parent_accounting","worker_receipt","reconciled_attempt","worker_admission","admission_sha256",
                  "output","handshake","attempt_id","observation","full_limit_seconds"):
        new.pop(field,None)
    new.update(intent_id=item["intent_id"]+":resume1",status="planned",job_id=None,resume_count=1,
               resume_checkpoint=str(checkpoint))
    resume={"schema":"gemma-once-resume-admission-v1","resume_count":1,"same_science_identity":identity,
      "checkpoint":str(checkpoint),"checkpoint_manifest":pin(checkpoint/"manifest.json"),
      "original_parent_accounting":item["parent_accounting"],"original_intent":intent_pin,
      "original_science_identity":identity_pin,"original_trajectory":trace_pin,
      "preserved_original_members":pin(record/"preserved_original_members.json")}
    if item["purpose"]=="technical_replay":resume["original_technical_comparisons"]=pin(original/"technical_training_comparisons.jsonl")
    write(record/"resume_admission.json",resume);new["resume_admission"]=pin(record/"resume_admission.json")
    item.update(status="replaced",replacement_intent_id=new["intent_id"],reconciled_attempt=reconciliation,
                admission_sha256=item["worker_admission"]["sha256"])
    state["intents"].append(new)
    append(root/"events.jsonl",{"event":"allowed_once_complete_checkpoint_resume_intended","failed_job_id":item["job_id"],
      "new_intent_id":new["intent_id"],"retained_update":update,"old_payload_preserved":True,"scientific_new_model":False})


def reconcile(root,state,gate):
    config,formal,base,o7,rates,_=gate
    started=time.monotonic()
    # At most four active-parent RPCs, each with a 10s hard timeout. Startup
    # publication precedes any expensive payload acceptance or CPU tensor audit.
    active=[x for x in state['intents'] if x.get('job_id') and not x.get('observation',{}).get('terminal',False)]
    ordered=sorted(active,key=lambda x:not (Path(x['handshake'])/'startup.json').exists())
    for item in ordered:
        parent_pin,observation=exact_parent(formal,item['job_id'],root/'parent_observations')
        item['parent_accounting']=parent_pin;item['observation']=observation
        require(observation['limit_seconds']==item['full_limit_seconds'],'Actual parent full time differs from reserved intent')
    for item in active:
        if not item['observation']['terminal']:continue
        path=Path(item['output'])/'receipt.json'
        if item['observation']['state']!='COMPLETED' or item['observation']['exit_code']!='0:0':
            item['status']='failed';append(root/'events.jsonl',{'event':'terminal_parent_failure','intent_id':item['intent_id'],**item['observation']})
            once_resume(root,state,item,formal)
            continue
        require(path.is_file(),'Completed parent lacks actual worker receipt')
        receipt=read(path)
        require(receipt.get('passed') is True and str(receipt.get('slurm_job_id'))==str(item['job_id'])
          and receipt.get('admission_sha256')==item['worker_admission']['sha256'],'Actual worker acceptance missing or wrong admission/parent')
        manifest=Path(item['output'])/'artifact_manifest.json'
        require(sha(manifest)==receipt['artifact_manifest_sha256'],'Worker payload manifest changed')
        item['worker_receipt']=pin(path);item['reconciled_attempt']=pin(path);item['admission_sha256']=item['worker_admission']['sha256'];item['status']='complete'
        append(root/'results.jsonl',{'event':'actual_parent_terminal','work_key':item['work_key'],'intent_id':item['intent_id'],
          'scientific_model':item['phase']=='train' and item['purpose']=='scientific','receipt':pin(path),
          'physical_GPU_seconds':item['observation']['actual_observed_GPU_seconds'],
          'physical_CPU_seconds':item['observation']['actual_observed_CPU_seconds'],'Slurm_parent_counted_once':True})
    for item in ordered:
        observation=item['observation']
        if observation['state']=='RUNNING' and item['status']!='running' and (Path(item['handshake'])/'startup.json').is_file():
            publish_admission(root,state,item,gate)
    require(time.monotonic()-started<180,'Routine startup handshake RPC/FS batch exceeded conservative bound')
    state['budget']=budget_operands(state,formal,rates)


def audit_all_nine(request_pin,output):
    request=read(request_pin['path']);require(sha(request_pin['path'])==request_pin['sha256'],'CPU audit request changed')
    source=request['formal_source'];formal=module(source['path'],source['sha256'])
    admission=read(formal.pin_file(request['training_admission']))
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU audit CUDA visibility must be explicitly empty')
    import torch
    require(not torch.cuda.is_initialized(),'CPU audit initialized CUDA')
    output=Path(output);require(output.is_absolute() and not output.exists(),'CPU audit output must be exclusive');output.mkdir()
    start=time.monotonic();passed=False;failure=None
    try:
        entries=request['models'];require(len(entries)==9 and {(e['seed'],e['arm']) for e in entries}=={(s,a) for s in formal.SEEDS for a in formal.ARMS},'CPU all-nine grid incomplete')
        initial={}
        for entry in entries:
            _,_,result=formal.validate_training_terminal(entry['binding'],entry['seed'],entry['arm'],admission=admission)
            initial.setdefault(entry['seed'],set()).add(result['initial_adapter_sha256'])
        require(all(len(x)==1 for x in initial.values()) and not torch.cuda.is_initialized(),'CPU all-nine identity/finite/init gate failed')
        closure={'schema':'gemma-all-nine-training-integrity-v1','passed':True,'models':entries,'formal_source_sha256':source['sha256'],
          'actual_CPU_all_rows_and_stored_tensors_recomputed':True,'CUDA_initialized':False,'training_admission':request['training_admission']}
        write(output/'all_nine_training_integrity.json',closure);passed=True
    except BaseException as exc:
        failure={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()};write(output/'failure.json',failure)
    write(output/'receipt.json',{'schema':'gemma-all-nine-CPU-audit-receipt-v1','passed':passed,'failure':failure,
      'wall_seconds_observed':time.monotonic()-start,'allocated_GPU_seconds':None,'allocated_CPU_seconds':None,
      'resource_context':'CPU process inside identical container, no --nv; not an additional Slurm GPU parent'})
    return 0 if passed else 2


def audit_full_technical(request_pin,output):
    request=read(request_pin['path']);require(sha(request_pin['path'])==request_pin['sha256'],'CPU technical-review request changed')
    source=request['formal_source'];formal=module(source['path'],source['sha256'])
    context=request['context'];require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU technical review must hide CUDA')
    output=Path(output);require(output.is_absolute() and not output.exists(),'CPU technical review output must be exclusive');output.mkdir()
    started=time.monotonic();cpu_started=time.process_time();failure=None
    try:
        if request['kind']=='training':formal.verify_full_technical_training_review(context)
        elif request['kind']=='o5':formal.verify_full_technical_O5_review(context)
        else:raise RuntimeError('Unknown full technical review kind')
        import torch
        require(not torch.cuda.is_initialized(),'CPU full technical review initialized CUDA')
    except BaseException as exc:
        failure={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()};write(output/'failure.json',failure)
    write(output/'receipt.json',{'schema':'gemma-full-technical-independent-review-CPU-verification-v1','passed':failure is None,
      'request':request_pin,'kind':request['kind'],'review':context['full_technical_training_review' if request['kind']=='training' else 'full_technical_O5_review'],
      'wall_seconds_observed':time.monotonic()-started,'CPU_process_seconds':time.process_time()-cpu_started,
      'allocated_GPU_seconds':None,'allocated_CPU_seconds':None,'CUDA_initialized':False,'failure':failure})
    return 0 if failure is None else 2


def accept_technical_review(root,state,gate,kind,review_path):
    config,formal,base,o7,rates,_=gate
    training_key='train:technical_replay:%s:M_E00'%formal.SEEDS[0]
    o5_key='o5:technical_replay:%s:M_E00'%formal.SEEDS[0]
    require(completed(state,training_key) and (kind=='training' or completed(state,o5_key)), 'Technical review cannot precede complete raw collection')
    reference=effective(state,'train:scientific:%s:M_E00'%formal.SEEDS[0])
    context=copy.deepcopy(base);context.update(self_training_admission=reference['worker_admission'],
      scientific_reference=binding(reference),technical_training_reference=binding(effective(state,training_key)))
    key='full_technical_training_review' if kind=='training' else 'full_technical_O5_review'
    context[key]=pin(review_path)
    if kind=='o5':
        context['scientific_O5_reference']=binding(effective(state,'o5:scientific:%s:M_E00'%formal.SEEDS[0]))
        context['technical_O5_reference']=binding(effective(state,o5_key))
    request={'formal_source':next(x for x in config['source_pins'] if Path(x['path']).name=='gemma_formal_worker.py'),
      'context':context,'kind':kind}
    directory=root/'cpu_audits'/('full_technical_'+kind);directory.mkdir()
    path=directory/'request.json';write(path,request);output=directory/'attempt_001'
    env=os.environ.copy();env.update(SINGULARITYENV_CUDA_VISIBLE_DEVICES='',CUDA_VISIBLE_DEVICES='')
    argv=[*bound_container(config['launch']['container_prefix_cpu'],config['host_local_clean_repo'],config['source_checkout']),
      config['launch']['python'],'-B',canonical_source(config,'gemma_formal_controller.py'),'--audit-full-technical',
      '--request',str(path),'--request-sha',sha(path),'--output',str(output)]
    result=subprocess.run(argv,env=env,universal_newlines=True,encoding="utf-8",stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=config['CPU_audit_limit_seconds'])
    (directory/'stdout.log').write_text(result.stdout,encoding="utf-8");(directory/'stderr.log').write_text(result.stderr,encoding="utf-8")
    require(result.returncode==0 and read(output/'receipt.json').get('passed') is True,'Actual full technical CPU evidence verification failed')
    state[key]=pin(review_path);state[key+'_CPU_verification']=pin(output/'receipt.json')


def run(config_pin,root,*,recover=False):
    gate=host_preflight(config_pin,root);config,formal,base,o7,rates,prior=gate
    require(root.is_absolute() and root.is_dir(),'Prepared execution root required')
    with (root/'controller.lock').open('a+',encoding='utf-8') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'controller_state.json').exists():
            require(recover,'Controller state exists: explicit original-state recovery required; never duplicate start')
            state=read(root/'controller_state.json')
            require(state.get('schema')=='gemma-formal-controller-v1' and state.get('admission_sha256')==config_pin['sha256']
                    and state.get('compute_done') is not True, 'Recovery cannot change original admission or rerun a completed controller')
            require(not any(x.get('status') in ('intended','submission_ambiguous') for x in state['intents']),
                    'Ambiguous previous sbatch requires actual queue reconciliation; never resubmit')
            append(root/'controller_recovery_history.jsonl',{'prior_PID':state.get('PID'),'new_PID':os.getpid(),
              'preserved_original_state_sha256':sha(root/'controller_state.json'),'source_sha256':sha(__file__),
              'same_admission_sha256':config_pin['sha256'],'at_unix_time':time.time()})
            state.update(PID=os.getpid(),stage='recovering_original_intents');state.pop('failure',None)
        else:
            require(not recover,'No original controller state exists to recover')
            for name in ('attempts','handshakes','snapshots','jobs','logs','parent_observations','cpu_audits'):(root/name).mkdir(exist_ok=False)
            state={'schema':'gemma-formal-controller-v1','PID':os.getpid(),'poll_seconds':POLL,'stage':'training',
              'admission_sha256':config_pin['sha256'],'prior_parent_job_ids':[x['job_id'] for x in prior],
              'intents':[*prior,*planned_intents(formal)],'compute_done':False,'delivery_done':False}
        write(root/'controller.pid.json',{'PID':os.getpid(),'source_sha256':sha(__file__),'started_unix_time':time.time()})
        write(root/'controller_state.json',state)
        try:
            while True:
                reconcile(root,state,gate)
                if all(completed(state,k) for k in science_keys(formal,'train')) and not state.get('all_nine_training_integrity'):
                    models=[{'seed':s,'arm':a,'binding':binding(effective(state,f'train:scientific:{s}:{a}'))} for s in formal.SEEDS for a in formal.ARMS]
                    reference=effective(state,f'train:scientific:{formal.SEEDS[0]}:M_E00')
                    request={'formal_source':next(x for x in config['source_pins'] if Path(x['path']).name=='gemma_formal_worker.py'),
                      'training_admission':reference['worker_admission'],'models':models}
                    request_path=root/'cpu_audits/request.json';write(request_path,request)
                    output=root/'cpu_audits/attempt_001'
                    env=os.environ.copy();env.update(SINGULARITYENV_CUDA_VISIBLE_DEVICES='',CUDA_VISIBLE_DEVICES='')
                    argv=[*bound_container(config['launch']['container_prefix_cpu'],config['host_local_clean_repo'],config['source_checkout']),config['launch']['python'],'-B',canonical_source(config,'gemma_formal_controller.py'),
                      '--audit-all-nine','--request',str(request_path),'--request-sha',sha(request_path),'--output',str(output)]
                    result=subprocess.run(argv,env=env,universal_newlines=True,encoding="utf-8",stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=config['CPU_audit_limit_seconds'])
                    (root/'cpu_audits/stdout.log').write_text(result.stdout,encoding="utf-8");(root/'cpu_audits/stderr.log').write_text(result.stderr,encoding="utf-8")
                    require(result.returncode==0 and read(output/'receipt.json').get('passed') is True,'Independent CPU all-nine raw/tensor audit failed')
                    state['all_nine_training_integrity']=pin(output/'all_nine_training_integrity.json');state['stage']='O5_and_full_technical_replay'
                for kind,field in (('training','full_technical_training_review'),('o5','full_technical_O5_review')):
                    path=Path(config[field+'_path'])
                    if path.is_file() and not state.get(field):accept_technical_review(root,state,gate,kind,path)
                review_path=Path(config['o7_inference_review_path'])
                if review_path.is_file():
                    probe=effective(state,f'o7_probe:engineering_probe:{formal.SEEDS[0]}:MIXED_O7')
                    require(probe['status']=='complete','Inference review cannot precede actual dedicated probe')
                    review=read(review_path);o7_source=next(x for x in config['source_pins'] if Path(x['path']).name=='gemma_o7_worker.py')
                    require(review.get('schema')=='gemma-o7-inference-parity-review-v1' and review.get('reviewed') is True
                      and review.get('category_agreement')=='exact' and review.get('core_sha256')==formal.CORE_SHA
                      and review.get('worker_sha256')==o7_source['sha256']
                      and review.get('probe_receipt_sha256')==probe['worker_receipt']['sha256'], 'O7 inference review source/actual-probe binding missing')
                    parity=read(Path(probe['output'])/'native_parity_probe.json')
                    require(parity.get('passed') is True,'Actual dedicated inference parity failed')
                    for field in ('max_logits_absolute_drift','max_logits_relative_drift'):
                        bound=review.get(field)
                        require(type(bound) in (int,float) and math.isfinite(bound) and bound>=0
                          and all(x[field]<=bound for x in parity['head']), 'Actual O7 inference parity exceeds reviewed bound')
                    state['o7_inference_numerical_review']=pin(review_path)
                choices=eligible(state,formal)
                for item in choices:
                    if sum(1 for x in state['intents'] if x.get('job_id') and not x['observation']['terminal'])>=4:break
                    submit(root,state,item,gate)
                work=[x for x in state['intents'] if x.get('work_units') and x['phase']!='resume-reserve' and not x.get('replacement_intent_id')]
                if all(x['status']=='complete' for x in work):
                    state.update(stage='compute_done',compute_done=True,delivery_done=False);write(root/'controller_state.json',state)
                    write(root/'controller_terminal_receipt.json',{'passed':True,'compute_done':True,'delivery_done':False,
                      'actual_physical_parent_GPU_seconds':state['budget']['settled_GPU_seconds'],'source_sha256':sha(__file__)})
                    return 0
                write(root/'controller_state.json',state)
                time.sleep(POLL)
        except BaseException as exc:
            state.update(stage='stopped_preserving_all_evidence',failure={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
            write(root/'controller_state.json',state);raise


def contract():return {'status':'source_only_not_dispatchable_until_actual_reviewed_gates','schema':'gemma-formal-controller-admission-v1',
  'required_fields':['runtime_ready','dispatch_enabled','scope','source_pins','source_checkout','source_release','code_commit','formal_template',
    'o7_template','measured_full_projection','final_projection_review','prior_parents','launch','seeds','o7_inference_review_path','full_technical_training_review_path','full_technical_O5_review_path','CPU_audit_limit_seconds','CPU_static_limit_seconds','host_python','source_repo_archive'],
  'stable_poll_seconds':POLL,'ready_deadline_seconds':READY,'parent_overheads':'Must equal formal.expected_deterministic_parent_overheads; not measured throughput',
  'CPU_audit':'Internal --audit-all-nine request pin; same container without --nv, empty CUDA_VISIBLE_DEVICES; actual raw1024 and448tensor checks',
  'resume':'Only train PREEMPTED/TIMEOUT/NODE_FAIL with full verified positive-update checkpoint and source/raw/identity pins, at most once; failed allocation preserved and counted; all other failures stop',
  'source_checkout':'HostPython3.6 never imports modern formal; actual static gate exports use identical CPU container. Complete pinned archive with .git safely materialized node/tmp, git HEAD/status/source SHA then RO canonical bind, GIT_OPTIONAL_LOCKS=0',
  'CLI':'--admission ABS --admission-sha SHA --runtime-root ABS [--recover] | --launch-worker --handshake-dir ABS --ready-deadline 1200 | --audit-all-nine --request ABS --request-sha SHA --output NEW_ABS',
  'actual_submission_or_GPU_done_by_source_presence':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--print-contract',action='store_true')
    parser.add_argument('--admission',type=Path);parser.add_argument('--admission-sha');parser.add_argument('--runtime-root',type=Path);parser.add_argument('--recover',action='store_true')
    parser.add_argument('--launch-worker',action='store_true');parser.add_argument('--handshake-dir',type=Path);parser.add_argument('--ready-deadline',type=int)
    parser.add_argument('--prepare-static',action='store_true');parser.add_argument('--bootstrap-batch',action='store_true');parser.add_argument('--controller-admission',type=Path);parser.add_argument('--controller-admission-sha');parser.add_argument('--audit-all-nine',action='store_true');parser.add_argument('--audit-full-technical',action='store_true');parser.add_argument('--request',type=Path);parser.add_argument('--request-sha');parser.add_argument('--output',type=Path)
    args=parser.parse_args();require(__debug__,'Optimized Python mode prohibited')
    if args.print_contract:print(json.dumps(contract(),indent=2));return 0
    if args.bootstrap_batch:return bootstrap_batch({'path':str(args.controller_admission),'sha256':args.controller_admission_sha},args.handshake_dir)
    if args.prepare_static:return prepare_static({'path':str(args.admission),'sha256':args.admission_sha},args.output)
    if args.launch_worker:return launch_worker(args.handshake_dir,args.ready_deadline)
    if args.audit_full_technical:return audit_full_technical({'path':str(args.request),'sha256':args.request_sha},args.output)
    if args.audit_all_nine:return audit_all_nine({'path':str(args.request),'sha256':args.request_sha},args.output)
    require(args.admission and args.admission_sha and args.runtime_root,'Complete pinned controller invocation required')
    return run({'path':str(args.admission),'sha256':args.admission_sha},args.runtime_root,recover=args.recover)


if __name__=='__main__':raise SystemExit(main())
