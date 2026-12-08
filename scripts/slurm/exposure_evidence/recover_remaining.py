"""One allowed retry per interrupted cell; immutable original tickets retained."""
import fcntl
import hashlib
import json
import subprocess
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path('/path/to/project')
OUT=ROOT/'artifacts/exposure_evidence_20261004'
REPO=ROOT/'exposure-repo-897b6d3'
CODE='897b6d3be8abcf37d01a6ce01a342c774fc909d4'

def read(p): return json.loads(p.read_text())
def write(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def command(a,cwd=None): return subprocess.check_output(a,cwd=cwd,universal_newlines=True).strip()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    snapshot=read(ROOT/'staging/exposure_p3_interruption_audit.json')
    original=read(OUT/'scheduler/p3_jobs.json')
    accounting={}
    for line in snapshot['sacct'].splitlines():
        job,state,seconds,exitcode,tres=line.split('|')[:5]
        accounting[job]={'state':state,'seconds':int(seconds),'exitcode':exitcode,'tres':tres}
    assert all(a['integrity_passed'] for a in snapshot['attempts'])
    assert command(['git','rev-parse','HEAD'],REPO)==CODE and not command(['git','status','--porcelain'],REPO)
    release=read(OUT/'audits/p3_release.json')
    assert release['user_confirmed'] and release['repro_passed'] and release['cloud_readback_passed']
    assert not any(name.startswith(('exposure-main-','exposure-recovery-')) for name in
        command(['squeue','-u','user','-h','-t','RUNNING,COMPLETING','-o','%j']).splitlines())
    receipt=OUT/'scheduler/p3_recovery_jobs.json'
    with (OUT/'scheduler/p3_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert not receipt.exists(),'Recovery receipt exists; do not repeat submission'
        # Cancel only unstarted jobs whose failed dependencies can never be satisfied.
        for job in ('40793235','40793238'):
            state=command(['squeue','-h','-j',job,'-o','%T|%r'])
            assert state=='PENDING|DependencyNeverSatisfied',state
            command(['scancel',job])
        now=datetime.now(timezone.utc).isoformat()
        old=read(OUT/'scheduler/formal_budget.json')
        write(OUT/'scheduler/p3_budget_before_recovery.json',old)
        # Actual charges replace elapsed reservations ONLY after terminal confirmation.
        # Original entries, ceilings, job IDs and failures remain in immutable history.
        alljobs=[r['job_id'] for r in old['reservations'] if r.get('job_id')]
        actual=command(['sacct','-j',','.join(alljobs),'-X','-n','-P',
            '--format=JobID,State,ElapsedRaw,ExitCode,AllocTRES'])
        charges=[]
        for line in actual.splitlines():
            job,state,seconds,exitcode,tres=line.split('|')[:5]
            assert state in ('COMPLETED','FAILED') and 'gres/gpu=1' in tres,(job,state,tres)
            if job in accounting:assert int(seconds)==accounting[job]['seconds']
            charges.append({'job_id':job,'state':state,'seconds':int(seconds),'exit_code':exitcode,
                            'alloc_tres':tres,'accelerator_hours':int(seconds)/3600})
        assert len(charges)==8 and len(set(c['job_id'] for c in charges))==8
        spent=old['spent_before_formal_gpu_hours']+sum(c['accelerator_hours'] for c in charges)
        reservations=[]; cells=[]
        for replicate in (2,3):
            for arm in ('M_E10','M_E01'):
                prior=next(c for c in original['jobs'] if c['ticket']=='r%02d-%s-scientific'%(replicate,arm))
                cell=dict(prior);cell.update(ticket=prior['ticket']+('-retry1' if replicate==2 else '-replacement'),
                    ceiling_seconds=3600 if replicate==2 else 16200,slurm_time='01:00:00' if replicate==2 else '04:30:00',
                    job_id=None,dependency_job_id=None,afterok_ticket=None,replaces_job_id=prior['job_id'])
                if replicate==2:
                    audit=next(a for a in snapshot['attempts'] if a['completion']['identity']['slurm_job_id']==prior['job_id'])
                    assert audit['completion']['run_status']=='preempted'
                    checkpoint='final' if arm=='M_E10' else '977'
                    folder=Path(audit['artifact_root'])
                    assert sha(folder/'failure.json')==audit['terminal_sha256']
                    cp=folder/'checkpoints'/checkpoint
                    for item in read(cp/'manifest.json')['files']:
                        assert sha(cp/item['path'])==item['sha256']
                    cell['resume_from']=str(cp)
                    cell['expected_remaining_updates']=0 if arm=='M_E10' else 47
                    # Fixed scorer re-evaluates all768 queries in the new attempt;
                    # partial prior scores are retained, never merged or counted twice.
                    cell['expected_queries']=768
                else:
                    folder=OUT/'formal/r03'/arm/'scientific'
                    assert not folder.exists() or not list(folder.iterdir())
                    cell['expected_remaining_updates']=1024;cell['expected_queries']=768
                cells.append(cell)
                reservations.append({k:cell[k] for k in ('ticket','seed','arm','role','config_hash','ceiling_seconds')})
                reservations[-1].update(code_commit=CODE,enabled=True,job_id=None,
                    predecessor_ticket=prior['ticket'],original_ceiling_seconds=prior['ceiling_seconds'])
        assert spent+sum(c['ceiling_seconds']/3600 for c in cells)<=60
        budget={'approved_total_gpu_hours':60,'max_concurrent':4,
            'spent_before_formal_gpu_hours':spent,'reservations':reservations,
            'original_reservations':old['reservations'],'terminal_charges':charges,
            'reconciliation_at':now,'original_budget_snapshot':'p3_budget_before_recovery.json',
            'basis':'Terminal actual allocation charges + new unconsumed ceilings; original tickets unchanged in history',
            'original_pre_formal_gpu_hours':old['spent_before_formal_gpu_hours']}
        path=OUT/'scheduler/formal_budget.json'
        with path.with_suffix('.lock').open('a') as budget_lock:
            fcntl.flock(budget_lock,fcntl.LOCK_EX);write(path,budget)
        result={'status':'submitting','code_commit':CODE,'submitted_at':now,
            'actual_spent_gpu_hours':spent,'remaining_reserved_gpu_hours':11,
            'worst_case_total_gpu_hours':spent+11,'budget_gpu_hours':60,
            'cancelled_unstarted_jobs':['40793235','40793238'],'jobs':[],
            'prediction':'Same scientific pins, exact checkpoint/RNG/cursor restored; finish remaining updates and frozen768-query scoring.',
            'falsification':'Any checkpoint/input/environment drift, second interruption, OOM or nonfinite scores stops automatic retry.'}
        write(receipt,result)
        for cell in cells:
            exports=['ALL','EXPOSURE_REPO='+str(REPO),'EXPOSURE_SEED='+str(cell['seed']),
                'EXPOSURE_ARM='+cell['arm'],'EXPOSURE_ROLE=scientific','EXPOSURE_TICKET='+cell['ticket'],
                'PRIVACY_PYTHON_HASH_SEED='+str(cell['python_hash_seed'])]
            script=REPO/'scripts/slurm/exposure_evidence/formal.sbatch'
            if cell.get('resume_from'):
                exports.append('EXPOSURE_RESUME_FROM='+cell['resume_from'])
                script=ROOT/'staging/exposure_resume.sbatch'
            args=['sbatch','--parsable','--job-name=exposure-recovery-r%02d-%s'%(2 if cell.get('resume_from') else 3,cell['arm']),
                '--time='+cell['slurm_time'],'--export='+','.join(exports),str(script)]
            job=command(args).split(';')[0];assert job.isdigit()
            result['jobs'].append(dict(cell,job_id=job));write(receipt,result)
            print(json.dumps(result['jobs'][-1]),flush=True)
        result['status']='submitted';write(receipt,result)

if __name__=='__main__':main()
