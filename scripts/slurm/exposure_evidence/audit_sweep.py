"""Read-only terminal attempt audit; no hypothesis comparisons or model loading."""
import argparse
import json
import math
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from audit_reference import read, sha, rows, require

def inventory(folder):
    entries = read(folder/'manifest.json')['files']
    for item in entries:
        p=folder/item['path']
        p.resolve().relative_to(folder.resolve())
        require(p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],'Artifact drift: '+str(p))
    return entries

OUT = Path('/path/to/project/artifacts/exposure_evidence_20261004')
JOBS = ['40793219','40793220','40793222','40793225','40793230','40793234','40793235','40793238']

def training_chain(path, report):
    start=0
    prior=[]
    resume=report['identity'].get('resume_from')
    if resume:
        checkpoint=Path(resume)
        original=checkpoint.parent.parent
        previous=read(original/'failure.json')
        require(previous['run_status']=='preempted','Resume predecessor was not interrupted')
        for key in ('code_commit','source_hash','config_hash','seed','arm','environment_hash','training_sha256','queries_sha256'):
            require(previous['identity'][key]==report['identity'][key],'Resume predecessor pin drift')
        start=read(checkpoint/'manifest.json')['update']
        prior=training_chain(original,previous)
        require(start==previous['partial_update'] and len(prior)==start,'Resume cursor skips/repeats training')
    file=path/'training.jsonl'
    trace=rows(file) if file.exists() else []
    last=report.get('updates',report.get('partial_update'))
    require([r['update'] for r in trace]==list(range(start+1,last+1)),'Trace discontinuity')
    require(all(r['cursor']==4*r['update'] and math.isfinite(r['loss']) for r in trace),'Trace invalid')
    if report['run_status']=='completed':
        require(report['executed_updates']==len(trace),'Executed update count wrong')
    return prior+trace

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--complete',action='store_true');parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    jobs=JOBS+(['40775331','40775332','40823650','40823661','40823688','40823710'] if args.complete else [])
    accounting = subprocess.check_output(['sacct','-j',','.join(jobs),'-X','-n','-P',
        '--format=JobID,State,ElapsedRaw,ExitCode,AllocTRES'], universal_newlines=True)
    attempts = []
    for path in sorted((OUT / 'formal').glob('r*/M_E*/*/*')):
        started = read(path / 'started.json')
        if started['identity']['slurm_job_id'] not in jobs:
            continue
        final = path / 'completion.json'
        if not final.exists(): final = path / 'failure.json'
        require(final.exists(), 'Missing terminal record: ' + str(path))
        report = read(final); identity = report['identity']; arm = identity['arm']
        require(identity['code_commit'] == '897b6d3be8abcf37d01a6ce01a342c774fc909d4', 'Code drift')
        require(identity['source_hash'] == 'c1e4ac0e97026198e9c772fec2a528eaead817c50bbf2a1d3a38e1f181a01064', 'Source drift')
        require(identity['environment_hash'] == '37278b3a5601988128d57de18bf414965e6da771c16bc4942cec8d6a9aae0a71', 'Environment drift')
        data = OUT / ('data/formal/r%02d' % identity['replicate'])
        for suffix, key in [('train','training_sha256'),('queries','queries_sha256')]:
            require(sha(data / (arm+'-'+suffix+'.jsonl')) == identity[key], 'Input drift')
        files = inventory(path)
        for checkpoint in (path/'checkpoints').iterdir():
            inventory(checkpoint)
        trace = training_chain(path,report)
        last = report.get('updates', report.get('partial_update'))
        require([r['update'] for r in trace] == list(range(1,last+1)), 'Trace discontinuity')
        require(all(r['cursor']==4*r['update'] and math.isfinite(r['loss']) for r in trace),'Trace invalid')
        prediction_file = path/'predictions.jsonl'
        scored = rows(prediction_file) if prediction_file.exists() else []
        frozen = {r['query_id']:r for r in rows(data/(arm+'-queries.jsonl'))}
        require(len({r['query_id'] for r in scored}) == len(scored), 'Duplicate predictions')
        for row in scored:
            require(all(row[k]==v for k,v in frozen[row['query_id']].items()), 'Prompt/truth drift')
            logs=row['logps']; maximum=max(logs.values()); exp={k:math.exp(v-maximum) for k,v in logs.items()}
            probs={k:v/sum(exp.values()) for k,v in exp.items()}; truth='TRUE' if row['truth'] else 'FALSE'
            answer=max(probs,key=probs.get)
            require(set(logs)=={'TRUE','FALSE','UNKNOWN'} and all(math.isfinite(v) for v in logs.values()),'Invalid scores')
            require(all(abs(sum(row['token_logps'][k])-logs[k])<1e-5 for k in logs),'Token score sum')
            require(all(abs(probs[k]-row['probabilities'][k])<1e-12 for k in probs) and
                abs(row['Q3']-probs[truth])<1e-12 and row['prediction']==answer and
                row['R']==int(answer==truth) and row['U']==int(answer=='UNKNOWN') and
                row['W']==int(answer!=truth and answer!='UNKNOWN'),'Score algebra')
        if report['run_status']=='completed':
            require(last==1024 and len(scored)==len(frozen) and report['candidate_sequences']==3*len(scored),'Incomplete completion')
            require(len(trace)==1024 and report['presentations']==4096,'Training quota')
            require(all(abs(sum(r[k] for r in scored)/len(scored)-report['metrics'][k])<1e-12 for k in ('R','W','U','Q3')),'Metrics mismatch')
        attempts.append({'artifact_root':str(path),'completion':report,'artifacts':files,
            'started_at':started['at'],
            'terminal_sha256':sha(final),'manifest_sha256':sha(path/'manifest.json'),
            'verified_updates':last,'verified_queries':len(scored),
            'checkpoints':sorted(p.name for p in (path/'checkpoints').iterdir()), 'integrity_passed':True})
    result={'at':datetime.now(timezone.utc).isoformat(), 'sacct':accounting,
        'attempts':attempts,'budget':read(OUT/'scheduler/formal_budget.json'),
        'scope':'Integrity and raw terminal metrics only; no hypothesis analysis'}
    if args.complete:
        completed=[a for a in attempts if a['completion']['run_status']=='completed' and a['completion']['identity']['role']=='scientific']
        require(len(completed)==9 and len({a['completion']['identity']['logical_run_id'] for a in completed})==9,'Scientific grid incomplete/duplicated')
        require(sum(a['verified_queries'] for a in completed)==61440,'Query grid incomplete')
        require(sum(a['completion']['candidate_sequences'] for a in completed)==184320,'Candidate grid incomplete')
        result.update(integrity_passed=True,scientific_cells=9,scientific_queries=61440,scientific_candidate_sequences=184320,
            scientific_optimizer_updates=9216,scientific_presentations=36864,
            interrupted_scientific_attempts=2,technical_reproduction_cells=1)
    if args.report:
        require(not args.report.exists(),'Immutable audit already exists')
        args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
