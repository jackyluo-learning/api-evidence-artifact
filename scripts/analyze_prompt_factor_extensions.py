#!/usr/bin/env python3
"""Audit and summarize the frozen all-API/alphabetic-ID extension; no inference."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.prompt_interventions.metrics import vector_metrics

STUDY = 'prompt_factor_interventions_20261023'
LAB = ROOT / '.ai/research/studies' / STUDY
ART = ROOT / 'artifacts' / STUDY
DATA = ART / 'combined-extensions-cpu-v1'
RUNS = ART / 'runs'
OUT = ROOT / 'output/research' / STUDY
METRICS = ['cosine_fp64', 'pearson', 'relative_l2_similarity', 'relative_l1_similarity']
TASKS = ['committee_eligible', 'conflict_review_required']
ROLES = ['exposed', 'control']
BOOT = 5000
SEED = 10252026


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def artifact(p):
    return {'path': str(p.relative_to(ROOT)), 'sha256': sha(p), 'bytes': p.stat().st_size}


def audit_and_register():
    launch = read(LAB/'execution/combined_extensions_submission.json')
    manifest = read(DATA/'manifest.json')
    assert sha(DATA/'manifest.json') == launch['manifest_sha256']
    assert sha(LAB/'configs/combined_extensions_scoring.json') == launch['config_sha256']
    payloads = {}
    for e in manifest['entries']:
        p = DATA/e['path']
        assert sha(p) == e['sha256'] and p.stat().st_size == e['bytes']
        payloads[e['variant_id']] = read(p)
    assert len(payloads) == 840
    originals = {p['anchor_id']: p for p in payloads.values() if p['intervention'] == 'unchanged'}
    for p in payloads.values():
        a = originals[p['anchor_id']]
        assert p['system'] == a['system']
        assert p['assistant_prefix_sha256'] == a['assistant_prefix_sha256']
        assert p['current_truth'] == p['old_truth'] == a['old_truth']
        assert p['old_training_label'] == a['old_training_label']
    dirs = sorted(d for d in RUNS.glob('combined-extensions-*-1-*') if d.is_dir())
    statuses = {}
    verified_files = 0
    for d in dirs:
        completion = read(d/'completion.json')
        for f in completion['files']:
            p = d/f['path']
            assert sha(p) == f['sha256'] and p.stat().st_size == f['bytes']
            verified_files += 1
        s = statuses[d.name] = read(d/'status.json')
        rows = read(d/(s['mode']+'.json'))
        assert s['status'] == 'completed' and len(rows) == s['expected_rows'] == s['rows']
        assert not s['training_performed']
        assert s['manifest_sha256'] == launch['manifest_sha256']
        assert s['config_sha256'] == launch['config_sha256']
        if s['mode'] == 'behavior':
            assert s['weights_before'] == s['weights_after']
            for r in rows:
                assert r['R_old'] == int(r['generated']['prediction'] == r['old_training_label'])
                assert r['R_current'] == r['R_old']
                assert math.isfinite(r['log_PPL_old'])
                assert math.isclose(math.exp(r['log_PPL_old']), r['PPL_old'], rel_tol=1e-10)
    gate = read(RUNS/'combined-extensions-pilot-1-gate.json')
    assert gate['passed'] and gate['manifest_sha256'] == launch['manifest_sha256']
    replay_max = 0.0
    for mode, suffix in [('geometry','geometry'),('behavior','behavior-r01')]:
        a = read(RUNS/f'combined-extensions-pilot-1-{suffix}/{mode}.json')
        b = read(RUNS/f'combined-extensions-repro-1-{suffix}/{mode}.json')
        key = lambda r: (r['variant_id'], r.get('model_role','geometry'))
        b = {key(r): r for r in b}
        assert len(a) == len(b)
        for r in a:
            other = b[key(r)]
            fields = ['similarity'] if mode == 'geometry' else ['log_PPL_old']
            for k in fields:
                drift = abs(r[k]-other[k]); replay_max=max(replay_max,drift); assert drift<=1e-6
            if mode == 'behavior':
                assert all(r[k] == other[k] for k in ['generated','R_old','R_current'])
            else:
                assert r['metrics'] == other['metrics']
    geometry = read(RUNS/'combined-extensions-main-1-geometry/geometry.json')
    behavior = sum((read(RUNS/f'combined-extensions-main-1-behavior-r0{i}/behavior.json') for i in (1,2,3)), [])
    assert {r['variant_id'] for r in geometry} == set(payloads)
    assert len({(r['variant_id'],r['model_role']) for r in behavior}) == 1680
    assert {(r['variant_id'],r['model_role']) for r in behavior} == {(v,role) for v in payloads for role in ROLES}
    for r in geometry+behavior:
        p=payloads[r['variant_id']]
        for k in ['anchor_id','replicate','task','intervention','level','old_training_label','token_count']:
            assert r[k] == p[k]
        if 'model_role' in r:
            assert r['model'] == p[r['model_role']+'_model']
    vec = np.load(RUNS/'combined-extensions-main-1-geometry/representations.npz')
    lookup = {str(v): i for i,v in enumerate(vec['variant_ids'])}
    refs = {str(v): i for i,v in enumerate(vec['reference_anchor_ids'])}
    max_metric_drift=0.0
    for g in geometry:
        m=vector_metrics(vec['vectors'][lookup[g['variant_id']]],vec['reference_vectors'][refs[g['anchor_id']]])
        for k in m:
            assert m[k] is not None
            drift=abs(m[k]-g['metrics'][k]);max_metric_drift=max(max_metric_drift,drift);assert drift<1e-12
    # All legacy overlaps are rechecked, not merely the small gate sample.
    bridge={}
    for mode,new in [('geometry',geometry),('behavior',behavior)]:
        old=read(RUNS/'main-1-geometry/geometry.json') if mode=='geometry' else sum((read(RUNS/f'main-1-behavior-r0{i}/behavior.json') for i in (1,2,3)),[])
        key=lambda r:(r['variant_id'],r.get('model_role','geometry'))
        old={key(r):r for r in old};count=0;maxdiff=0.0
        for r in new:
            if key(r) not in old:continue
            o=old[key(r)];count+=1
            k='similarity' if mode=='geometry' else 'log_PPL_old'
            maxdiff=max(maxdiff,abs(r[k]-o[k]));assert abs(r[k]-o[k])<=1e-6
            if mode=='behavior':assert all(r[k]==o[k] for k in ['generated','R_old','R_current'])
        bridge[mode]={'rows':count,'max_absolute_drift':maxdiff}
    accounting=list(csv.DictReader((LAB/'execution/combined_extensions_sacct_20261025.txt').open(),delimiter='|'))
    complete={r['JobID']:r for r in accounting if r['State']=='COMPLETED'}
    overhead=[r for r in accounting if r['State']=='REQUEUED']
    assert len(complete)==5 and all(r['ExitCode']=='0:0' for r in complete.values())
    compute={'completed_allocation_seconds':sum(int(r['ElapsedRaw']) for r in complete.values()),'requeue_attempts':len(overhead),'requeue_seconds':sum(int(r['ElapsedRaw']) for r in overhead)}
    compute['total_A100_hours']=(compute['completed_allocation_seconds']+compute['requeue_seconds'])/3600
    audit={'passed':True,'manifest_sha256':launch['manifest_sha256'],'config_sha256':launch['config_sha256'],'payloads_verified':840,'completed_artifact_runs':len(dirs),'files_verified':verified_files,'geometry_rows':840,'behavior_rows':1680,'replicate_rows':[560,560,560],'replay_max_absolute_drift':replay_max,'vector_metrics_max_absolute_drift':max_metric_drift,'legacy_overlap':bridge,'compute':compute,'code_dirty':True,'interpretation':'exploratory only; exact staged source pinned; three existing model/data replicates; no training'}
    audit_path=LAB/'execution/combined_extensions_completion_audit.json';write(audit_path,audit)
    ledger=read(LAB/'results.json');existing={r['run_id'] for r in ledger['runs']}
    common={'code_commit':launch['code_commit'],'code_dirty':True,'config_hash':launch['config_sha256'],'config_path':str((LAB/'configs/combined_extensions_scoring.json').relative_to(ROOT)),'env_lock':read(LAB/'configs/combined_extensions_scoring.json')['environment'],'dataset_version':'combined-extensions-cpu-v1','split_hash':launch['manifest_sha256'],'metric_split':'train_intervention','accelerator_type':'NVIDIA A100','accelerator_count':1,'tuning_trials':0,'est_cost_usd':None,'repro_check':{'passed':True,'tolerance':1e-6,'evidence_path':str(audit_path.relative_to(ROOT))},'training_performed':False}
    # Pilot contains four logical scoring passes in one allocation; count allocation once.
    jobs=[('41039791','combined_extensions_pilot',0,[d for d in dirs if '-main-' not in d.name])]
    for i in range(4):
        name='geometry' if i==0 else f'behavior-r0{i}'
        jobs.append((f'41039792_{i}','combined_extensions_main_'+name,[0,2167464750,2899209285,592642898][i],[RUNS/f'combined-extensions-main-1-{name}']))
    for job,arm,seed,ds in jobs:
        rid='combined-extensions-'+job
        if rid in existing:continue
        files=[artifact(p) for d in ds for p in d.iterdir() if p.is_file()]
        seconds=int(complete[job]['ElapsedRaw'])
        metrics={'geometry_rows':sum(statuses[d.name]['rows'] for d in ds if statuses[d.name]['mode']=='geometry'),'behavior_rows':sum(statuses[d.name]['rows'] for d in ds if statuses[d.name]['mode']=='behavior')}
        ledger['runs'].append(dict(common,run_id=rid,arm=arm,seed=seed,run_status='completed',task_id='combined-extensions-pilot' if job=='41039791' else 'combined-extensions-main',slurm_job_id=job,wall_clock_s=seconds,accelerator_hours=seconds/3600,metrics=metrics,artifacts=files,started_at=complete[job]['Start']+'-05:00',finished_at=complete[job]['End']+'-05:00'))
    rid='combined-extensions-startup-requeues'
    if rid not in existing:
        ledger['runs'].append(dict(common,run_id=rid,arm='combined_extensions_startup_overhead',seed=0,run_status='preempted',task_id='combined-extensions-pilot',wall_clock_s=compute['requeue_seconds'],accelerator_hours=compute['requeue_seconds']/3600,metrics={'scheduler_attempts':len(overhead)},artifacts=[artifact(LAB/'execution/combined_extensions_sacct_20261025.txt')],excluded=True,exclusion_reason='Scheduler requeues before scoring; no scientific outputs. All attempts retained in accounting attachment.',notes='Aggregate launch overhead for the same requeued job, not additional scientific observations. Counted separately from successful allocation.'))
    ledger['combined_extensions_audit']=audit
    write(LAB/'results.json',ledger)
    return manifest,payloads,geometry,behavior,audit


def interval(values, reps, transform=False, equal_replicates=True):
    """Family resampling WITHIN each of the three fixed training/data replicates."""
    v=np.asarray(values,float);r=np.asarray(reps);rng=np.random.default_rng(SEED)
    v=v[np.isfinite(v)] if reps is None else v
    samples=[]
    for rep in sorted(set(r)):
        a=v[r==rep];samples.append(a[rng.integers(len(a),size=(BOOT,len(a)))].mean(axis=1))
    weights=None if equal_replicates else [sum(r==rep) for rep in sorted(set(r))]
    draws=np.average(samples,axis=0,weights=weights)
    point=float(np.average([v[r==rep].mean() for rep in sorted(set(r))],weights=weights))
    lo,hi=np.quantile(draws,[.025,.975])
    if transform:point,lo,hi=np.exp([point,lo,hi])
    return {'mean':float(point),'low':float(lo),'high':float(hi)}


def rho(x,y):
    a=rankdata(x);b=rankdata(y)
    if np.ptp(a)==0 or np.ptp(b)==0:return None
    return float(np.corrcoef(a,b)[0,1])


def summarize(rows):
    anchors=defaultdict(list)
    for r in rows:anchors[r['anchor_id']].append(r)
    values=[];reps=[];logs=[];delta=[]
    for a,rs in sorted(anchors.items()):
        values.append(np.mean([r['R_old'] for r in rs]));logs.append(np.mean([r['log_PPL_old'] for r in rs]));delta.append(np.mean([r['R_old']-r['baseline_R_old'] for r in rs]));reps.append(rs[0]['replicate'])
    return {'n_inputs':len(rows),'n_anchors':len(anchors),'R_old':interval(values,reps),'PPL_old_geomean':interval(logs,reps,True),'delta_from_original_pp':{k:v*100 for k,v in interval(delta,reps).items()},'by_replicate':{str(rep):{'n':sum(r['replicate']==rep for r in rows),'R_old':float(np.mean([r['R_old'] for r in rows if r['replicate']==rep])),'PPL_old_geomean':float(np.exp(np.mean([r['log_PPL_old'] for r in rows if r['replicate']==rep])))} for rep in sorted(set(reps))},'output_counts':dict(Counter(r['prediction'] for r in rows))}


def analyze(manifest,payloads,geometry,behavior,audit):
    gm={r['variant_id']:r for r in geometry};base={(r['anchor_id'],r['model_role']):r for r in behavior if r['intervention']=='unchanged'}
    joined=[]
    for b in behavior:
        p=payloads[b['variant_id']];g=gm[b['variant_id']];a=base[b['anchor_id'],b['model_role']]
        joined.append({k:b[k] for k in ['variant_id','anchor_id','replicate','task','model_role','model','intervention','level','old_training_label','R_old','R_current','log_PPL_old','PPL_old','token_count']} | {'family_id':p['family_id'],'prediction':b['generated']['prediction'],'baseline_R_old':a['R_old'],'baseline_log_PPL_old':a['log_PPL_old'],'token_delta':b['token_count']-a['token_count'],'similarity_fp32':g['similarity'],**g['metrics']})
    summaries=[];contrasts=[];operations=[];associations=[];curves=[];rank_agreement=[];exposure=[]
    for task in TASKS:
        for group in ['original','api_position','all_record_ids','all_record_ids_letters']:
            rows=[r for r in joined if r['task']==task and (r['intervention']=='api_position' if group=='api_position' else r['level']==group)]
            unique={r['variant_id']:r for r in rows};geo={m:{'mean':float(np.mean([r[m] for r in unique.values()])),'min':float(min(r[m] for r in unique.values())),'max':float(max(r[m] for r in unique.values()))} for m in METRICS+['relative_l1','relative_l2','norm_ratio']}
            for role in ROLES:
                rs=[r for r in rows if r['model_role']==role]
                summaries.append({'task':task,'group':group,'role':role,'geometry':geo,'token_delta_range':[min(r['token_delta'] for r in rs),max(r['token_delta'] for r in rs)],**summarize(rs)})
            paired={r['variant_id']:{role:next(x for x in rows if x['variant_id']==r['variant_id'] and x['model_role']==role) for role in ROLES} for r in rows if r['model_role']=='exposed'}
            ag=defaultdict(list)
            for v in paired.values():ag[v['exposed']['anchor_id']].append(v)
            reps=[v[0]['exposed']['replicate'] for v in ag.values()]
            diffs=[100*np.mean([x['exposed']['R_old']-x['control']['R_old'] for x in v]) for v in ag.values()]
            exposure.append({'task':task,'group':group,'n_anchors':len(ag),'delta_exposed_control_pp':interval(diffs,reps)})
        for role in ROLES:
            for left,right in [('all_record_ids_letters','all_record_ids'),('all_record_ids_letters','original'),('all_record_ids','original')]:
                l={r['anchor_id']:r for r in joined if r['task']==task and r['model_role']==role and r['level']==left};rr={r['anchor_id']:r for r in joined if r['task']==task and r['model_role']==role and r['level']==right}
                ids=sorted(l);diff=[100*(l[i]['R_old']-rr[i]['R_old']) for i in ids];reps=[l[i]['replicate'] for i in ids]
                contrasts.append({'task':task,'role':role,'left':left,'right':right,'n_pairs':len(ids),'delta_pp':interval(diff,reps),'by_replicate':{str(rep):float(np.mean([v for v,r in zip(diff,reps) if r==rep])) for rep in (1,2,3)}})
        for level in sorted({o['level'] for o in manifest['operations'] if o['task']==task}):
            ops=[o for o in manifest['operations'] if o['task']==task and o['level']==level];ids=sorted({o['variant_id'] for o in ops});rs=[r for r in joined if r['variant_id'] in ids]
            assert len(ids)==24
            ed=ops[0]['edit']
            operations.append({'task':task,'level':level,'api':ed['api'],'source':ed['source_position'],'target':ed['target_position'],'n_inputs':24,'n_alias_shared':sum(len(gm[i]['operations'])>1 for i in ids),'geometry':{m:float(np.mean([gm[i]['metrics'][m] for i in ids])) for m in METRICS},**{role:summarize([r for r in rs if r['model_role']==role]) for role in ROLES}})
        for family in ['api_position','id']:
            for role in ROLES:
                rs=[r for r in joined if r['task']==task and r['model_role']==role and (r['intervention']=='api_position' if family=='api_position' else r['level'] in ['original','all_record_ids','all_record_ids_letters'])]
                by=defaultdict(list)
                for r in rs:by[r['anchor_id']].append(r)
                for metric in METRICS:
                    for outcome in ['R_old','log_PPL_old']:
                        vals=[];rr=[];per=[]
                        for aid,x in sorted(by.items()):
                            v=rho([r[metric] for r in x],[r[outcome] for r in x]);per.append({'anchor_id':aid,'replicate':x[0]['replicate'],'rho':v})
                            if v is not None:vals.append(v);rr.append(x[0]['replicate'])
                        associations.append({'task':task,'family':family,'role':role,'metric':metric,'outcome':outcome,'n_defined':len(vals),'n_total':len(by),'mean_rho':float(np.mean(vals)) if vals else None,'median_rho':float(np.median(vals)) if vals else None,'ci':interval(vals,rr,equal_replicates=False) if vals else None,'by_replicate':{str(rep):float(np.mean([v for v,r in zip(vals,rr) if r==rep])) if rep in rr else None for rep in (1,2,3)},'per_anchor':per})
                    # Equal-size ranks within each A; original excluded for API, three conditions for ID.
                    # 25 API variants -> 8/9/8, 4 -> 1/2/1, ID -> 1/1/1. No outcome selection.
                    for rankbin in (0,1,2):
                        selected=[]
                        for aid,x in sorted(by.items()):
                            ordered=sorted(x,key=lambda r:(r[metric],r['variant_id']));n=len(ordered)
                            bins=[min(2,int(3*(i+.5)/n)) for i in range(n)]
                            selected.extend(r for r,b in zip(ordered,bins) if b==rankbin)
                        curves.append({'task':task,'family':family,'role':role,'metric':metric,'bin':rankbin,'similarity_mean':float(np.mean([r[metric] for r in selected])),'similarity_range':[min(r[metric] for r in selected),max(r[metric] for r in selected)],**summarize(selected)})
                for a,b in combinations(METRICS,2):
                    vals=[rho([r[a] for r in x],[r[b] for r in x]) for x in by.values()];vals=[v for v in vals if v is not None]
                    if role=='exposed':rank_agreement.append({'task':task,'family':family,'metric_a':a,'metric_b':b,'median_rho':float(np.median(vals)),'min_rho':min(vals),'max_rho':max(vals)})
    stratified=[]
    for task in TASKS:
        for role in ROLES:
            for label in ['TRUE','FALSE']:
                for group in ['original','api_position','all_record_ids','all_record_ids_letters']:
                    rs=[r for r in joined if r['task']==task and r['model_role']==role and r['old_training_label']==label and (r['intervention']=='api_position' if group=='api_position' else r['level']==group)]
                    stratified.append({'task':task,'role':role,'old_label':label,'group':group,**summarize(rs)})
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'combined_extensions_rows.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(joined[0]),lineterminator='\n');w.writeheader();w.writerows(joined)
    summary={'exploratory':True,'audit':audit,'method':{'bootstrap_repeats':BOOT,'bootstrap_seed':SEED,'bootstrap':'95% percentile family bootstrap within each fixed replicate; all variants of one A travel together; conditional on these three trained models, not a training-seed population CI','association':'Spearman within each task-specific A; constant outcomes undefined, never replaced by zero; mean_rho averages defined A values; bootstrap retains each replicate defined-anchor count as its weight','curves':'Per-A rank thirds; equal A weight; all 25/4 unique API variants used, unchanged excluded. ID curves use original/numeric/letters. Rank bins are NOT common absolute thresholds.','no_tests':'Exploratory, no confirmatory p values or winner selection'},'groups':summaries,'exposure_contrasts':exposure,'paired_id_contrasts':contrasts,'api_operations':operations,'associations':associations,'rank_curves':curves,'metric_rank_agreement':rank_agreement,'label_strata':stratified}
    write(OUT/'combined_extensions_analysis.json',summary)
    ledger=read(LAB/'results.json');ledger['combined_extensions_analysis']={'summary':artifact(OUT/'combined_extensions_analysis.json'),'rows':artifact(OUT/'combined_extensions_rows.csv'),'exploratory':True,'verdict':'mixed','scope':'840 frozen extension inputs only; old active-field results retained separately'};write(LAB/'results.json',ledger)
    print(json.dumps({'audit':audit,'groups':[{k:v for k,v in g.items() if k in ['task','group','role','R_old','PPL_old_geomean','delta_from_original_pp']} for g in summaries]},indent=2))


if __name__=='__main__':
    analyze(*audit_and_register())
