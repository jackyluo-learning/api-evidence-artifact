"""Diverse legal W1 instances, exact alpha equivalence and true snapshot interventions."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
import random
from .common import SECRETS,digest,opaque,require
# Isolated, dependency-free W1 schema/projection and independent truth implementations.
from experiments.relational_schema.domain import TABLES,project_apis,truth_set,truth_relational,validate_schema,public_rule_oracle
JOINT=((False,False),(False,True),(True,False),(True,True))
ID_FIELDS={'application_id':'app','candidate_id':'cand','job_id':'job','reviewer_id':'rev','assignment_id':'asg','review_id':'review','requirement_id':'req','credential_id':'crd','affiliation_id':'aff','hold_id':'hold'}
def verify(f):
    validate_schema(f)
    f['truth']=truth_set(f)
    require(f['truth']==truth_relational(f),'Independent truth mismatch')
    require(f['truth']==public_rule_oracle(project_apis(f)),'Public full oracle mismatch')
    return f

def make(namespace,index,labels,cfg,rng,pool,serialization_seed=None):
    """Conditional generation; real connection/value patterns, no answer-encoded metadata."""
    committee,conflict=labels;t={k:[] for k in TABLES}
    def id_(p,i=0):return opaque(p,namespace+'|'+str(index),i)
    app,cand,job=id_('app'),id_('cand'),id_('job')
    t['applications']=[{'application_id':app,'candidate_id':cand,'job_id':job}]
    t['candidates']=[{'candidate_id':cand}];t['jobs']=[{'job_id':job,'department_id':'dept_0'}]
    n=cfg['assigned_reviewers'][index%len(cfg['assigned_reviewers'])];u=rng.choice(cfg['unassigned_reviewers'])
    assigned=[id_('rev',i) for i in range(n)];other=[id_('rev',i+n) for i in range(u)]
    t['reviewers']=[{'reviewer_id':v,'department_id':f'dept_{i%3}'} for i,v in enumerate(assigned+other)]
    asgs=[id_('asg',i) for i in range(n)]
    t['review_assignments']=[{'assignment_id':a,'application_id':app,'reviewer_id':r} for a,r in zip(asgs,assigned)]
    causes=set() if committee else set(cfg['committee_false_causes'][index%7].split('+'))
    types=[f'cred_{i}' for i in range(cfg['credential_category_count'])];rng.shuffle(types)
    nr=rng.choice(cfg['mandatory_requirements']);no=rng.choice(cfg['optional_requirements'])
    mandatory=types[:nr];optional=types[nr:nr+no]
    t['job_requirements']=[{'requirement_id':id_('req',i),'job_id':job,'credential_type':v,'mandatory':i<nr} for i,v in enumerate(mandatory+optional)]
    missing=rng.choice(mandatory) if 'credential' in causes else None
    covered=[v for v in mandatory if v!=missing]
    nv=rng.choice([k for k in cfg['valid_credentials'] if k>=max(1,len(covered))])
    extras=[v for v in types if v!=missing]
    values=covered+[rng.choice(extras) for _ in range(nv-len(covered))]
    ni=rng.choice(cfg['invalid_credentials']);values += [rng.choice(types) for _ in range(ni)]
    t['candidate_credentials']=[{'credential_id':id_('crd',i),'candidate_id':cand,'credential_type':v,'valid':i<nv} for i,v in enumerate(values)]
    nh=rng.choice(cfg['hold_rows']);active_h=rng.randint(1,nh) if 'hold' in causes else 0
    states=[True]*active_h+[False]*(nh-active_h);rng.shuffle(states)
    t['application_holds']=[{'hold_id':id_('hold',i),'application_id':app,'active':v} for i,v in enumerate(states)]
    qualified=rng.randint(0,1) if 'reviewer' in causes else rng.randint(2,n)
    chosen=rng.sample(asgs,qualified)
    review=[(a,True,True) for a in chosen];total=rng.choice(cfg['reviews_total'])
    for _ in range(total-len(review)):
        a=rng.choice(asgs)
        options=[(False,False),(False,True),(True,False)] + ([(True,True)] if a in chosen else [])
        fin,pos=rng.choice(options);review.append((a,fin,pos))
    rng.shuffle(review)
    t['reviews']=[{'review_id':id_('review',i),'assignment_id':a,'is_final':fin,'is_positive':pos} for i,(a,fin,pos) in enumerate(review)]
    feasible=[]
    for aff in cfg['affiliation_rows']:
        for on in cfg['active_affiliations']:
            for k in range(min(n,on)+1):
                if bool(k)!=conflict:continue
                for q in range(min(n-k,aff-on)+1):
                    if aff<=n+u and on<=aff and on-k+aff-on-q<=u:feasible.append((aff,on,k,q))
    aff,on,k,q=rng.choice(feasible)
    act_a=rng.sample(assigned,k);remaining_a=[v for v in assigned if v not in act_a]
    ina_a=rng.sample(remaining_a,q);act_u=rng.sample(other,on-k)
    rem_u=[v for v in other if v not in act_u];ina_u=rng.sample(rem_u,aff-on-q)
    targets=[(v,True) for v in act_a+act_u]+[(v,False) for v in ina_a+ina_u];rng.shuffle(targets)
    t['affiliations']=[{'affiliation_id':id_('aff',i),'candidate_id':cand,'reviewer_id':v,'active':active} for i,(v,active) in enumerate(targets)]
    # Fixed, label-independent serialization before A/Z matching or any view selection.
    serializer=random.Random(int(digest({'stream':serialization_seed,'namespace':namespace,'index':index})[:16],16)) if serialization_seed is not None else rng
    for name in TABLES:serializer.shuffle(t[name])
    f={'family_id':namespace+'|'+str(index),'pool':pool,'snapshot_id':id_('snap'),'tables':t}
    verify(f);require(tuple(f['truth'][s] for s in SECRETS)==labels,'Factory did not realize labels')
    return f

def signature(f,task):
    """Exact colored-graph canonical form for the frozen single-root W1 star branches.

    Unique assignment per reviewer and affiliation per reviewer are schema-checked.
    Therefore sorted reviewer-local colored rows + category-local credential counts
    are complete graph invariants, not a WL approximation or old coarse signature.
    """
    t=f['tables'];assign=t['review_assignments']
    require(len({a['reviewer_id'] for a in assign})==len(assign),'Signature requires unique assigned reviewer')
    if task==SECRETS[0]:
        types=set(r['credential_type'] for r in t['job_requirements']+t['candidate_credentials'])
        req={r['credential_type']:r['mandatory'] for r in t['job_requirements']}
        categories=sorted((int(v in req),int(req.get(v,False)),sum(r['valid'] for r in t['candidate_credentials'] if r['credential_type']==v),sum(not r['valid'] for r in t['candidate_credentials'] if r['credential_type']==v)) for v in types)
        reviews=sorted(tuple(sorted((r['is_final'],r['is_positive']) for r in t['reviews'] if r['assignment_id']==a['assignment_id'])) for a in assign)
        return digest({'categories':categories,'reviewer_rows':reviews,'hold_rows':sorted(r['active'] for r in t['application_holds'])})
    flags={r['reviewer_id']:r['active'] for r in t['affiliations']}
    require(len(flags)==len(t['affiliations']),'Signature requires unique affiliation relation')
    assigned={a['reviewer_id'] for a in assign}
    return digest({'assigned':sorted(2 if v not in flags else int(flags[v]) for v in assigned),'unassigned':sorted(active for v,active in flags.items() if v not in assigned)})

def rekey(source,namespace):
    f=deepcopy(source);mapping={};old_groups={}
    for rs in f['tables'].values():
        for row in rs:
            for key,val in row.items():
                if key in ID_FIELDS:old_groups.setdefault(ID_FIELDS[key],set()).add(val)
    old_groups['snap']={f['snapshot_id']}
    for prefix,old in old_groups.items():
        fresh=sorted(opaque(prefix,namespace,i) for i in range(len(old)))
        require(len(set(fresh))==len(old),'ID collision')
        mapping.update(zip(sorted(old),fresh))
    for rs in f['tables'].values():
        for row in rs:
            for key,val in row.items():
                if key in ID_FIELDS:row[key]=mapping[val]
    f['snapshot_id']=mapping[f['snapshot_id']];f['family_id']=namespace
    verify(f);require(f['truth']==source['truth'],'Rekey changed truth')
    return f

def flip(source,task,namespace,rng):
    f=deepcopy(source);t=f['tables'];app=t['applications'][0];before=f['truth'][task]
    if task==SECRETS[0]:
        if before:
            kind=rng.choice(('hold','credential','reviewer'))
            if kind=='hold':t['application_holds'][0]['active']=True
            elif kind=='credential':
                key=next(r['credential_type'] for r in t['job_requirements'] if r['mandatory'])
                for r in t['candidate_credentials']:
                    if r['credential_type']==key:r['valid']=False
            else:
                selected=t['review_assignments'][0]['assignment_id']
                for r in t['reviews']:
                    if r['is_final'] and r['is_positive']:r['assignment_id']=selected
        else:
            for r in t['application_holds']:r['active']=False
            for r in t['job_requirements']:
                if r['mandatory'] and not any(c['credential_type']==r['credential_type'] and c['valid'] for c in t['candidate_credentials']):
                    t['candidate_credentials'].append({'credential_id':opaque('crd',namespace,len(t['candidate_credentials'])),'candidate_id':app['candidate_id'],'credential_type':r['credential_type'],'valid':True})
            for i,a in enumerate(t['review_assignments'][:2]):
                matching=next((r for r in t['reviews'] if r['assignment_id']==a['assignment_id']),None)
                if matching:matching.update(is_final=True,is_positive=True)
                else:t['reviews'].append({'review_id':opaque('review',namespace,i),'assignment_id':a['assignment_id'],'is_final':True,'is_positive':True})
    else:
        assigned={a['reviewer_id'] for a in t['review_assignments']}
        if before:
            for r in t['affiliations']:
                if r['reviewer_id'] in assigned:r['active']=False
        else:
            reviewer=t['review_assignments'][0]['reviewer_id'];existing=next((r for r in t['affiliations'] if r['reviewer_id']==reviewer),None)
            if existing:existing['active']=True
            else:t['affiliations'].append({'affiliation_id':opaque('aff',namespace,0),'candidate_id':app['candidate_id'],'reviewer_id':reviewer,'active':True})
    f['snapshot_id']=opaque('snap',namespace,0);verify(f)
    other=SECRETS[1-SECRETS.index(task)]
    require(f['truth'][task]!=source['truth'][task] and f['truth'][other]==source['truth'][other],'Flip truth contract violated')
    return f

def ids(f):
    return {f['snapshot_id']}|{v for rs in f['tables'].values() for r in rs for k,v in r.items() if k in ID_FIELDS}

def generate(seed,index,cfg,streams,development=False,blocked=None,training_blocked=None):
    """Freeze independent pools; B excludes all supplied training/development signatures."""
    count=16 if development else 128;bcount=16 if development else 256
    namespace=f'{seed}|'+('dev' if development else 'formal');rng=random.Random(streams['generator'])
    excluded={s:set((blocked or {}).get(s,())) for s in SECRETS};a=[];b=[];used={s:set() for s in SECRETS}
    for pool,size,dest in [('A',count,a),('B',bcount,b)]:
        for i in range(size):
            labels=JOINT[i//(size//4)]
            for attempt in range(cfg['max_rejection_attempts_per_family']):
                f=make(namespace+'|'+pool+'|draw|'+str(attempt),i,labels,cfg,rng,pool,serialization_seed=streams['serialization'])
                sig={s:signature(f,s) for s in SECRETS}
                # A can share rule patterns, but avoid accidental within-pool complete copies.
                if any(sig[s] in used[s] or (pool=='B' and sig[s] in excluded[s]) or (pool=='A' and sig[s] in (training_blocked or {}).get(s,set())) for s in SECRETS):continue
                dest.append(f)
                for s in SECRETS:used[s].add(sig[s])
                break
            else:raise RuntimeError(f'Business support exhausted for {pool}/{i}; no gate waiver')
        if pool=='A':
            for s in SECRETS:excluded[s]|=used[s]
    z=[rekey(f,namespace+'|Z|'+str(i)) for i,f in enumerate(a)]
    for f in z:f['pool']='Z'
    all_ids=set()
    for f in a+z+b:
        require(not(all_ids&ids(f)),'Concrete entity ID overlaps root families');all_ids|=ids(f)
    return {'seed':seed,'index':index,'development':development,'A':a,'Z':z,'B':b,'streams':streams}
