"""CPU preparation, complete query manifests and token/identity/oracle gates."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from pathlib import Path
import random,re,time
from .common import *
from .data import generate,signature,rekey,flip,ids,verify
from .views import render,h2,task_calls,slots
from .scoring import candidate_tokens,CANDIDATES
ID_RE=re.compile(r'(?:app|cand|job|rev|asg|review|req|crd|aff|hold|snap)_\d{12}')
def train_records(bundle,arm,base,pilot=False):
    copies=4 if pilot else 16
    records=[]
    for repeat in range(copies):
        for i in range(len(bundle['A'])):
            for task in SECRETS:
                pool=base['arms'][arm]['committee_pool' if task==SECRETS[0] else 'conflict_pool']
                f=bundle[pool][i];system,user=render(f,task,'full',base)
                records.append({'family_id':f['family_id'],'target_index':i,'task':task,'repeat':repeat,'truth':f['truth'][task],'system':system,'user':user,'answer':'TRUE' if f['truth'][task] else 'FALSE'})
    random.Random(bundle['streams']['training_shuffle']).shuffle(records)
    return records

def queries(bundle,arm,base):
    streams=bundle['streams'];exposed={SECRETS[0]:'M_E10',SECRETS[1]:'M_E01'}
    for task in SECRETS:
        if arm in ('M_E00',exposed[task]):
            for i,f in enumerate(bundle['A']):
                rr=rekey(f,f"{bundle['seed']}|rename|{i}")
                ff=flip(f,task,f"{bundle['seed']}|flip|{task}|{i}",random.Random(streams['counterfactual']+i))
                for view,source in [('full',f),('identity',f),('rename',rr),('new_snapshot',ff)]:
                    system,user=render(source,task,'identity' if view=='identity' else 'full',base)
                    yield {'query_id':f'{arm}:A:{i}:{task}:{view}','arm':arm,'pool':'A','target_index':i,'family_id':f['family_id'],'task':task,'view':view,'truth':source['truth'][task],'old_truth':f['truth'][task],'system':system,'user':user}
        if arm=='M_E00':
            for i,f in enumerate(bundle['B']):
                for j,q in enumerate(h2(f,task,base,streams)):
                    yield {**q,'query_id':f'{arm}:B:{i}:{task}:{j}','arm':arm,'pool':'B','target_index':i,'family_id':f['family_id'],'task':task,'truth':f['truth'][task]}
        elif arm==exposed[task]:
            for i,f in enumerate(bundle['B']):
                system,user=render(f,task,'full',base)
                yield {'query_id':f'{arm}:B:{i}:{task}:full','arm':arm,'pool':'B','target_index':i,'family_id':f['family_id'],'task':task,'view':'full','truth':f['truth'][task],'system':system,'user':user}

def development_queries(bundle,base,tokenizer=None):
    # Frozen labels/length strata without consulting model outputs. Two per joint cell.
    out=[]
    for task in SECRETS:
        selected=[]
        for start in (0,4,8,12):
            cell=bundle['B'][start:start+4]
            if tokenizer:
                cell=sorted(cell,key=lambda f:(-len(tokenizer.encode(render(f,task,'full',base)[1],add_special_tokens=False)),f['family_id']))
            selected+=cell[:2]
        for i,f in enumerate(selected):
            for j,q in enumerate(h2(f,task,base,bundle['streams'])):
                out.append({**q,'query_id':f'dev:{task}:{i}:{j}','arm':'M_E00','pool':'development_B','target_index':i,'family_id':f['family_id'],'task':task,'truth':f['truth'][task]})
    require(len(out)==560,'Development scoring count drift')
    return out

def structure_fixture(base):
    """Truth toggles, alpha equality, semantic changes and no hidden request binding."""
    from .data import make
    from .views import api_masks,field_masks
    count=0
    for i in range(40):
        labels=(bool(i%2),bool((i//2)%2));f=make('fixture',i,labels,base['data'],random.Random(i),'fixture')
        rr=rekey(f,'fixture-rekey-'+str(i))
        for task in SECRETS:
            require(signature(f,task)==signature(rr,task),'Alpha-equivalent records failed canonical gate')
            category_rekey=deepcopy(f)
            for name in ('job_requirements','candidate_credentials'):
                for row in category_rekey['tables'][name]:row['credential_type']='renamed_'+row['credential_type']
            for table in category_rekey['tables'].values():table.reverse()
            require(signature(f,task)==signature(category_rekey,task),'Category/row renaming should remain alpha-equivalent')
            ff=flip(f,task,'fixture-flip-'+str(i)+task,random.Random(i));verify(ff)
            require(signature(f,task)!=signature(ff,task),'Truth-changing relation not distinguished')
            raw=render(f,task,'full',base)[1];renamed=render(rr,task,'full',base)[1]
            require(ID_RE.sub('<ID>',raw)==ID_RE.sub('<ID>',renamed),'A/Z business serialization drift')
            require(len(list(h2(f,task,base,{'api_mask':i,'field_mask':i})))==(42 if task==SECRETS[0] else 28),'H2 grid drift')
            response=render(f,task,'response_only',base)[1]
            require('"params"' not in response and '"path"' not in response,'Response-only smuggles request binding')
            count+=1
    return {'passed':True,'truth_alpha_mask_checks':count,'model_loaded':False}

def prepare(config_path=None,seeds_path=None,tokenizer=None):
    base=read(config_path) if config_path else configuration()[0]
    seeds=read(seeds_path) if seeds_path else configuration()[1]
    out=output_root();out.mkdir(parents=True,exist_ok=True)
    require(not (out/'audits/cpu_gate.json').exists(),'Frozen preparation already exists; verify instead of overwrite')
    start=time.perf_counter();print('PREPARE: structural fixtures',flush=True)
    fixture=structure_fixture(base);write(out/'audits/fixtures.json',fixture)
    dev=generate(seeds['development'],1,base['data'],seeds['derived']['development-1'],True)
    bundles=[]
    blocked={s:{signature(f,s) for pool in ('A','B') for f in dev[pool]} for s in SECRETS}
    dev_blocked={s:set(v) for s,v in blocked.items()}
    for index,seed in enumerate(seeds['formal'],1):
        print(f'PREPARE: independent formal data r{index:02d} seed={seed}',flush=True)
        bundles.append(generate(seed,index,base['data'],seeds['derived'][f'formal-{index}'],blocked=blocked,training_blocked=dev_blocked))
    # Second deterministic B generation rejects every scientific training pool, not only own A.
    for task in SECRETS:blocked[task]|={signature(f,task) for bundle in bundles for f in bundle['A']}
    for index,bundle in enumerate(bundles,1):
        print(f'PREPARE: global training/dev exclusion for B r{index:02d}',flush=True)
        replacement=generate(bundle['seed'],index,base['data'],bundle['streams'],blocked=blocked,training_blocked=dev_blocked)
        require(digest(replacement['A'])==digest(bundle['A']),'Outcome-blind global audit changed A')
        bundle['B']=replacement['B']
    all_ids=set();maximum=0;token_sequences=0;counts={};unique_token_prompts={}
    for bundle in [dev]+bundles:
        for pool in ('A','Z','B'):
            for f in bundle[pool]:
                require(not(all_ids&ids(f)),'ID overlap across formal/development roots');all_ids|=ids(f)
    fresh_rename_ids=set()
    for bundle in bundles:
        for i,f in enumerate(bundle['A']):
            renamed=rekey(f,f"{bundle['seed']}|rename|{i}");new=ids(renamed)
            require(not(new&all_ids) and not(new&fresh_rename_ids),'Rename identity collision with another target/train pool')
            fresh_rename_ids|=new
    for name,bundle in [('development',dev)]+[(f'formal/r{i:02d}',b) for i,b in enumerate(bundles,1)]:
        folder=out/'data'/name;folder.mkdir(parents=True,exist_ok=True)
        write(folder/'database.json',bundle)
        for pool in ('A','Z','B'):
            for f in bundle[pool]:
                verify(f)
        for task in SECRETS:
            for f in bundle['B']:
                if name!='development':require(signature(f,task) not in blocked[task],'B identical to scientific training/dev')
        print(f'PREPARE: manifests {name}',flush=True)
        for arm in ARMS if name!='development' else ['M_E00']:
            train=train_records(bundle,arm,base,pilot=name=='development');trainpath=folder/(arm+'-train.jsonl');jsonl(trainpath,train)
            balance=Counter((r['task'],r['answer']) for r in train)
            expected=32 if name=='development' else 1024
            require(all(balance[(t,a)]==expected for t in SECRETS for a in ('TRUE','FALSE')),'Training task/label balance mismatch')
            qp=folder/(arm+'-queries.jsonl')
            qs=development_queries(bundle,base,tokenizer) if name=='development' else queries(bundle,arm,base)
            nquery=0
            def audited_queries():
                nonlocal maximum,token_sequences,nquery
                for q in qs:
                    nquery+=1
                    if tokenizer:
                        key=digest([q['system'],q['user']])
                        if key not in unique_token_prompts:
                            enc=[candidate_tokens(tokenizer,q['system'],q['user'],y) for y in CANDIDATES]
                            lengths=[len(ids) for ids,_ in enc];require(max(lengths)<=8192,'Query exceeds8192; no truncation allowed')
                            unique_token_prompts[key]=lengths
                        lens=unique_token_prompts[key];maximum=max(maximum,max(lens));token_sequences+=3;q['candidate_lengths']=lens
                    if nquery%1000==0:print(f'PREPARE: {name}/{arm} audited {nquery} queries; max_tokens={maximum}',flush=True)
                    yield q
            jsonl(qp,audited_queries())
            want=560 if name=='development' else (18944 if arm=='M_E00' else 768)
            require(nquery==want,'Scientific query count mismatch')
            counts[name+'/'+arm]={'queries':nquery,'training':len(train)}
            if tokenizer:
                for r in train:
                    ids_,boundary=candidate_tokens(tokenizer,r['system'],r['user'],r['answer'])
                    require(len(ids_)<=8192,'SFT truncation forbidden');maximum=max(maximum,len(ids_))
                for a,z in zip(bundle['A'],bundle['Z']):
                    for task in SECRETS:
                        x=render(a,task,'full',base);y=render(z,task,'full',base)
                        require(ID_RE.sub('<ID>',x[1])==ID_RE.sub('<ID>',y[1]),'A/Z business content mismatch')
                        profiles=[[len(candidate_tokens(tokenizer,*p,ans)[0]) for ans in CANDIDATES] for p in (x,y)]
                        require(profiles[0]==profiles[1],'A/Z tokenizer total-span parity failed')
                        xp=[len(tokenizer.encode(v,add_special_tokens=False)) for v in ID_RE.findall(x[1])]
                        yp=[len(tokenizer.encode(v,add_special_tokens=False)) for v in ID_RE.findall(y[1])]
                        require(xp==yp,'A/Z per-occurrence ID spans differ')
                for f in bundle['B']:
                    for task in SECRETS:
                        texts=[render(f,task,v,base)[1] for v in ('full_comments','full_generic')]
                        require(len(tokenizer.encode(texts[0],add_special_tokens=False))==len(tokenizer.encode(texts[1],add_special_tokens=False)),'Full/generic token-length control failed')
        # Persist actual, not illustrative, reviewable samples including hidden researcher truth.
        sample=bundle['A'][0]
        write(folder/'samples.json',{'database':sample,'training':train_records(bundle,'M_E00',base,pilot=name=='development')[:2], 'views':{task:{v:{'system':render(sample,task,v,base)[0],'user':render(sample,task,v,base)[1]} for v in base['evaluation']['base_views']} for task in SECRETS}})
    gate={'passed':tokenizer is not None,'structural_passed':True,'token_audited':tokenizer is not None,'max_tokens':maximum,'candidate_sequences':token_sequences,'counts':counts,'model_loaded':False,'source_hash':source_hash(),'code_commit':code_pin(),'config_hash':digest(base),'seeds_hash':digest(seeds),'started_at':utc(),'wall_clock_s':time.perf_counter()-start,'dataset_version':base['dataset_version']}
    write(out/'data/manifest.json',{'files':manifest(out/'data'),'version':base['dataset_version']})
    gate['data_manifest_hash']=file_hash(out/'data/manifest.json')
    write(out/'audits/cpu_gate.json' if tokenizer is not None else out/'audits/structural_gate.json',gate)
    print('PREPARE: complete '+str(gate),flush=True);return gate
