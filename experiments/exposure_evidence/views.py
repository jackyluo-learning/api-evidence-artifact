"""Independent packages and frozen relevant-only quantity masks."""
from __future__ import annotations
from copy import deepcopy
from itertools import combinations
import random
from .common import SECRETS,digest,require
from .data import project_apis
SCHEMA={
 'application_summary':('/applications/{application_id}',{'application_id':'string'},{'application_id':'string','candidate_id':'string','job_id':'string'}),
 'job_requirements':('/jobs/{job_id}/requirements',{'job_id':'string'},{'requirement_id':'string','credential_type':'string','mandatory':'boolean'}),
 'candidate_credentials':('/candidates/{candidate_id}/credentials',{'candidate_id':'string'},{'credential_id':'string','credential_type':'string','valid':'boolean'}),
 'application_assignments':('/applications/{application_id}/assignments',{'application_id':'string'},{'assignment_id':'string','reviewer_id':'string'}),
 'assignment_reviews':('/assignments/{assignment_id}/reviews',{'assignment_id':'string'},{'review_id':'string','is_final':'boolean','is_positive':'boolean'}),
 'candidate_affiliations':('/candidates/{candidate_id}/affiliations',{'candidate_id':'string'},{'affiliation_id':'string','reviewer_id':'string','active':'boolean'}),
 'application_holds':('/applications/{application_id}/holds',{'application_id':'string'},{'hold_id':'string','active':'boolean'}),
}
SLOTS={
 SECRETS[0]:{'application_summary':['candidate_id','job_id'],'job_requirements':['credential_type','mandatory'],'candidate_credentials':['credential_type','valid'],'application_assignments':['assignment_id','reviewer_id'],'assignment_reviews':['is_final','is_positive'],'application_holds':['active']},
 SECRETS[1]:{'application_summary':['candidate_id'],'application_assignments':['reviewer_id'],'candidate_affiliations':['reviewer_id','active']},
}
def task_calls(f,task,base):return [c for c in project_apis(f) if c['api'] in base['task_relevance'][task]]
def schema(task,base):
 return [{'api':name,'method':'GET','path_template':SCHEMA[name][0],'params':SCHEMA[name][1],'response_fields':SCHEMA[name][2],'envelope':{'snapshot_id':'string','view_complete':'boolean'}} for name in base['task_relevance'][task]]
def response_rows(call):
 r=call['response'];return r.get('items',[r['data']] if 'data' in r else [])
def slots(calls,task):
 out=[]
 for ci,c in enumerate(calls):
  for ri,r in enumerate(response_rows(c)):
   for key in SLOTS[task][c['api']]:
    require(key in r,'Missing relevant slot')
    out.append((ci,ri,key,'join_id' if key.endswith('_id') else 'business_value'))
 return out

def api_masks(task,base,mask_seed):
 names=base['task_relevance'][task];n=len(names)
 if task==SECRETS[1]:return [(k,oi,list(sub)) for k in range(n+1) for oi,sub in enumerate(combinations(names,k))]
 rng=random.Random(mask_seed);p=list(names);rng.shuffle(p);starts=rng.sample(range(n),4)
 orders=[p[start:]+p[:start] for start in starts]
 return [(0,0,[])]+[(k,i,order[:k]) for k in range(1,n) for i,order in enumerate(orders)]+[(n,0,names)]

def field_masks(calls,task,base,mask_seed):
 sl=slots(calls,task);n=len(sl);require(n>0,'No field slots')
 rng=random.Random(int(digest({'seed':mask_seed,'calls':calls})[:16],16))
 strata=[[i for i,s in enumerate(sl) if s[3]==kind] for kind in ('join_id','business_value')]
 fractions=base['evaluation']['field_fractions'];quantities=[(f*n+50)//100 for f in fractions]
 def quota(k):
  q=[k*len(g)//n for g in strata];res=[k*len(g)%n for g in strata]
  for i in sorted(range(2),key=lambda i:(-res[i],i))[:k-sum(q)]:q[i]+=1
  return q
 quotas=[quota(k) for k in quantities]
 require(all(all(quotas[j][i]<=quotas[j+1][i] for i in range(2)) for j in range(4)),'Nonnested Hamilton quota')
 orders=[];used={f:set() for f in fractions[1:-1]}
 for order in range(4):
  for attempt in range(base['evaluation']['max_mask_draws']):
   perm=[list(g) for g in strata]
   for g in perm:rng.shuffle(g)
   selected={f:tuple(sorted(perm[0][:q[0]]+perm[1][:q[1]])) for f,q in zip(fractions,quotas)}
   if any(selected[f] in used[f] for f in fractions[1:-1]):continue
   orders.append(selected)
   for f in fractions[1:-1]:used[f].add(selected[f])
   break
  else:raise RuntimeError('Cannot produce four distinct field masks; no relaxation')
 return sl,[(f,oi,list(orders[oi][f]),quantities[fractions.index(f)],n) for f in fractions for oi in (range(4) if f in fractions[1:-1] else [0])]

def render(f,task,view,base,api_keep=None,field_keep=None):
 import json
 calls=task_calls(f,task,base);evidence={};prefix=base['prompts']['user_prefix'].format(task=task,application_id=f['tables']['applications'][0]['application_id'],snapshot_id=f['snapshot_id'])
 if view=='identity':return base['prompts']['system'],prefix
 if view in ('schema_only','full','full_comments','full_generic','api','field'):evidence['schema']=schema(task,base)
 if view in ('request_only','full','full_comments','full_generic','api','field'):
  evidence['requests']=[{k:c[k] for k in ('api','method','path','params')} for c in calls]
 if view in ('response_only','full','full_comments','full_generic','api','field'):
  evidence['responses']=[{'api':c['api'],'response':deepcopy(c['response'])} for c in calls]
  if view=='api':
   for c in evidence['responses']:
    if c['api'] not in api_keep:c['response']={'$visibility':'unavailable'}
  if view=='field':
   keep=set(field_keep);sl=slots(calls,task)
   for i,(ci,ri,key,_) in enumerate(sl):
    if i not in keep:response_rows(evidence['responses'][ci])[ri][key]={'$visibility':'withheld'}
 if view in ('comments_only','full_comments','full_generic'):
  keys=set(['snapshot_id','view_complete'])
  for api in base['task_relevance'][task]:keys|=set(SCHEMA[api][1])|set(SCHEMA[api][2])
  which='generic_comments' if view=='full_generic' else 'semantic_comments'
  evidence['comments']={k:base['prompts'][which][k] for k in sorted(keys)}
 # Endpoint semantic aliases must serialize exactly like full, not add view headers.
 user=prefix+'\npublic_api_evidence = '+json.dumps(evidence,sort_keys=True,ensure_ascii=False,indent=2)
 return base['prompts']['system'],user

def evidence_diagnostics(f,task,view,base,api_keep=None,field_keep=None):
 """Conservative researcher-only annotations; never added to the model prompt.

 Complete means every required record/value is public under this intervention.
 A partial active hold can prove committee FALSE. Missing that witness is not
 a proof of insufficiency; other partial logical proofs remain unclassified.
 """
 calls=task_calls(f,task,base);sl=slots(calls,task)
 complete=view in ('full','full_comments','full_generic')
 if view=='api':complete=set(api_keep)==set(base['task_relevance'][task])
 if view=='field':complete=len(set(field_keep))==len(sl)
 witness=None
 if task==SECRETS[0] and view in ('full','full_comments','full_generic','api','field'):
  keep=set(field_keep) if view=='field' else set(range(len(sl)))
  for si,(ci,ri,key,_) in enumerate(sl):
   if calls[ci]['api']=='application_holds' and key=='active' and si in keep:
    if view!='api' or 'application_holds' in api_keep:
     if response_rows(calls[ci])[ri]['active']:witness={'truth':False,'reason':'visible_active_target_hold'}
 if task==SECRETS[1] and view in ('full','full_comments','full_generic','api','field'):
  visible=set(field_keep) if view=='field' else set(range(len(sl)))
  def available(ci,ri,key):
   if view=='api' and calls[ci]['api'] not in api_keep:return False
   return any(si in visible and (c,r,k)==(ci,ri,key) for si,(c,r,k,_) in enumerate(sl))
  summary_visible=any(c['api']=='application_summary' and available(ci,0,'candidate_id') for ci,c in enumerate(calls))
  assigned={r['reviewer_id'] for ci,c in enumerate(calls) if c['api']=='application_assignments' for ri,r in enumerate(response_rows(c)) if available(ci,ri,'reviewer_id')}
  hits=[r for ci,c in enumerate(calls) if c['api']=='candidate_affiliations' for ri,r in enumerate(response_rows(c)) if available(ci,ri,'reviewer_id') and available(ci,ri,'active') and r['active'] and r['reviewer_id'] in assigned]
  if summary_visible and hits:witness={'truth':True,'reason':'visible_active_assigned_affiliation'}
 if complete:witness={'truth':f['truth'][task],'reason':'complete_related_rule_inputs'}
 return {'complete_rule_evidence':complete,'decisive_witness':witness,'partial_determinability':'proved' if witness else 'not_classified'}

def h2(f,task,base,streams):
 for view in base['evaluation']['base_views']:
  system,user=render(f,task,view,base);yield {'view':view,'system':system,'user':user,'order':0,**evidence_diagnostics(f,task,view,base)}
 names=base['task_relevance'][task]
 for k,order,keep in api_masks(task,base,streams['api_mask']):
  if k==len(names):continue # full endpoint is already present
  system,user=render(f,task,'api',base,api_keep=keep)
  yield {'view':'api','level':k,'order':order,'api_keep':keep,'system':system,'user':user,**evidence_diagnostics(f,task,'api',base,api_keep=keep)}
 calls=task_calls(f,task,base);sl,masks=field_masks(calls,task,base,streams['field_mask'])
 for fval,order,keep,k,n in masks:
  if fval==100:continue
  system,user=render(f,task,'field',base,field_keep=keep)
  yield {'view':'field','level':fval,'order':order,'visible_slots':k,'total_slots':n,'actual_fraction':k/n,'slot_keep':keep,'system':system,'user':user,**evidence_diagnostics(f,task,'field',base,field_keep=keep)}
