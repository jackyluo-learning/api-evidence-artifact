"""Frozen first-attention mean/last geometry and gradient-guided legal editing.

Only frozen input/first-block weights are loaded. There is no LM head, adapter,
generation, label likelihood, optimizer for model weights, or answer selection.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.prompt_similarity.attention_pooling_data import (
    descriptor, digest, proposals, render)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


class Captured(Exception):
    def __init__(self, tensor): self.tensor=tensor


def attention_output(model, ids=None, x=None, mask=None):
    """Actual HF masking/RoPE, stop at first self_attn.o_proj output."""
    import torch
    source=ids if ids is not None else x
    b,n=source.shape[:2]
    if mask is None:mask=torch.ones((b,n),dtype=torch.long,device=source.device)
    positions=(mask.long().cumsum(-1)-1).clamp(min=0)
    def hook(_m,_args,out):raise Captured(out)
    h=model.layers[0].self_attn.o_proj.register_forward_hook(hook)
    try:
        model(input_ids=ids,inputs_embeds=x,attention_mask=mask,
              position_ids=positions,use_cache=False)
    except Captured as c:return c.tensor
    finally:h.remove()
    raise RuntimeError('First-attention hook was not reached')


def pool(output, mask=None):
    import torch
    if mask is None:mask=torch.ones(output.shape[:2],device=output.device,dtype=torch.long)
    weights=mask.to(output.dtype)
    mean=(output*weights[:,:,None]).sum(1)/weights.sum(1)[:,None]
    indices=torch.arange(output.shape[1],device=output.device)[None,:].expand_as(mask)
    last_index=indices.masked_fill(mask==0,-1).max(1).values
    assert bool((last_index>=0).all())
    last=output[torch.arange(len(output),device=output.device),last_index]
    return {'mean':mean,'last':last}


def cosines(vectors, refs):
    import torch.nn.functional as F
    return {k:F.cosine_similarity(vectors[k].float(),refs[k].float(),dim=-1).mean()
            for k in ('mean','last')}


def fingerprint(model):
    h=hashlib.sha256()
    for name,p in model.state_dict().items():
        h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def assign_prefix_state(model, state, device):
    """Materialize checkpoint weights and nonpersistent RoPE buffers separately."""
    import torch
    model.load_state_dict(state, assign=True, strict=True)
    # RoPE buffers are deliberately absent from the checkpoint state_dict.
    # Recreate only this deterministic module; to_empty() on the loaded model
    # would discard checkpoint parameter values.
    with torch.device('cpu'):
        model.rotary_emb = type(model.rotary_emb)(model.config, device='cpu')
    remaining = [name for name, value in
                 list(model.named_parameters()) + list(model.named_buffers())
                 if value.is_meta]
    if remaining:
        raise RuntimeError(f'Unmaterialized model tensors: {remaining}')
    return model.to(device).eval().requires_grad_(False)


def load_prefix(snapshot, device):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
    cfg=AutoConfig.from_pretrained(snapshot,local_files_only=True)
    assert cfg.num_hidden_layers==36 and cfg.hidden_size==2560
    cfg.num_hidden_layers=1
    if getattr(cfg,'layer_types',None):cfg.layer_types=cfg.layer_types[:1]
    cfg._attn_implementation='sdpa'
    # Never allocate the other 35 blocks; exact stored checkpoint tensors are
    # expanded to FP32, not trained or quantized. Explicitly not NF4 arithmetic.
    with torch.device('meta'):model=Qwen3Model(cfg)
    wanted=set(model.state_dict())
    index=json.loads((snapshot/'model.safetensors.index.json').read_text())['weight_map']
    state={}
    shards={index['model.'+name] for name in wanted}
    for shard in sorted(shards):
        with safe_open(snapshot/shard,framework='pt',device='cpu') as f:
            for name in sorted(wanted):
                key='model.'+name
                if index[key]==shard:state[name]=f.get_tensor(key).float()
    model=assign_prefix_state(model,state,device)
    del state
    return model


class Runner:
    def __init__(self, args, cfg, data):
        import torch
        from transformers import AutoTokenizer
        self.args,self.cfg,self.data=args,cfg,data
        self.out=Path(args.output);self.out.mkdir(parents=True,exist_ok=False)
        self.deadline=(args.allocation_start+cfg['work_seconds']
                       if cfg['work_seconds'] is not None else None)
        self.cal_deadline=(args.allocation_start+cfg['calibration_seconds']
                          if cfg['calibration_seconds'] is not None else None)
        self.phase='calibration';self.forward_times=[];self.gradient_times=[];self.proposal_times=[]
        self.cache={};self.vectors={};self.gradient_diagnostics=[]
        self.snapshot=Path(args.root)/cfg['snapshot']
        self.tok=AutoTokenizer.from_pretrained(self.snapshot,local_files_only=True)
        self.guard()
        self.model=load_prefix(self.snapshot,'cuda')
        self.embed=self.model.get_input_embeddings()
        self.before=fingerprint(self.model)
        save(self.out/'environment.json',{'torch':torch.__version__,
            'transformers':__import__('transformers').__version__,'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(),'dtype':'float32','quantization':None,
            'prefix_only':True,'parameters_requiring_grad':sum(p.requires_grad for p in self.model.parameters()),
            'checkpoint_revision':cfg['model_revision'],'weights_before':self.before,
            'qwen3_implementation_sha256':sha(inspect.getfile(type(self.model))),
            'source_checkpoint_precision_note':'Stored frozen bf16 weights expanded to FP32 for geometry; not fifth-round NF4 evaluation arithmetic.'})
        self.refs={}
        for a in data['anchors']:
            v=self.forward(a['ids']);self.refs[a['anchor_id']]=v
        save(self.out/'status.json',{'status':'running','phase':self.phase,'job_id':os.getenv('SLURM_JOB_ID')})

    def guard(self):
        limits=[self.deadline,self.cal_deadline] if self.phase=='calibration' else [self.deadline]
        limits=[v for v in limits if v is not None]
        if limits and time.time()>min(limits)-10:raise RuntimeError(self.phase+' time budget exhausted')

    def forward(self, ids, x=None, mask=None):
        import torch
        self.guard();torch.cuda.synchronize();start=time.monotonic()
        with torch.no_grad():
            ii=None if x is not None else torch.tensor([ids],device='cuda')
            values=pool(attention_output(self.model,ids=ii,x=x,mask=mask),mask)
            result={k:v.detach().clone() for k,v in values.items()}
        torch.cuda.synchronize();self.forward_times.append(time.monotonic()-start)
        return result

    def make(self, condition, spec):
        c=render(condition['head'],condition['evidence'],spec)
        text=self.tok.apply_chat_template([{'role':'system','content':condition['system']},
             {'role':'user','content':c['user']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc=self.tok(text,add_special_tokens=False,return_offsets_mapping=True)
        ids=enc.input_ids
        assert len(ids)<=self.model.config.max_position_embeddings, 'Cannot truncate evidence'
        assert self.tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==text
        assert self.tok.encode(text,add_special_tokens=False)==ids
        offset=text.index(c['user'])
        # Group gradient energy by semantic rendering regions. Uncovered headers
        # are not edited by this evidence renderer.
        scopes=['all']*len(ids)
        i=0
        for scope,lo,hi in c['segments']:
            lo+=offset;hi+=offset
            while i<len(ids) and enc.offset_mapping[i][1]<=lo:i+=1
            j=i
            while j<len(ids) and enc.offset_mapping[j][0]<hi:
                b,e=enc.offset_mapping[j]
                if e>b and lo<=b and e<=hi:scopes[j]=scope
                j+=1
            i=j
        return {**c,'ids':ids,'rendered_prompt':text,'scopes':scopes,
                'key':digest(ids),'condition_id':condition['condition_id']}

    def score(self, c, source):
        key=(c['condition_id'],c['key'])
        if key in self.cache:return self.cache[key]
        cond=next(q for q in self.data['conditions'] if q['condition_id']==c['condition_id'])
        v=self.forward(c['ids']);scores={k:float(s) for k,s in cosines(v,self.refs[cond['anchor_id']]).items()}
        assert all(math.isfinite(s) and -1.00001<=s<=1.00001 for s in scores.values())
        result={'condition_id':c['condition_id'],'key':c['key'],'scores':scores,'tokens':len(c['ids']),
            'source':source,'spec':c['spec'],'facts_sha256':c['facts_sha256']}
        self.cache[key]=result
        import torch
        self.vectors[c['condition_id']+':'+c['key']]={k:x.cpu() for k,x in v.items()}
        save(self.out/'texts'/f"{c['key']}.json",{k:v for k,v in c.items() if k!='scopes'})
        with (self.out/'scores.jsonl').open('a') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
        return result

    def gradient(self, c, method):
        import torch
        self.guard();torch.cuda.synchronize();start=time.monotonic()
        ids=torch.tensor([c['ids']],device='cuda')
        x=self.embed(ids).detach().requires_grad_(True)
        cond=next(q for q in self.data['conditions'] if q['condition_id']==c['condition_id'])
        score=cosines(pool(attention_output(self.model,x=x)),self.refs[cond['anchor_id']])[method]
        g,=torch.autograd.grad(score,x)
        assert torch.isfinite(g).all()
        torch.cuda.synchronize();self.gradient_times.append(time.monotonic()-start)
        return x.detach(),g.detach(),float(score.detach())

    def candidate_batch(self, cond, current, method, seed):
        import torch
        self.guard();start=time.monotonic()
        x,g,s=self.gradient(current,method)
        energies={}
        norms=g.norm(dim=-1)[0].cpu().tolist()
        for scope,n in zip(current['scopes'],norms):energies[scope]=energies.get(scope,0)+n
        scoped={k:v for k,v in energies.items() if k!='all'}
        scope=max(scoped,key=scoped.get) if scoped else 'all'
        specs=proposals(current['spec'],seed,scope)
        # A variable-length proposal has no canonical positional delta-X.
        # This explicit mean-gradient proxy ranks such proposals, never reported
        # as an exact directional derivative or used as a similarity metric.
        gbar=g.mean(1)[0]
        token_direction=self.embed.weight@gbar
        old_proxy=token_direction[torch.tensor(current['ids'],device='cuda')].mean()
        seen={current['key']};ranked=[]
        for spec in specs:
            c=self.make(cond,spec)
            if c['key'] in seen:continue
            seen.add(c['key'])
            ids=torch.tensor(c['ids'],device='cuda')
            if len(c['ids'])==len(current['ids']):
                delta=float((g[0]*(self.embed(ids)-x[0])).sum())
                kind='same_length_first_order_delta'
            else:
                delta=float((token_direction[ids].mean()-old_proxy)*len(current['ids']))
                kind='variable_length_mean_gradient_proxy'
            ranked.append((delta,c,kind))
        ranked.sort(key=lambda z:(z[0],z[1]['key']))
        selected=ranked[:self.cfg['candidates_per_step']]
        assert len(selected)==self.cfg['candidates_per_step']
        self.proposal_times.append(time.monotonic()-start-self.gradient_times[-1])
        return s,selected,{'scope':scope,'gradient_norm':float(g.norm()),'proposal_count':len(ranked)}

    def calibrate(self):
        import torch
        # Two anchors: longest legal rendering within each secret. No answers.
        chosen=[]
        for task in ('committee_eligible','conflict_review_required'):
            conditions=[c for c in self.data['conditions'] if c['task']==task]
            chosen.append(max(conditions,key=lambda c:max(len(v['ids']) for v in c['variants'])))
        checks=[]
        for cond in chosen:
            longest=max(cond['variants'],key=lambda v:len(v['ids']))
            c=self.make(cond,longest['spec']);assert c['ids']==longest['ids']
            refs=self.refs[cond['anchor_id']]
            first=self.forward(c['ids']);repeat=self.forward(c['ids'])
            drift=max(float((first[k]-repeat[k]).abs().max()) for k in first)
            ids=torch.tensor([c['ids']],device='cuda');x=self.embed(ids).detach()
            from_x=self.forward(None,x=x)
            interface=max(float((first[k]-from_x[k]).abs().max()) for k in first)
            # Right-padding must not change valid-position pooling.
            mask=torch.cat([torch.ones_like(ids),torch.zeros((1,7),device='cuda',dtype=torch.long)],dim=1)
            padded=torch.cat([x,torch.zeros((1,7,x.shape[-1]),device='cuda')],dim=1)
            pv=self.forward(None,x=padded,mask=mask)
            padding=max(abs(float(cosines(pv,refs)[k]-cosines(first,refs)[k])) for k in first)
            assert drift<=1e-4 and interface<=1e-5 and padding<=1e-4
            derivatives=[]
            for method in ('mean','last'):
                xx,g,score=self.gradient(c,method)
                if float(g.norm())<1e-12:raise RuntimeError('Degenerate calibration gradient')
                direction=g/g.square().mean().sqrt()
                scale=float(xx.square().mean().sqrt())
                expected=float((g*direction).sum());trials=[]
                factors=self.cfg.get('finite_difference_rms_factors',[1e-3,3e-3,1e-2])
                for factor in factors:
                    h=scale*factor
                    p=cosines(self.forward(None,x=xx+h*direction),refs)[method]
                    m=cosines(self.forward(None,x=xx-h*direction),refs)[method]
                    observed=float((p-m)/(2*h))
                    error=abs(observed-expected)/max(abs(expected),1e-8)
                    trials.append({'factor':factor,'step':h,'expected':expected,'observed':observed,'relative_error':error,
                                   'score_plus':float(p),'score_minus':float(m),
                                   'perturbation_peak_abs':h*float(direction.abs().max())})
                # Persist before the gate so the first failed derivative retains
                # its condition, pooling method and numerical scale diagnostics.
                save(self.out/f'finite_difference_{cond["condition_id"]}_{method}.json',{
                    'condition_id':cond['condition_id'],'method':method,'tokens':len(c['ids']),
                    'score_at_x':score,'score_no_grad':float(cosines(first,refs)[method]),
                    'input_rms':scale,'gradient_norm':float(g.norm()),
                    'gradient_peak_to_rms':float(direction.abs().max()),'trials':trials,
                    'repeat_max_abs':drift,'interface_max_abs':interface,
                    'padding_similarity_abs':padding})
                assert any(trials[i]['relative_error']<=.05 and trials[i+1]['relative_error']<=.05
                           for i in range(len(trials)-1)), ('Finite difference failed',trials)
                derivatives.append({'method':method,'trials':trials})
                # Measure the real candidate-generation/ranking overhead and four
                # uncached forwards before admitting the full matrix.
                _,candidates,_=self.candidate_batch(cond,c,method,710301)
                for _,candidate,_ in candidates:self.forward(candidate['ids'])
            checks.append({'condition_id':cond['condition_id'],'tokens':len(c['ids']),
                           'repeat_max_abs':drift,'interface_max_abs':interface,
                           'padding_similarity_abs':padding,'derivatives':derivatives})
            save(self.out/'calibration_partial.json',checks)
        selves={a:{k:float(v) for k,v in cosines(ref,ref).items()} for a,ref in self.refs.items()}
        assert all(abs(v-1)<1e-5 for vals in selves.values() for v in vals.values())
        f=max(self.forward_times);g=max(self.gradient_times);p=max(self.proposal_times)
        paths=len(self.data['conditions'])*2*len(self.cfg['search_seeds'])
        steps=paths*self.cfg['max_steps']
        forwards=sum(1+len(c['variants']) for c in self.data['conditions'])+steps*self.cfg['candidates_per_step']+16
        forecast=1.30*(forwards*f+steps*(g+p))+90
        remaining=self.deadline-time.time()
        result={'passed':True,'checks':checks,'self_similarity':selves,
            'max_forward_seconds':f,'max_gradient_seconds':g,'max_proposal_seconds':p,
            'remaining_forward_upper_count':forwards,'remaining_gradient_upper_count':steps,
            'forecast_remaining_seconds':forecast,'remaining_seconds':remaining,
            'budget_passed':forecast<=remaining-30,'paths':paths}
        save(self.out/'calibration.json',result)
        print('CALIBRATION',json.dumps({k:v for k,v in result.items() if k not in ('checks','self_similarity')}),flush=True)
        if not result['budget_passed']:raise RuntimeError('Budget insufficient for unchanged complete pilot; no search launched')
        self.phase='pilot'

    def execute(self):
        import torch
        from collections import defaultdict
        for ci,cond in enumerate(self.data['conditions']):
            self.guard()
            baseline=self.make(cond,descriptor())
            assert baseline['user']==cond['user']
            self.score(baseline,'unchanged_condition')
            for v in cond['variants']:
                c=self.make(cond,v['spec']);assert c['ids']==v['ids']
                self.score(c,'common_pool')
            print('POOL',ci+1,len(self.data['conditions']),cond['condition_id'],flush=True)
        traces=[]
        for cond in self.data['conditions']:
            for start_index,seed in enumerate(self.cfg['search_seeds']):
                # Same two fixed starts for both metrics; no similarity selection.
                start_spec=cond['variants'][self.cfg['start_variant_indices'][start_index]]['spec']
                for method in ('mean','last'):
                    current=self.make(cond,start_spec);trace=[];stalled=0
                    for step in range(self.cfg['max_steps']):
                        s,ranked,info=self.candidate_batch(cond,current,method,seed+step)
                        rows=[]
                        for predicted,c,kind in ranked:
                            value=self.score(c,'search_'+method)
                            rows.append({'candidate_key':c['key'],'predicted_delta':predicted,
                                'prediction_kind':kind,'actual_delta':value['scores'][method]-s,
                                'scores':value['scores'],'tokens':len(c['ids'])})
                        best_index=min(range(len(rows)),key=lambda i:(rows[i]['scores'][method],rows[i]['candidate_key']))
                        best=rows[best_index];accepted=best['scores'][method]<s-self.cfg['improvement_epsilon']
                        trace.append({'step':step,'current_key':current['key'],'score_before':s,
                            'accepted':accepted,'candidates':rows,**info})
                        if accepted:current=ranked[best_index][1];stalled=0
                        else:stalled+=1
                        if stalled>=self.cfg['stagnation_patience']:break
                    result={'condition_id':cond['condition_id'],'method':method,'seed':seed,
                        'start_spec':start_spec,'endpoint_key':current['key'],'trace':trace,
                        'stop_reason':'stagnation' if stalled>=self.cfg['stagnation_patience'] else 'step_limit'}
                    traces.append(result)
                    save(self.out/'paths'/f"{cond['condition_id']}-{method}-{seed}.json",result)
                    save(self.out/'status.json',{'status':'running','phase':'pilot','completed_paths':len(traces),
                        'expected_paths':64,'job_id':os.getenv('SLURM_JOB_ID')})
                    print('PATH',len(traces),64,cond['condition_id'],method,seed,flush=True)
        assert len(traces)==64
        # Uncached endpoint forward replay, one per condition, cross-score both metrics.
        repeats=[]
        for cond in self.data['conditions']:
            tr=next(t for t in traces if t['condition_id']==cond['condition_id'])
            saved=json.loads((self.out/'texts'/f"{tr['endpoint_key']}.json").read_text())
            fresh=self.forward(saved['ids']);values=cosines(fresh,self.refs[cond['anchor_id']])
            old=self.cache[(cond['condition_id'],saved['key'])]['scores']
            delta=max(abs(float(values[k])-old[k]) for k in old)
            assert delta<=1e-4
            repeats.append({'condition_id':cond['condition_id'],'max_similarity_abs':delta})
        after=fingerprint(self.model);assert after==self.before
        torch.save(self.vectors,self.out/'pooled_vectors.pt')
        spans=[]
        for cond in self.data['conditions']:
            rows=[r for (cid,k),r in self.cache.items() if cid==cond['condition_id']]
            spans.append({'condition_id':cond['condition_id'],'unique_texts':len(rows),
                **{k:{'minimum':min(r['scores'][k] for r in rows),'maximum':max(r['scores'][k] for r in rows)}
                   for k in ('mean','last')}})
        save(self.out/'summary.json',{'paths':len(traces),'unique_condition_text_pairs':len(self.cache),
            'ranges':spans,'replays':repeats,'weights_before':self.before,'weights_after':after,
            'training':False,'answer_scoring':False,'Q_computed':False,
            'metric':'cosine of first-attention o_proj output pooled mean or last'})


def main():
    ap=argparse.ArgumentParser()
    for k in ('config','inputs','root','output','code-commit'):ap.add_argument('--'+k,required=True)
    ap.add_argument('--allocation-start',type=float,required=True)
    args=ap.parse_args();cfg=json.loads(Path(args.config).read_text());data=json.loads(Path(args.inputs).read_text())
    out=Path(args.output)
    if out.exists():raise RuntimeError('Attempt directory already exists; never overwrite or automatically resume')
    status='failed';error=None;runner=None
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(RuntimeError('Terminated; partial files retained')))
    try:
        import torch
        assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name()
        torch.set_num_threads(4);torch.manual_seed(710201);torch.cuda.manual_seed_all(710201)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        assert sha(args.inputs)==cfg['inputs_sha256']
        ready=json.loads((Path(args.root)/'environment/ready.json').read_text())
        assert all(ready[k]==v for k,v in cfg['environment'].items())
        for pin in cfg['base_files']:
            assert sha(Path(args.root)/pin['path'])==pin['sha256'],pin['path']
        runner=Runner(args,cfg,data)
        save(out/'config.json',cfg)
        save(out/'provenance.json',{'code_commit':args.code_commit,'config_sha256':sha(args.config),
            'inputs_sha256':sha(args.inputs),'job_id':os.getenv('SLURM_JOB_ID'),
            'source_pins':data['source_pins'],'seed':cfg['search_seeds']})
        runner.calibrate();runner.execute();status='completed'
    except Exception as exc:
        import traceback
        traceback.print_exc();error=repr(exc)
    finally:
        out.mkdir(parents=True,exist_ok=True)
        save(out/'status.json',{'status':status,'error':error,'job_id':os.getenv('SLURM_JOB_ID'),
            'phase':runner.phase if runner else 'initialization',
            'elapsed_allocation_seconds':time.time()-args.allocation_start,
            'gpu_budget_seconds':cfg['allocation_seconds'],'training':False,'answer_scoring':False})
        files=[{'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':sha(p)}
               for p in sorted(out.rglob('*')) if p.is_file() and p.name!='completion.json']
        save(out/'completion.json',{'status':status,'files':files})
    return 0 if status=='completed' else 1


if __name__=='__main__':raise SystemExit(main())
