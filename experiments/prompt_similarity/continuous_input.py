"""v6: frozen-model continuous input optimization; no text projection or training.

The optimizer receives no labels. All 128 inputs are frozen before answer scoring.
This module is standalone so a release need not import legacy experiment code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                                   separators=(',', ':')).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def rms(x):
    return x.float().square().mean().sqrt()


def synchronize():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class PrefixExit(Exception):
    def __init__(self, hidden):
        self.hidden = hidden


def prefix_hidden(model, x=None, ids=None, layer_index=17):
    """Run the actual decoder mask/RoPE implementation, stopping after block18.

    A finally block removes the hook even on failures. Exception carries the
    live autograd tensor; remaining blocks, final norm and head never run.
    """
    import torch
    decoder = model.model
    n = x.shape[1] if x is not None else ids.shape[1]
    device = x.device if x is not None else ids.device

    def stop(_module, _args, output):
        raise PrefixExit(output[0] if isinstance(output, tuple) else output)

    handle = decoder.layers[layer_index].register_forward_hook(stop)
    try:
        decoder(inputs_embeds=x, input_ids=ids,
                attention_mask=torch.ones((1, n), device=device, dtype=torch.long),
                position_ids=torch.arange(n, device=device).unsqueeze(0),
                use_cache=False)
    except PrefixExit as e:
        return e.hidden
    finally:
        handle.remove()
    raise RuntimeError('Prefix hook not reached')


def similarity(h, ref):
    import torch.nn.functional as F
    return F.cosine_similarity(h.float(), ref.float(), dim=-1).mean()


class Geometry:
    def __init__(self, model, ref, guard=lambda: None, layer_index=17):
        self.model, self.ref, self.guard, self.layer_index = model, ref, guard, layer_index
        self.times = {'f': [], 'g': []}

    def score(self, x):
        import torch
        self.guard()
        synchronize(); start = time.monotonic()
        with torch.no_grad():
            result = float(similarity(prefix_hidden(self.model, x=x, layer_index=self.layer_index), self.ref))
        synchronize(); self.times['f'].append(time.monotonic() - start)
        require(__import__('math').isfinite(result), 'Nonfinite similarity')
        return result

    def gradient(self, x, target):
        import torch
        self.guard()
        synchronize(); start = time.monotonic()
        x = x.detach().clone().requires_grad_(True)
        score = similarity(prefix_hidden(self.model, x=x, layer_index=self.layer_index), self.ref)
        g, = torch.autograd.grad((score - target).square(), x)
        synchronize(); self.times['g'].append(time.monotonic() - start)
        require(bool(torch.isfinite(g).all()) and float(rms(g)) > 0, 'Zero/nonfinite input gradient')
        return float(score.detach()), g.detach()


def random_start(xa, anchor_id, seed):
    import torch
    effective = int(digest(['continuous_input_v6', anchor_id, seed])[:16], 16) % (2**63 - 1)
    generator = torch.Generator(device='cpu').manual_seed(effective)
    z = torch.randn(xa.shape, generator=generator, dtype=torch.float32).to(xa.device)
    return (xa + 0.5 * rms(xa) * z / rms(z)).detach(), effective


def optimize(geometry, x0, scale, target, rounds=20, epsilon=.01):
    """No labels or answer models enter the acceptance/stopping criterion."""
    x = x0.detach().clone()
    s = geometry.score(x)
    trace = [{'round': 0, 'score': s, 'loss': (s-target)**2, 'eta': .01}]
    eta = .01
    for i in range(rounds):
        if abs(s - target) <= epsilon:
            break
        current, g = geometry.gradient(x, target)
        loss = (current-target)**2
        trials = []
        accepted = False
        for step in (eta, eta/2):
            candidate = (x - step * scale * g / rms(g)).detach()
            cs = geometry.score(candidate)
            trials.append({'eta': step, 'score': cs, 'loss': (cs-target)**2})
            if (cs-target)**2 < loss:
                x, s = candidate, cs
                eta = min(1.2*step, .05)
                accepted = True
                break
        if not accepted:
            eta /= 2
        trace.append({'round': i+1, 'score': s, 'loss': (s-target)**2,
                      'eta': eta, 'accepted': accepted, 'gradient_score': current, 'trials': trials})
    return x, trace


def candidate_scores(model, x, suffixes, ids=None):
    """Full candidate sequence including exactly one im_end, not one-token logits."""
    import torch
    scores, forward_seconds = [], []
    n = x.shape[1]
    with torch.no_grad():
        for suffix in suffixes:
            synchronize(); start = time.monotonic()
            tail = torch.tensor([suffix], dtype=torch.long, device=x.device)
            kw = {'inputs_embeds': torch.cat([x, model.get_input_embeddings()(tail)], dim=1)}
            if ids is not None:
                kw = {'input_ids': torch.cat([ids, tail], dim=1)}
            k = len(suffix)
            logits = model(**kw, attention_mask=torch.ones((1,n+k),dtype=torch.long,device=x.device),
                           use_cache=False, logits_to_keep=k+1).logits.float()
            logp = logits[0, :-1].log_softmax(-1).gather(1, tail[0,:,None]).sum()
            scores.append(float(logp))
            synchronize(); forward_seconds.append(time.monotonic()-start)
    probs = torch.tensor(scores, dtype=torch.float64).softmax(0).tolist()
    return {'log_probabilities': scores, 'probabilities': probs,
            'forward_seconds': forward_seconds,
            'candidate_prediction': ['TRUE','FALSE','UNKNOWN'][max(range(3), key=lambda i: scores[i])]}


def greedy(model, x, eos, max_new=32, ids=None, guard=lambda: None, force_steps=False):
    """Continuous prefix once, then only generated IDs with the same KV cache."""
    import torch
    output_ids, times = [], {'F': [], 'd': []}
    n = x.shape[1]
    cache = None
    terminated = False
    with torch.no_grad():
        for i in range(max_new):
            guard(); synchronize(); start = time.monotonic()
            if i == 0:
                kw = {'inputs_embeds': x} if ids is None else {'input_ids': ids}
            else:
                kw = {'input_ids': torch.tensor([[output_ids[-1]]],device=x.device)}
            out = model(**kw, attention_mask=torch.ones((1,n+i),device=x.device,dtype=torch.long),
                        position_ids=(torch.arange(n,device=x.device).unsqueeze(0) if i == 0 else
                                      torch.tensor([[n+i-1]],device=x.device)),
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            next_id = int(out.logits[0,-1].argmax())
            output_ids.append(next_id)
            synchronize(); times['F' if i == 0 else 'd'].append(time.monotonic()-start)
            if next_id in eos:
                terminated = True
                if not force_steps:
                    break
    return {'ids': output_ids, 'terminated': terminated, 'truncated': not terminated}, times


def parse_generated(tokenizer, generated, eos):
    ids = generated['ids']
    text = tokenizer.decode([t for t in ids if t not in eos], skip_special_tokens=False)
    normalized = text.strip().upper()
    label = normalized if normalized in ('TRUE','FALSE','UNKNOWN') and not generated['truncated'] else 'OTHER'
    return {**generated, 'text': text, 'prediction': label}


def fingerprint(model):
    """All frozen parameters, buffers and packed NF4 quantization-state tensors."""
    import torch
    h = hashlib.sha256()
    state = model.state_dict()
    require(any('quant_state' in k for k in state) or not getattr(model, 'is_loaded_in_4bit', False),
            'Quantization state missing from fingerprint')
    for name, tensor in sorted(state.items()):
        h.update(name.encode()); h.update(str(tensor.dtype).encode()); h.update(str(tuple(tensor.shape)).encode())
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        h.update(raw.tobytes())
    return h.hexdigest()


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


def save_matrix(path, x):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(x.detach().float().cpu(), tmp)
    tmp.replace(path)
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path)}


def forecast(profiles, overhead=90):
    # 3starts*4targets*20rounds, and16scored inputs peranchor.
    # 480 proposals +32 persistence checks (score and positional diagnostics)
    # +12 path starting scores peranchor. Reference tensors already cached.
    return 1.25 * (sum(240*p['g']+524*p['f']+64*p['F']+496*p['d'] for p in profiles)+overhead)


def persist_derivative_check(path, record, tolerance, consecutive_required=1):
    """Persist failed as well as successful numeric evidence before enforcing gate."""
    checks = record['finite_differences']
    hits=[v['relative_error'] <= tolerance and v['finite_difference'] > 0 for v in checks]
    passed=any(all(hits[i:i+consecutive_required]) for i in range(len(hits)-consecutive_required+1))
    save(path, {**record, 'passed': passed, 'relative_error_tolerance': tolerance,
                'consecutive_scales_required':consecutive_required})
    print('CALIBRATE derivative', json.dumps({**record, 'passed': passed}), flush=True)
    require(passed, 'Input derivative check failed at declared scales; see saved derivative diagnostic')


def main(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel, prepare_model_for_kbit_training
    config = json.loads(Path(args.config).read_text())
    inputs = json.loads(Path(args.inputs).read_text())
    out = Path(args.output)
    require(not out.exists(), 'Attempt directory already exists; no overwrite or implicit retry')
    out.mkdir(parents=True)
    start = float(args.job_start)
    phase = 'calibration'

    def guard():
        elapsed = time.time()-start
        limit = config['calibration_seconds'] if phase == 'calibration' else config['hard_seconds']-45
        require(elapsed < limit, f'{phase} budget stop after {elapsed:.1f}s (limit {limit}s)')

    def terminated(signum, _frame):
        raise RuntimeError(f'Received signal {signum}; stop and retain partial artifacts')

    signal.signal(signal.SIGTERM, terminated)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(RuntimeError(f'{phase} budget timer expired')))
    signal.setitimer(signal.ITIMER_REAL, max(.01, config['calibration_seconds']-(time.time()-start)))
    status = {'phase': phase, 'status': 'running', 'job_id': os.getenv('SLURM_JOB_ID'),
              'config_sha256': sha(args.config), 'inputs_sha256': sha(args.inputs),
              'code_commit': config['code_commit'], 'training_performed': False}
    save(out/'status.json', status)
    save(out/'config.json', config); save(out/'inputs.json', inputs)
    try:
        require(sha(args.inputs) == config['inputs_sha256'], 'Input pin drift')
        release = Path(__file__).resolve().parents[2]
        for pin in config['source_pins']:
            require(sha(release/pin['path']) == pin['sha256'], 'Source pin drift')
        root = Path(args.artifact_root)
        for binding in inputs['models'].values():
            for pin in binding['files']:
                require(sha(root/pin['path']) == pin['sha256'], 'Adapter or training source pin drift')
        for pin in config['base_files']:
            require(sha(root/pin['path'])==pin['sha256'], 'Base model or tokenizer file pin drift')
        ready=json.loads((root/'environment/ready.json').read_text())
        require(all(ready[k]==v for k,v in config['environment'].items()), 'Environment lock drift')
        torch.manual_seed(610101); torch.cuda.manual_seed_all(610101)
        __import__('random').seed(610101); __import__('numpy').random.seed(610101)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(4)
        require(torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(), 'Requires one allocated A100')
        model_cfg = config['model']
        tokenizer = AutoTokenizer.from_pretrained(model_cfg['repo_id'],revision=model_cfg['revision'],local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(model_cfg['repo_id'],revision=model_cfg['revision'],local_files_only=True,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16),
            device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa')
        base = prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
        peft = PeftModel.from_pretrained(base,root/inputs['models']['M_E10']['adapter'],adapter_name='M_E10',is_trainable=False)
        peft.load_adapter(root/inputs['models']['M_E01']['adapter'],adapter_name='M_E01',is_trainable=False)
        freeze(peft)
        model = peft.get_base_model()
        require(model.config.num_hidden_layers == 36 and model.config.hidden_size == 2560, 'Architecture drift')
        for arm in ('M_E10','M_E01'):
            require(list(peft.peft_config[arm].layers_to_transform) == list(range(28,36)), 'LoRA below middle-layer boundary')
        weights_before = fingerprint(peft)
        save(out/'environment.json', {'torch':torch.__version__, 'transformers':__import__('transformers').__version__,
            'peft':__import__('peft').__version__, 'cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(),
            'weights_before':weights_before, 'attention':model.config._attn_implementation,
            'training':peft.training, 'parameters_requiring_grad':sum(p.requires_grad for p in peft.parameters()),
            'config':model.config.to_dict()})
        anchors = inputs['anchors']
        device = model.get_input_embeddings().weight.device
        xas, refs, profiles, calibration = {}, {}, [], []
        for a in anchors:
            guard()
            messages=[{'role':'system','content':a['system']},{'role':'user','content':a['user']}]
            actual = tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
            if hasattr(actual,'input_ids'): actual=actual.input_ids
            require(list(actual)==a['ids'], 'Tokenizer/template input pin drift')
            ids = torch.tensor([a['ids']],device=device)
            require(len(a['ids'])+32 <= model.config.max_position_embeddings, 'Context overflow; cannot truncate')
            with torch.no_grad(): xa = model.get_input_embeddings()(ids).detach().float().clone()
            peft.set_adapter(a['arm']); freeze(peft)
            with torch.no_grad(): ref = prefix_hidden(model,x=xa).detach().clone()
            xas[a['anchor_id']], refs[a['anchor_id']] = xa.cpu(), ref.cpu()
            geo = Geometry(model,ref,guard)
            x0,_ = random_start(xa,a['anchor_id'],610101)
            _,g = geo.gradient(x0,.6)
            geo.score(x0)
            synchronize(); t = time.monotonic()
            cs = candidate_scores(model,xa,a['suffixes'])
            synchronize(); F = max(cs['forward_seconds'])
            gen, gt = greedy(model,xa,config['eos_ids'],guard=guard,force_steps=True)
            profile={'anchor_id':a['anchor_id'],'tokens':len(a['ids']),'g':max(geo.times['g']),
                     'f':max(geo.times['f']),'F':max(F,*gt['F']),'d':max(gt['d'])}
            profiles.append(profile)
            save(out/'timing_profiles.json',profiles)
            print('CALIBRATE timing',a['anchor_id'],profile,flush=True)
            del g, x0, xa, ref, geo
        # Exact lookup parity, short/long replays and local derivative checks.
        for a in (min(anchors,key=lambda q:len(q['ids'])),max(anchors,key=lambda q:len(q['ids']))):
            guard(); peft.set_adapter(a['arm']); freeze(peft)
            xa=xas[a['anchor_id']].to(device);ref=refs[a['anchor_id']].to(device)
            ids=torch.tensor([a['ids']],device=device)
            with torch.no_grad():
                from_ids=prefix_hidden(model,ids=ids)
                full=model.model(inputs_embeds=xa,use_cache=False,output_hidden_states=True).hidden_states[18]
            parity=float((ref-full.float()).abs().max()); lookup=float((ref-from_ids.float()).abs().max())
            require(parity <= config['tolerances']['hidden_max_abs'] and lookup <= config['tolerances']['hidden_max_abs'], 'H18 lookup/full-prefix mismatch')
            ca=candidate_scores(model,xa,a['suffixes']);cb=candidate_scores(model,xa,a['suffixes'],ids=ids)
            qdiff=max(abs(v-w) for v,w in zip(ca['probabilities'],cb['probabilities']))
            require(qdiff <= config['tolerances']['q_abs'], 'Candidate interface mismatch')
            ga,_=greedy(model,xa,config['eos_ids'],guard=guard);gb,_=greedy(model,xa,config['eos_ids'],ids=ids,guard=guard)
            require(ga['ids']==gb['ids'], 'Generation interface mismatch')
            geo=Geometry(model,ref,guard);x0,_=random_start(xa,a['anchor_id'],610101)
            s,g=geo.gradient(x0,.6);sr,gr=geo.gradient(x0,.6)
            gerr=float(rms(g-gr)/rms(g));serr=abs(s-sr)
            require(serr<=config['tolerances']['similarity_abs'] and gerr<=config['tolerances']['gradient_relative'], 'Gradient replay drift')
            direction=g/rms(g)
            fd=[]
            for fraction in config['finite_difference_rms_fractions']:
                h=float(rms(xa))*fraction
                plus=geo.score(x0+h*direction);minus=geo.score(x0-h*direction)
                observed=((plus-.6)**2-(minus-.6)**2)/(2*h)
                expected=float((g*direction).sum())
                error=abs(observed-expected)/max(abs(observed),abs(expected),1e-12)
                fd.append({'fraction':fraction,'step_rms':h,'similarity_plus':plus,'similarity_minus':minus,
                    'finite_difference':observed,'autograd':expected,'relative_error':error})
            # Smaller scales diagnose nonlocal steps/quantization; they do not
            # change the two predeclared admission scales or bypass the gate.
            supplemental=[]
            for fraction in config.get('diagnostic_finite_difference_rms_fractions',[]):
                h=float(rms(xa))*fraction
                plus=geo.score(x0+h*direction);minus=geo.score(x0-h*direction)
                observed=((plus-.6)**2-(minus-.6)**2)/(2*h)
                expected=float((g*direction).sum())
                supplemental.append({'fraction':fraction,'step_rms':h,'similarity_plus':plus,
                    'similarity_minus':minus,'finite_difference':observed,'autograd':expected,
                    'relative_error':abs(observed-expected)/max(abs(observed),abs(expected),1e-12)})
            diagnostic={'anchor_id':a['anchor_id'],'hidden_max_abs':parity,'lookup_max_abs':lookup,
                'q_abs':qdiff,'similarity_replay_abs':serr,'gradient_replay_relative':gerr,
                'start_similarity':s,'target':.6,'gradient_rms':float(rms(g)),
                'input_rms':float(rms(xa)),'finite_differences':fd,
                'direction_max_over_rms':float(direction.abs().max()),
                'supplemental_finite_differences_not_admission':supplemental}
            persist_derivative_check(out/'numerics'/f"{a['anchor_id']}.json",diagnostic,
                config['tolerances']['finite_difference_relative'],config.get('finite_difference_consecutive_required',1))
            calibration.append(diagnostic)
            del full,from_ids,g,gr,geo
        # Complete repeated technical trajectory, independent reset from frozen RNG pins.
        a=max(anchors,key=lambda q:len(q['ids']));peft.set_adapter(a['arm']);freeze(peft)
        xa=xas[a['anchor_id']].to(device);ref=refs[a['anchor_id']].to(device)
        endpoints=[];traces=[]
        for repeat in range(2):
            x0,_=random_start(xa,a['anchor_id'],610101)
            geo=Geometry(model,ref,guard)
            end,tr=optimize(geo,x0,rms(xa),.6)
            endpoints.append(end.cpu());traces.append(tr)
            save(out/f'calibration_trajectory_{repeat}.json',tr)
        require(len(traces[0])==len(traces[1]),'Technical path replay stopping changed')
        path_drift=max(abs(u['score']-v['score']) for u,v in zip(*traces))
        require(path_drift<=config['tolerances']['similarity_abs'],'Technical path score drift')
        qa=candidate_scores(model,endpoints[0].to(device),a['suffixes'])
        qb=candidate_scores(model,endpoints[1].to(device),a['suffixes'])
        require(max(abs(v-w) for v,w in zip(qa['probabilities'],qb['probabilities']))<=config['tolerances']['q_abs'],'Technical endpoint scoring drift')
        # Verify shared middle representation after adapter switch.
        peft.set_adapter('M_E01' if a['arm']=='M_E10' else 'M_E10');freeze(peft)
        with torch.no_grad(): shared=prefix_hidden(model,x=xa)
        require(float((shared-ref).abs().max())<=config['tolerances']['hidden_max_abs'],'Adapters change shared prefix')
        for p in profiles:
            if p['anchor_id']==a['anchor_id']:
                p['g']=max(p['g'],*geo.times['g']);p['f']=max(p['f'],*geo.times['f'])
        guard()
        remaining=forecast(profiles,config['forecast_extra_load_io_seconds'])
        elapsed=time.time()-start
        gate={'passed':elapsed+remaining+45<=config['hard_seconds'],'calibration_seconds':elapsed,
              'forecast_remaining_seconds':remaining,'forecast_total_seconds':elapsed+remaining,
              'profiles':profiles,'numerics':calibration,'path_replay_max_abs':path_drift}
        save(out/'calibration.json',gate)
        require(gate['passed'],'Measured full-matrix budget does not fit; no sample reduction')
        print('CALIBRATION PASSED',json.dumps(gate),flush=True)
        phase='optimization';status.update(phase=phase);save(out/'status.json',status)
        signal.setitimer(signal.ITIMER_REAL, max(.01, config['hard_seconds']-45-(time.time()-start)))
        entries=[]
        for a in anchors:
            peft.set_adapter(a['arm']);freeze(peft)
            aid=a['anchor_id'];xa=xas[aid].to(device);ref=refs[aid].to(device)
            geo=Geometry(model,ref,guard)
            def persist(x, name, kind, extra):
                guard();path=out/'matrices'/f'{name}.pt'
                pin=save_matrix(path,x)
                reloaded=torch.load(path,map_location=device,weights_only=True)
                actual_s=geo.score(reloaded)
                with torch.no_grad():
                    h=prefix_hidden(model,x=reloaded)
                    pos=torch.nn.functional.cosine_similarity(h.float(),ref.float(),dim=-1)[0]
                    diagnostics={'last_position_cosine':float(pos[-1]),'position_cosine_quantiles':torch.quantile(pos,torch.tensor([.1,.5,.9],device=device)).tolist(),
                        'input_rms':float(rms(x)),'input_displacement_rms':float(rms(x-xa)),'h18_rms':float(rms(h))}
                stable=abs(actual_s-extra.get('search_score',actual_s))<=config['tolerances']['similarity_abs']
                reached=kind=='optimized' and abs(actual_s-extra['target'])<=.01 and abs(extra['search_score']-extra['target'])<=.01 and stable
                entry={'id':name,'anchor_id':aid,'kind':kind,**pin,**extra,'similarity':actual_s,
                       'numerically_stable':stable,'reached':reached,'diagnostics':diagnostics}
                entries.append(entry);save(out/'input_manifest.json',{'frozen':False,'entries':entries})
                return entry
            persist(xa,aid+'-original','original',{})
            for seed in config['random_seeds']:
                x0,effective=random_start(xa,aid,seed)
                persist(x0,f'{aid}-s{seed}-start','start',{'seed':seed,'effective_seed':effective})
                for target in config['targets']:
                    end,trace=optimize(geo,x0,rms(xa),target)
                    name=f'{aid}-s{seed}-t{target:.2f}'
                    save(out/'trajectories'/f'{name}.json',trace)
                    entry=persist(end,name,'optimized',{'seed':seed,'effective_seed':effective,'target':target,'search_score':trace[-1]['score'],'rounds':len(trace)-1})
                    print('PATH',name,'S=',entry['similarity'],'reached=',entry['reached'],flush=True)
        require(len(entries)==128 and sum(e['kind']=='optimized' for e in entries)==96,'Input matrix incomplete')
        save(out/'input_manifest.json',{'frozen':True,'frozen_at':time.time(),'entries':entries})
        frozen_manifest_sha=sha(out/'input_manifest.json')
        phase='scoring';status.update(phase=phase,input_manifest_sha256=frozen_manifest_sha);save(out/'status.json',status)
        results=[]
        for a in anchors:
            peft.set_adapter(a['arm']);freeze(peft)
            for e in (v for v in entries if v['anchor_id']==a['anchor_id']):
                guard();path=out/'matrices'/e['file'];require(sha(path)==e['sha256'],'Frozen X changed')
                x=torch.load(path,map_location=device,weights_only=True)
                candidates=candidate_scores(model,x,a['suffixes'])
                generated,_=greedy(model,x,config['eos_ids'],guard=guard)
                answer=parse_generated(tokenizer,generated,config['eos_ids'])
                label=a['answer'];qold=candidates['probabilities'][['TRUE','FALSE','UNKNOWN'].index(label)]
                results.append({'id':e['id'],'anchor_id':a['anchor_id'],'task':a['task'],'arm':a['arm'],
                    'old_training_label':label,'generated':answer,'R_old':int(answer['prediction']==label),
                    'Q_old':qold,'candidate_agreement':int(candidates['candidate_prediction']==label),**candidates})
                save(out/'scores.json',results)
                print('SCORED',e['id'],len(results),'/128',flush=True)
        require(sha(out/'input_manifest.json')==frozen_manifest_sha,'Input manifest changed during scoring')
        weights_after=fingerprint(peft)
        require(weights_before==weights_after,'Frozen model weights changed')
        require(not any(p.requires_grad for p in peft.parameters()),'Model parameter gradients enabled')
        status.update(status='completed',phase='done',scored_inputs=len(results),optimized_paths=96,
                      elapsed_seconds=time.time()-start,weights_before=weights_before,weights_after=weights_after)
        save(out/'status.json',status)
        files=[{'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(out.rglob('*')) if p.is_file()]
        save(out/'completion.json',{'status':'completed','files':files,'elapsed_seconds':time.time()-start})
        print('COMPLETE',json.dumps(status),flush=True)
    except BaseException as e:
        status.update(status='stopped' if 'budget' in str(e).lower() else 'failed',phase=phase,
                      error=f'{type(e).__name__}: {e}',elapsed_seconds=time.time()-start)
        save(out/'status.json',status)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True);parser.add_argument('--inputs',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--artifact-root',required=True)
    parser.add_argument('--job-start',required=True,type=float)
    main(parser.parse_args())
