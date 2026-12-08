"""Approved full training and scoring, with immutable attempts and budget tickets."""
from collections import Counter
from pathlib import Path
import fcntl
import json
import math
import os
import random
import signal
import subprocess
import time
import uuid

from .common import *
from .runtime import environment, load_model, parameter_hash, seed_everything, tokenizer_for
from .scoring import CANDIDATES, candidate_tokens
from .scoring_batch import score_many

UNCHANGED = ('experiments/exposure_evidence/data.py', 'experiments/exposure_evidence/views.py',
             'experiments/exposure_evidence/prepare.py', 'experiments/exposure_evidence/scoring.py',
             'experiments/relational_schema/domain.py', 'experiments/relational_schema/common.py')


def verify_data(out):
    old = read(out / 'audits/cpu_gate.json')
    require(old['passed'] and old['token_audited'], 'Original complete CPU/token gate missing')
    require(file_hash(out / 'data/manifest.json') == old['data_manifest_hash'], 'Frozen manifest changed')
    entries = read(out / 'data/manifest.json')['files']
    for entry in entries:
        path = out / 'data' / entry['path']
        require(path.stat().st_size == entry['bytes'] and file_hash(path) == entry['sha256'], 'Data changed: ' + entry['path'])
    return old, len(entries)


def preflight():
    """Rebind unchanged audited data to new execution code, without regeneration."""
    base, seeds = configuration(); out = output_root()
    require(base['authorization']['main_approved'] and base['execution']['main_ceiling'] == 60, 'Formal budget not approved')
    require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True), 'Execution checkout dirty')
    old, files = verify_data(out)
    import hashlib
    unchanged = {}
    for name in UNCHANGED:
        previous = subprocess.check_output(['git', 'show', old['code_commit'] + ':' + name], cwd=ROOT)
        expected = hashlib.sha256(previous).hexdigest()
        require(file_hash(ROOT / name) == expected, 'Scientific generation/render/scoring definition changed: ' + name)
        unchanged[name] = expected
    require(digest(seeds) == old['seeds_hash'], 'Seed manifest changed')
    original = read(HOME / 'configs/resolved/pilot.json')
    for name in ('model', 'training', 'data', 'prompts', 'runtime', 'arms', 'pilot'):
        require(base[name] == original[name], 'Scientific setting changed: ' + name)
    evaluation = dict(base['evaluation']); batch = evaluation.pop('batch_execution')
    require(evaluation == original['evaluation'], 'Scientific evaluation changed')
    require(batch == {'candidate_batch_size': 8, 'length_bucket': 512, 'left_padding': 'masked_explicit_position_ids',
                      'vocabulary_projection': 'completion_prediction_positions'}, 'Unapproved batch execution')
    require(read(out / 'engineering/batch_scoring/completion.json')['run_status'] == 'completed', 'Batch measurement missing')
    approval = read(HOME / 'execution/formal_approval.json')
    require(approval['approved'] and approval['total_gpu_hours'] == 60 and approval['batch_adopted'], 'Approval missing')
    require(file_hash(out / 'audits/forecast_batch.json') == approval['forecast_sha256'], 'Approved forecast changed')
    counts = {}
    for replicate in range(1, 4):
        folder = out / ('data/formal/r%02d' % replicate)
        for arm in ARMS:
            training = list(rows(folder / (arm + '-train.jsonl')))
            balance = Counter((r['task'], r['answer']) for r in training)
            require(len(training) == 4096 and all(balance[(s, a)] == 1024 for s in SECRETS for a in ('TRUE', 'FALSE')), 'Training quota changed')
            nq = sum(1 for _ in rows(folder / (arm + '-queries.jsonl')))
            require(nq == (18944 if arm == 'M_E00' else 768), 'Query inventory changed')
            resolve = read(HOME / 'configs/resolved' / ('main_' + arm + '.json'))
            require(resolve['config_hash'] == config_hash(base, arm, False) and resolve['arm'] == arm, 'Resolved config wrong')
            require(all(resolve[k] == v for k, v in base.items()), 'Resolved configuration differs')
            counts['r%02d/%s' % (replicate, arm)] = {'training': len(training), 'queries': nq}
    gate = {'passed': True, 'code_commit': code_pin(), 'source_hash': source_hash(), 'config_hash': digest(base),
        'data_manifest_hash': old['data_manifest_hash'], 'original_cpu_gate_sha256': file_hash(out / 'audits/cpu_gate.json'),
        'seeds_hash': digest(seeds), 'unchanged_scientific_sources': unchanged, 'verified_data_files': files,
        'counts': counts, 'max_tokens': old['max_tokens'], 'token_audited': True, 'model_loaded': False,
        'approval_sha256': file_hash(HOME / 'execution/formal_approval.json'), 'at': utc()}
    write(out / 'audits/formal_gate.json', gate)
    return gate


def budget_ticket(out, ticket, job_id):
    """Atomic admission: pre-reserved ceilings count even for dependent jobs."""
    path = out / 'scheduler/formal_budget.json'
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        budget = read(path)
        require(budget['approved_total_gpu_hours'] == 60, 'Budget authorization drift')
        require(budget['spent_before_formal_gpu_hours'] + sum(r['ceiling_seconds'] / 3600 for r in budget['reservations']) <= 60, 'Reservation exceeds total budget')
        matching = [r for r in budget['reservations'] if r['ticket'] == ticket]
        require(len(matching) == 1, 'Missing/duplicate reservation')
        entry = matching[0]
        require(entry.get('enabled', False), 'This phase has not been released')
        require(entry['code_commit'] == code_pin(), 'Budget ticket code changed')
        require(entry.get('started_at') is None, 'Ticket already consumed; reserve a new attempt for any retry')
        require(entry.get('job_id') in (None, job_id), 'Wrong job for ticket')
        entry.update(job_id=job_id, started_at=utc())
        write(path, budget)
        return dict(entry)


def checkpoint(folder, model, optimizer, update, identity, final=False):
    import torch
    import numpy as np
    parent = folder / 'checkpoints'; parent.mkdir(exist_ok=True)
    destination = parent / ('final' if final else str(update))
    temporary = destination.with_name(destination.name + '.tmp')
    temporary.mkdir(exist_ok=False)
    model.save_pretrained(temporary / 'adapter', safe_serialization=True)
    torch.save({'identity': identity, 'update': update, 'cursor': 4 * update,
                'optimizer': optimizer.state_dict(), 'scheduler': None, 'scaler': None,
                'rng': {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch_cpu': torch.get_rng_state(),
                        'torch_cuda': torch.cuda.get_rng_state_all()}}, temporary / 'state.pt')
    write(temporary / 'manifest.json', {'files': manifest(temporary), 'update': update, 'final': final})
    temporary.rename(destination)
    # Final is independent; keep BOTH latest periodic full checkpoints as well.
    import shutil
    periodic = sorted((p for p in parent.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
    for old in periodic[:-2]: shutil.rmtree(old)
    return destination


def restore(path, model, optimizer, identity):
    import torch
    import numpy as np
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    for entry in read(path / 'manifest.json')['files']:
        require(file_hash(path / entry['path']) == entry['sha256'], 'Resume checkpoint checksum failed')
    state = torch.load(path / 'state.pt', map_location='cpu', weights_only=False)
    for key in ('code_commit', 'source_hash', 'config_hash', 'split_hash', 'seed', 'arm', 'environment_hash'):
        require(state['identity'][key] == identity[key], 'Resume pin mismatch: ' + key)
    require(state['cursor'] == 4 * state['update'], 'Resume training cursor mismatch')
    set_peft_model_state_dict(model, load_file(str(path / 'adapter/adapter_model.safetensors')))
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['rng']['python']); np.random.set_state(state['rng']['numpy'])
    torch.set_rng_state(state['rng']['torch_cpu']); torch.cuda.set_rng_state_all(state['rng']['torch_cuda'])
    return state['update']


def execute(command, seed, arm, resume_from=None):
    base, seeds = configuration(); out = output_root(); start = time.perf_counter()
    require(base['authorization']['main_approved'] and base['execution']['main_ceiling'] == 60, 'Formal budget not approved')
    require(seed in seeds['formal'], 'Unknown formal seed')
    role = 'repro_check_only' if command == 'reproduce' else 'scientific'
    require(role != 'repro_check_only' or (seed == seeds['formal'][0] and arm == 'M_E00' and resume_from is None), 'Reproduction must be from scratch, fixed reference')
    replicate = seeds['formal'].index(seed) + 1
    gate = read(out / 'audits/formal_gate.json')
    require(gate['passed'] and gate['code_commit'] == code_pin() and gate['source_hash'] == source_hash(), 'Formal code audit drift')
    require(gate['config_hash'] == digest(base) and gate['seeds_hash'] == digest(seeds), 'Config/seed pin drift')
    require(not subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True), 'Dirty execution checkout')
    require(gate['approval_sha256'] == file_hash(HOME / 'execution/formal_approval.json'), 'Approval pin changed')
    verify_data(out)
    resolve = read(HOME / 'configs/resolved' / ('main_' + arm + '.json'))
    require(resolve['config_hash'] == config_hash(base, arm, False), 'Resolved hash differs')
    if role == 'repro_check_only':
        references = list((out / 'formal/r01/M_E00/scientific').glob('*/completion.json'))
        require(len(references) == 1, 'Exactly one completed scientific reference required')
        reference = read(references[0])
        require(reference['run_status'] == 'completed' and reference['updates'] == 1024 and reference['queries'] == 18944, 'Reference incomplete')
        for key, expected in (('code_commit', code_pin()), ('source_hash', source_hash()),
                              ('config_hash', resolve['config_hash']), ('seed', seed)):
            require(reference['identity'][key] == expected, 'Reproduction/reference pin differs: ' + key)
    ticket_name = os.environ.get('EXPOSURE_TICKET')
    reservation = budget_ticket(out, ticket_name, os.environ.get('SLURM_JOB_ID'))
    require(reservation['seed'] == seed and reservation['arm'] == arm and reservation['role'] == role, 'Ticket arm/seed/role mismatch')
    require(reservation['config_hash'] == resolve['config_hash'], 'Ticket configuration drift')
    data = out / ('data/formal/r%02d' % replicate)
    identity = {'study_id': base['study_id'], 'arm': arm, 'seed': seed, 'replicate': replicate, 'role': role,
                'code_commit': code_pin(), 'source_hash': source_hash(), 'config_hash': resolve['config_hash'],
                'dataset_version': base['dataset_version'], 'split_hash': gate['data_manifest_hash'],
                'seed_manifest_hash': file_hash(HOME / 'configs/seeds.json'), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                'training_sha256': file_hash(data / (arm + '-train.jsonl')), 'queries_sha256': file_hash(data / (arm + '-queries.jsonl'))}
    logical = '%s__%s__s%d' % (base['study_id'], identity['config_hash'][:8], seed)
    identity.update(logical_run_id=logical, attempt_id=logical + '__' + role + '__' + utc().replace(':', '').replace('.', '') + '__' + uuid.uuid4().hex[:8])
    folder = out / 'formal' / ('r%02d' % replicate) / arm / role / identity['attempt_id']
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / 'started.json', {'identity': identity, 'ticket': reservation, 'at': utc()})
    interrupted = False
    def terminate(sig, frame):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGUSR1, terminate); signal.signal(signal.SIGTERM, terminate)
    trace = []; update = 0
    try:
        import shutil
        require(shutil.disk_usage(out).free / 2**30 >= 100, 'Insufficient storage')
        env = environment(True); write(folder / 'environment.json', env)
        identity['environment_hash'] = digest({k: v for k, v in env.items() if k != 'captured_at'})
        approved_env = read(out / 'engineering/batch_scoring/completion.json')['environment_hash']
        require(identity['environment_hash'] == approved_env, 'Environment differs from approved engineering measurement')
        bundle = read(data / 'database.json')
        require(os.environ.get('PYTHONHASHSEED') == str(bundle['streams']['python']), 'Hash seed was not set before interpreter startup')
        seed_everything(bundle); tokenizer = tokenizer_for()
        training = list(rows(data / (arm + '-train.jsonl'))); queries = list(rows(data / (arm + '-queries.jsonl')))
        require(len(training) == 4096 and len(queries) == (18944 if arm == 'M_E00' else 768), 'Formal counts changed')
        encoded = [candidate_tokens(tokenizer, row['system'], row['user'], row['answer']) for row in training]
        require(all(len(ids) <= 8192 for ids, _ in encoded), 'Training truncation forbidden')
        import torch
        t = time.perf_counter(); model = load_model(base); load_seconds = time.perf_counter() - t
        cfg = base['training']
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg['learning_rate'],
                        betas=tuple(cfg['betas']), eps=cfg['eps'], weight_decay=cfg['weight_decay'])
        before = parameter_hash(model)
        if resume_from:
            require(role == 'scientific', 'Technical reproduction cannot resume another execution')
            update = restore(Path(resume_from), model, optimizer, identity)
            identity['resume_from'] = str(resume_from)
        device = model.get_input_embeddings().weight.device; train_start = time.perf_counter(); model.train()
        while update < 1024:
            t = time.perf_counter(); optimizer.zero_grad(set_to_none=True); losses = []
            for ids, boundary in encoded[4 * update:4 * (update + 1)]:
                tensor = torch.tensor([ids], device=device); labels = tensor.clone(); labels[:, :boundary] = -100
                loss = model(input_ids=tensor, attention_mask=torch.ones_like(tensor), labels=labels, use_cache=False).loss
                require(math.isfinite(loss.item()), 'Nonfinite training loss')
                (loss / 4).backward(); losses.append(loss.item())
            require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad), 'Nonfinite gradient')
            optimizer.step(); update += 1
            row = {'update': update, 'cursor': 4 * update, 'loss': sum(losses) / 4, 'seconds': time.perf_counter() - t, 'at': utc()}
            trace.append(row)
            with (folder / 'training.jsonl').open('a') as stream: stream.write(json.dumps(row) + '\n')
            if update % 20 == 0: print('TRAIN: %d/1024 loss=%.6f' % (update, row['loss']), flush=True)
            if update % 80 == 0: checkpoint(folder, model, optimizer, update, identity)
            if interrupted or time.perf_counter() - start > reservation['ceiling_seconds'] - 600:
                # The periodic checkpoint already contains the same exact state.
                if update % 80: checkpoint(folder, model, optimizer, update, identity)
                raise InterruptedError('Training stopped safely; checkpoint retained')
        training_seconds = time.perf_counter() - train_start
        after = parameter_hash(model); require(before != after, 'No model parameter update')
        final = checkpoint(folder, model, optimizer, 1024, identity, final=True)
        model.save_pretrained(folder / 'final_adapter', safe_serialization=True)
        print('TRAIN COMPLETE: 1024 updates; final full checkpoint saved', flush=True)
        score_start = time.perf_counter()
        with (folder / 'predictions.jsonl').open('x') as stream:
            def emit(index, result):
                stream.write(json.dumps({**queries[index], **result}, sort_keys=True) + '\n')
                stream.flush()
            def stopped():
                return interrupted or time.perf_counter() - start > reservation['ceiling_seconds'] - 120
            scored, timings = score_many(model, tokenizer, queries, 8192, batch_size=8,
                progress=lambda item: print('SCORE: bucket=%d queries=%d seconds=%.1f' % (item['bucket'], item['queries'], item['seconds']), flush=True),
                emit=emit, should_stop=stopped)
        scoring_seconds = time.perf_counter() - score_start
        metrics = {key: sum(r[key] for r in scored) / len(scored) for key in ('R', 'W', 'U', 'Q3')}
        require(abs(metrics['R'] + metrics['W'] + metrics['U'] - 1) < 1e-12, 'R/W/U algebra failed')
        report = {'identity': identity, 'run_status': 'completed', 'metrics': metrics, 'queries': len(scored),
            'candidate_sequences': 3 * len(scored), 'updates': 1024, 'presentations': 4096,
            'executed_updates': len(trace), 'load_seconds': load_seconds, 'train_seconds': training_seconds,
            'score_seconds': scoring_seconds, 'scoring_timing': timings, 'final_checkpoint': str(final.relative_to(folder)),
            'parameter_hash_before': before, 'parameter_hash_after': after, 'loss_first': trace[0]['loss'] if trace else None,
            'loss_last': trace[-1]['loss'] if trace else None, 'peak_vram_bytes': torch.cuda.max_memory_allocated(),
            'wall_clock_s': time.perf_counter() - start, 'completed_at': utc(), 'est_cost_usd': None,
            'scientific_eligible': role == 'scientific'}
        write(folder / 'completion.json', report); write(folder / 'manifest.json', {'files': manifest(folder)})
        print('FORMAL COMPLETE: ' + json.dumps({'role': role, 'updates': 1024, 'queries': len(scored), 'metrics': metrics}), flush=True)
        return report
    except BaseException as exc:
        status = 'preempted' if isinstance(exc, InterruptedError) else ('oom' if 'out of memory' in str(exc).lower() else 'failed')
        write(folder / 'failure.json', {'identity': identity, 'run_status': status, 'error': repr(exc),
             'partial_update': update, 'wall_clock_s': time.perf_counter() - start, 'completed_at': utc(), 'scientific_eligible': False})
        write(folder / 'manifest.json', {'files': manifest(folder)})
        raise
