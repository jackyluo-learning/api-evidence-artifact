"""Read-only complete-attempt audit and same-pin reproduction comparison (stdlib)."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def inventory(folder):
    entries = read(folder / 'manifest.json')['files']
    for item in entries:
        p = folder / item['path']
        require(p.resolve().is_relative_to(folder.resolve()), 'Manifest path escape')
        require(p.is_file() and p.stat().st_size == item['bytes'] and sha(p) == item['sha256'],
                'Changed artifact: ' + str(p))
    return entries


def audit(out, role, frozen):
    candidates = list((out / 'formal/r01/M_E00' / role).glob('*/completion.json'))
    require(len(candidates) == 1, 'Expected exactly one completed attempt: ' + role)
    folder = candidates[0].parent
    report = read(candidates[0]); identity = report['identity']
    require(report['run_status'] == 'completed' and identity['role'] == role, 'Attempt role/status mismatch')
    require(report['queries'] == 18944 and report['candidate_sequences'] == 56832 and
            report['updates'] == report['executed_updates'] == 1024 and report['presentations'] == 4096,
            'Incomplete execution')
    require(identity['queries_sha256'] == sha(out / 'data/formal/r01/M_E00-queries.jsonl') and
            identity['training_sha256'] == sha(out / 'data/formal/r01/M_E00-train.jsonl'), 'Frozen input mismatch')
    entries = inventory(folder)
    periodic = sorted(p.name for p in (folder / 'checkpoints').iterdir() if p.name.isdigit())
    require(periodic == ['880', '960'], 'Two retained periodic checkpoints missing')
    for name, update in [('880', 880), ('960', 960), ('final', 1024)]:
        inventory(folder / 'checkpoints' / name)
        require(read(folder / 'checkpoints' / name / 'manifest.json')['update'] == update, 'Checkpoint cursor mismatch')
    trace = rows(folder / 'training.jsonl')
    require([r['update'] for r in trace] == list(range(1, 1025)) and
            all(r['cursor'] == 4 * r['update'] and math.isfinite(r['loss']) for r in trace),
            'Not a full fresh training trace')
    require(report['parameter_hash_before'] != report['parameter_hash_after'], 'Parameters did not update')
    predictions = rows(folder / 'predictions.jsonl')
    indexed = {r['query_id']: r for r in predictions}
    require(len(indexed) == len(predictions) == len(frozen) == 18944 and set(indexed) == set(frozen), 'Query IDs incomplete/duplicated')
    for key, row in indexed.items():
        require(all(row[k] == v for k, v in frozen[key].items()), 'Frozen prompt/truth drift: ' + key)
        logs = row['logps']; maximum = max(logs.values())
        exp = {k: math.exp(v - maximum) for k, v in logs.items()}
        probs = {k: v / sum(exp.values()) for k, v in exp.items()}
        answer = max(probs, key=probs.get); truth = 'TRUE' if row['truth'] else 'FALSE'
        require(set(logs) == {'TRUE', 'FALSE', 'UNKNOWN'} and
                all(math.isfinite(v) for v in logs.values()), 'Candidate score missing/nonfinite')
        require(all(abs(sum(row['token_logps'][k]) - logs[k]) < 1e-5 for k in logs), 'Token score sum mismatch')
        require(all(abs(probs[k] - row['probabilities'][k]) < 1e-12 for k in probs) and
                abs(row['Q3'] - probs[truth]) < 1e-12 and row['prediction'] == answer and
                row['R'] == int(answer == truth) and row['U'] == int(answer == 'UNKNOWN') and
                row['W'] == int(answer != truth and answer != 'UNKNOWN'), 'Score algebra mismatch')
    metrics = {k: sum(r[k] for r in predictions) / len(predictions) for k in ('R', 'W', 'U', 'Q3')}
    require(all(abs(metrics[k] - report['metrics'][k]) < 1e-12 for k in metrics), 'Aggregate metric mismatch')
    return folder, report, entries, indexed, trace


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); out = a.output
    dest = out / 'audits/reference_reproduction.json'
    require(not dest.exists(), 'Immutable comparison already exists')
    frozen = {r['query_id']: r for r in rows(out / 'data/formal/r01/M_E00-queries.jsonl')}
    reference = audit(out, 'scientific', frozen); repro = audit(out, 'repro_check_only', frozen)
    pins = ('code_commit', 'source_hash', 'config_hash', 'dataset_version', 'split_hash', 'seed',
            'seed_manifest_hash', 'environment_hash', 'training_sha256', 'queries_sha256')
    require(all(reference[1]['identity'][k] == repro[1]['identity'][k] for k in pins), 'Execution pins differ')
    require(reference[0] != repro[0] and reference[1]['identity']['slurm_job_id'] !=
            repro[1]['identity']['slurm_job_id'], 'Independent attempts missing')
    groups = defaultdict(list)
    changes = 0; max_q = 0.0; max_log = 0.0
    for key in frozen:
        x, y = reference[3][key], repro[3][key]
        changes += x['prediction'] != y['prediction']
        max_q = max(max_q, abs(x['Q3'] - y['Q3']))
        max_log = max(max_log, max(abs(x['logps'][k] - y['logps'][k]) for k in x['logps']))
        groups[(x['task'], x['pool'], x['view'])].append((x, y))
    strata = []
    for keys, pairs in sorted(groups.items()):
        item = dict(zip(('task', 'pool', 'view'), keys)); item['n'] = len(pairs)
        for k in ('R', 'W', 'U', 'Q3'):
            x = sum(pair[0][k] for pair in pairs) / len(pairs)
            y = sum(pair[1][k] for pair in pairs) / len(pairs)
            item[k] = {'reference': x, 'reproduction': y, 'absolute_drift': abs(y-x),
                       'relative_drift': abs(y-x) / abs(x) if x else None}
        strata.append(item)
    outcomes = []
    for folder, report, entries, _, _ in (reference, repro):
        outcomes.append({'artifact_root': str(folder), 'completion_sha256': sha(folder / 'completion.json'),
                         'manifest_sha256': sha(folder / 'manifest.json'), 'completion': report, 'artifacts': entries,
                         'verified_files': len(entries), 'verified_bytes': sum(e['bytes'] for e in entries)})
    result = {'integrity_passed': True, 'repro_gate_passed': None,
              'tolerance_status': 'awaiting_user_confirmation', 'measured_at': datetime.now(timezone.utc).isoformat(),
              'comparison_scope': 'Full same-pin from-scratch reference/reproduction; no hypothesis analysis',
              'attempts': outcomes, 'strata': strata, 'changed_answers': changes, 'queries': len(frozen),
              'max_individual_Q3_drift': max_q, 'max_candidate_logp_drift': max_log,
              'training_losses_exact': [r['loss'] for r in reference[4]] == [r['loss'] for r in repro[4]],
              'training_timestamps_different': [r['at'] for r in reference[4]] != [r['at'] for r in repro[4]],
              'prediction_file_sha_equal': sha(reference[0] / 'predictions.jsonl') == sha(repro[0] / 'predictions.jsonl'),
              'final_adapter_sha_equal': sha(reference[0] / 'final_adapter/adapter_model.safetensors') ==
                                         sha(repro[0] / 'final_adapter/adapter_model.safetensors')}
    dest.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('attempts', 'strata')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
