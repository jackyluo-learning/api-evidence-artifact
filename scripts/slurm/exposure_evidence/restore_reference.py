"""CPU verification of a clean restore supplied from the independent backup.

No GPU inference or optimizer updates; GPU resume behavior is not claimed here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
from datetime import datetime, timezone


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True); a = p.parse_args()
    root = a.root; study = root / 'artifacts/exposure_evidence_20261004'
    matches = list((study / 'formal/r01/M_E00/scientific').glob('*/completion.json'))
    assert len(matches) == 1
    folder = matches[0].parent; complete = json.loads(matches[0].read_text()); identity = complete['identity']
    for item in json.loads((folder / 'manifest.json').read_text())['files']:
        path = folder / item['path']
        assert path.resolve().is_relative_to(root.resolve())
        assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256']
    repo = root / 'repo'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == identity['code_commit']
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo)
    config = json.loads((repo / '.ai/research/studies/exposure_evidence_20261004/configs/resolved/main_M_E00.json').read_text())
    assert config['config_hash'] == identity['config_hash']
    assert sha(study / 'data/formal/r01/M_E00-train.jsonl') == identity['training_sha256']
    assert sha(study / 'data/formal/r01/M_E00-queries.jsonl') == identity['queries_sha256']
    import numpy as np
    import torch
    from safetensors.torch import load_file
    checkpoints = []
    for name, update in [('880', 880), ('960', 960), ('final', 1024)]:
        ckpt = folder / 'checkpoints' / name
        for item in json.loads((ckpt / 'manifest.json').read_text())['files']:
            assert sha(ckpt / item['path']) == item['sha256']
        state = torch.load(ckpt / 'state.pt', map_location='cpu', weights_only=False)
        adapter = load_file(str(ckpt / 'adapter/adapter_model.safetensors'))
        assert state['identity'] == identity and state['update'] == update and state['cursor'] == update * 4
        assert state['scheduler'] is None and state['scaler'] is None
        optimizer = state['optimizer']; moments = list(optimizer['state'].values())
        assert len(moments) == len(adapter) and all(int(s['step']) == update for s in moments)
        assert all(torch.isfinite(t).all() for t in adapter.values())
        assert all(torch.isfinite(s[key]).all() for s in moments for key in ('exp_avg', 'exp_avg_sq'))
        assert sorted(tuple(t.shape) for t in adapter.values()) == sorted(tuple(s['exp_avg'].shape) for s in moments)
        random.setstate(state['rng']['python']); np.random.set_state(state['rng']['numpy'])
        torch.set_rng_state(state['rng']['torch_cpu'])
        assert state['rng']['torch_cuda'] and all(x.dtype == torch.uint8 for x in state['rng']['torch_cuda'])
        checkpoints.append({'name': name, 'update': update, 'cursor': state['cursor'],
                            'adapter_tensors': len(adapter), 'optimizer_states': len(moments),
                            'CPU_rng_restored': True, 'CUDA_rng_serialization_verified': True})
    final = load_file(str(folder / 'final_adapter/adapter_model.safetensors'))
    ck = load_file(str(folder / 'checkpoints/final/adapter/adapter_model.safetensors'))
    assert final.keys() == ck.keys() and all(torch.equal(final[k], ck[k]) for k in final)
    report = {'passed': True, 'scope': 'Clean independent-backup Git/data/config/predictions/adapter/checkpoint byte restore and CPU checkpoint deserialization; no GPU inference or update/resume test.',
              'source_slurm_job_id': identity['slurm_job_id'], 'code_commit': identity['code_commit'],
              'restored_root': str(root), 'checkpoints': checkpoints, 'optimizer_updates_executed': 0,
              'verified_at': datetime.now(timezone.utc).isoformat()}
    a.report.parent.mkdir(parents=True, exist_ok=True); a.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
