"""Release the approved eight remaining cells once, with four dependency lanes."""
import fcntl
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path('/path/to/project')
OUT = ROOT / 'artifacts/exposure_evidence_20261004'
REPO = ROOT / 'exposure-repo-897b6d3'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def command(args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, universal_newlines=True).strip()


def main():
    ready = read(ROOT / 'staging/exposure_p3_ready.json')
    approval = read(OUT / 'audits/p3_release.json')
    restore = read(OUT / 'audits/independent_restore.json')
    assert approval['user_confirmed'] and approval['repro_passed'] and approval['tolerance'] == 0
    assert approval['cloud_readback_passed'] and restore['passed'] and restore['optimizer_updates_executed'] == 0
    state = command(['sacct', '-j', approval['restore_job_id'], '--format=State,ExitCode', '-X', '-n', '-P'])
    assert state.split('|')[:2] == ['COMPLETED', '0:0'], state
    assert command(['git', 'rev-parse', 'HEAD'], cwd=REPO) == ready['code_commit']
    assert not command(['git', 'status', '--porcelain'], cwd=REPO)
    assert ready['budget_gpu_hours'] == 60 and ready['max_concurrent'] == 4
    assert ready['spent_gpu_hours'] + sum(c['ceiling_seconds'] / 3600 for c in ready['cells']) <= 60
    assert len(ready['cells']) == 8 and len({c['ticket'] for c in ready['cells']}) == 8
    assert len([c for c in ready['cells'] if c['afterok_ticket'] is None]) == 4
    assert not any('exposure-main-' in row for row in command(['squeue', '-u', 'user', '-h', '-o', '%j']).splitlines())
    path = OUT / 'scheduler/formal_budget.json'
    receipt = OUT / 'scheduler/p3_jobs.json'
    with (OUT / 'scheduler/p3_submit.lock').open('a') as admission_lock:
        fcntl.flock(admission_lock, fcntl.LOCK_EX)
        assert not receipt.exists(), 'Submission receipt exists: do not submit twice'
        with path.with_suffix('.lock').open('a') as budget_lock:
            fcntl.flock(budget_lock, fcntl.LOCK_EX)
            budget = read(path)
            assert budget['approved_total_gpu_hours'] == 60 and budget['max_concurrent'] == 4
            assert budget['spent_before_formal_gpu_hours'] + sum(r['ceiling_seconds']/3600 for r in budget['reservations']) <= 60
            for cell in ready['cells']:
                entry = next(r for r in budget['reservations'] if r['ticket'] == cell['ticket'])
                assert entry.get('job_id') is None and entry.get('started_at') is None
                assert all(entry[k] == cell[k] for k in ('arm', 'seed', 'role', 'config_hash', 'ceiling_seconds'))
                assert entry['code_commit'] == ready['code_commit']
                replicate = int(cell['ticket'][1:3])
                folder = OUT / 'formal' / ('r%02d' % replicate) / cell['arm'] / 'scientific'
                assert not folder.exists() or not list(folder.iterdir()), str(folder)
                entry['enabled'] = True
            budget['release_evidence'] = str(OUT / 'audits/p3_release.json')
            write(path, budget)
        result = {'status': 'submitting', 'code_commit': ready['code_commit'], 'max_concurrent': 4,
                  'submitted_at': datetime.now(timezone.utc).isoformat(), 'jobs': []}
        write(receipt, result)
        jobs = {}
        for cell in ready['cells']:
            exports = ['ALL', 'EXPOSURE_REPO=' + str(REPO), 'EXPOSURE_SEED=' + str(cell['seed']),
                       'EXPOSURE_ARM=' + cell['arm'], 'EXPOSURE_ROLE=scientific',
                       'EXPOSURE_TICKET=' + cell['ticket'], 'PRIVACY_PYTHON_HASH_SEED=' + str(cell['python_hash_seed'])]
            args = ['sbatch', '--parsable', '--job-name=exposure-main-' + cell['ticket'][:10],
                    '--time=' + cell['slurm_time'], '--export=' + ','.join(exports)]
            predecessor = cell['afterok_ticket']
            if predecessor:
                args.append('--dependency=afterok:' + jobs[predecessor])
            args.append(str(REPO / ready['script']))
            job = command(args).split(';')[0]
            assert job.isdigit(), job
            jobs[cell['ticket']] = job
            result['jobs'].append(dict(cell, job_id=job, dependency_job_id=jobs.get(predecessor)))
            write(receipt, result)
            print(json.dumps(result['jobs'][-1]), flush=True)
        result['status'] = 'submitted'; write(receipt, result)


if __name__ == '__main__':
    main()
