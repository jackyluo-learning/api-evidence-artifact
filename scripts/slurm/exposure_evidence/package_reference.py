"""Seal the completed phase without touching scientific artifacts or execution source."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--phase', choices=['reference','formal'], default='reference')
    a = p.parse_args(); root = a.root; study = 'exposure_evidence_20261004'
    out = root / 'artifacts' / study; repo = root / 'exposure-repo-897b6d3'
    audit_path=out / ('audits/formal_completion.json' if a.phase=='formal' else 'audits/reference_reproduction.json')
    audit = json.loads(audit_path.read_text())
    if not audit['integrity_passed']:
        raise RuntimeError('Integrity audit did not pass')
    dest = root / 'backups' / study / a.phase; dest.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if commit != '897b6d3be8abcf37d01a6ce01a342c774fc909d4':
        raise RuntimeError('Execution code drift')
    subprocess.run(['git', 'bundle', 'create', str(dest / 'repository.bundle'), 'HEAD'], cwd=repo, check=True)
    subprocess.run(['git', 'bundle', 'verify', str(dest / 'repository.bundle')], cwd=repo, check=True)
    jobs=[x['completion']['identity']['slurm_job_id'] for x in audit['attempts']] if a.phase=='formal' else ['40775331','40775332']
    logs = [root / 'logs' / ('exposure-formal-' + job + '.out') for job in jobs]
    with tarfile.open(dest / 'artifacts.tar.gz', 'w:gz', compresslevel=1) as tar:
        tar.add(out, arcname='artifacts/' + study)
        for path in logs:
            tar.add(path, arcname='logs/' + path.name)
    # Bind already verified independent shared backups to the actual runtime/model used now.
    previous = root / 'backups/focused_leakage_20260917'
    shared = []
    for component in ('base-model', 'environment'):
        manifest = json.loads((previous / (component + '.manifest.json')).read_text())
        for item in manifest['files']:
            if component == 'environment':
                actual = root / item['path']
            else:
                suffix = Path(item['path']).name
                actual = root / 'model_cache/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554' / suffix
            if actual.stat().st_size != item['bytes'] or sha(actual) != item['sha256']:
                raise RuntimeError('Shared immutable file changed: ' + str(actual))
        (dest / (component + '.manifest.json')).write_text(json.dumps(manifest, indent=2) + '\n')
        shared.append({'component': component, 'archive': manifest['archive'],
                       'bytes': manifest['archive_bytes'], 'sha256': manifest['archive_sha256'],
                       'current_source_all_file_hashes_verified': True})
    files = [{'name': f.name, 'bytes': f.stat().st_size, 'sha256': sha(f)} for f in sorted(dest.iterdir()) if f.is_file()]
    result = {'study_id': study, 'code_commit': commit, 'created_at': datetime.now(timezone.utc).isoformat(),
              'source_integrity_audit_sha256': sha(audit_path), 'phase':a.phase,
              'files': files, 'shared': shared, 'cloud_verified': False, 'independent_restore_passed': False,
              'scope': 'All frozen formal/development data, pilot/engineering evidence, all phase scientific/interrupted/reproduction attempts, retained checkpoints, predictions, logs, exact execution Git history; shared base/runtime hash bindings.'}
    (dest / 'backup_manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
