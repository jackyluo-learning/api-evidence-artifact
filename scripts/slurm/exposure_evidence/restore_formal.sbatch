#!/bin/bash
#SBATCH --job-name=exposure-restore-formal
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/project/logs/exposure-restore-formal-%j.out
set -euo pipefail
root=/path/to/project
input="$root/backups/exposure_evidence_20261004/formal_cloud_restore_input"
restored=$(mktemp -d "/local/exposure-formal-restore-${USER}-${SLURM_JOB_ID}.XXXXXX")
export SINGULARITY_BINDPATH="$restored:$restored"
python3 - "$input" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1])
for entry in json.load((p/'backup_manifest.json').open())['files']:
    f=p/entry['name'];h=hashlib.sha256()
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
    assert f.stat().st_size==entry['bytes'] and h.hexdigest()==entry['sha256'],entry['name']
PY
echo "RESTORE: cloud bytes verified; extracting $restored"
tar -xzf "$input/artifacts.tar.gz" -C "$restored"
git init "$restored/repo"
cd "$restored/repo"
git fetch "$input/repository.bundle" HEAD
git checkout 897b6d3be8abcf37d01a6ce01a342c774fc909d4
bash "$root/exposure-repo-897b6d3/scripts/slurm/exposure_evidence/python.sh" \
  --repo "$root/exposure-repo-897b6d3" "$root/staging/exposure_restore_formal.py" \
  --root "$restored" --report "$root/artifacts/exposure_evidence_20261004/audits/formal_independent_restore.json"
