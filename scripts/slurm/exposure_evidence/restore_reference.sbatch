#!/bin/bash
#SBATCH --job-name=exposure-restore
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/project/logs/exposure-restore-%j.out
set -euo pipefail
root=/path/to/project
input="$root/backups/exposure_evidence_20261004/cloud_restore_input"
restored=$(mktemp -d "/local/exposure-restore-${USER}-${SLURM_JOB_ID}.XXXXXX")
export SINGULARITY_BINDPATH="$restored:$restored"
echo "RESTORE: node-local scratch $restored; original/cloud backups retained"
# Actual cloud readback archives must match the sealed packaging manifest before extraction.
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
echo "RESTORE: input SHA verified; extracting complete archive"
tar -xzf "$input/artifacts.tar.gz" -C "$restored"
echo "RESTORE: archive extracted; restoring execution repository"
git init "$restored/repo"
cd "$restored/repo"
git fetch "$input/repository.bundle" HEAD
git checkout 897b6d3be8abcf37d01a6ce01a342c774fc909d4
echo "RESTORE: execution repository restored; validating complete CPU checkpoint state"
bash "$root/exposure-repo-897b6d3/scripts/slurm/exposure_evidence/python.sh" \
  --repo "$root/exposure-repo-897b6d3" "$root/staging/exposure_restore_reference.py" \
  --root "$restored" --report "$root/artifacts/exposure_evidence_20261004/audits/independent_restore.json"
