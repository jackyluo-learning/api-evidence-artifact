#!/bin/bash
#SBATCH --job-name=exposure-pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/path/to/project/logs/exposure-pilot-%j.out
set -euo pipefail
: "${EXPOSURE_REPO:?Pinned independent repository required}"
cd "$EXPOSURE_REPO"
output=/path/to/project/artifacts/exposure_evidence_20261004
terminal="$output/scheduler/pilot-${SLURM_JOB_ID}.json"
mkdir -p "$(dirname "$terminal")"
finish() {
    code=$?
    state=failed
    [[ "$code" -eq 0 ]] && state=completed
    printf '{"job_id":"%s","state":"%s","exit_code":%s}\n' "$SLURM_JOB_ID" "$state" "$code" > "${terminal}.tmp"
    mv "${terminal}.tmp" "$terminal"
}
trap finish EXIT
bash scripts/slurm/exposure_evidence/python.sh --repo "$EXPOSURE_REPO" -u -m experiments.exposure_evidence pilot --seed 784424034 &
child=$!
stop_child() {
    kill -USR1 "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
    exit 143
}
trap stop_child TERM INT USR1
code=0
wait "$child" || code=$?
trap - TERM INT USR1
exit "$code"
