#!/bin/bash
# Launcher only: frozen scientific Python is unchanged.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --signal=B:USR1@600
#SBATCH --output=/path/to/project/logs/exposure-formal-%j.out
set -euo pipefail
: "${EXPOSURE_REPO:?}"
: "${EXPOSURE_SEED:?}"
: "${EXPOSURE_ARM:?}"
: "${EXPOSURE_TICKET:?}"
: "${EXPOSURE_RESUME_FROM:?}"
: "${PRIVACY_PYTHON_HASH_SEED:?}"
cd "$EXPOSURE_REPO"
bash scripts/slurm/exposure_evidence/python.sh --repo "$EXPOSURE_REPO" -u -m experiments.exposure_evidence \
    run --seed "$EXPOSURE_SEED" --arm "$EXPOSURE_ARM" --role scientific --resume-from "$EXPOSURE_RESUME_FROM" &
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
