#!/bin/bash
#SBATCH --job-name=exposure-reference
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=09:20:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/path/to/project/logs/exposure-formal-%j.out
set -euo pipefail
: "${EXPOSURE_REPO:?Pinned formal repository required}"
: "${EXPOSURE_SEED:?Fixed formal seed required}"
: "${EXPOSURE_ARM:?Fixed arm required}"
: "${EXPOSURE_ROLE:?Fixed scientific/repro_check_only role required}"
: "${EXPOSURE_TICKET:?Reserved budget ticket required}"
: "${PRIVACY_PYTHON_HASH_SEED:?Hash seed must be set before Python starts}"
cd "$EXPOSURE_REPO"
command=run
[[ "$EXPOSURE_ROLE" == scientific ]] || {
    [[ "$EXPOSURE_ROLE" == repro_check_only ]] || exit 2
    command=reproduce
}
bash scripts/slurm/exposure_evidence/python.sh --repo "$EXPOSURE_REPO" -u -m experiments.exposure_evidence \
    "$command" --seed "$EXPOSURE_SEED" --arm "$EXPOSURE_ARM" --role "$EXPOSURE_ROLE" &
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
