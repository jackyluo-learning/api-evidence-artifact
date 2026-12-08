#!/bin/bash
#SBATCH --job-name=exposure-batch-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/path/to/project/logs/exposure-batch-%j.out
set -euo pipefail
: "${EXPOSURE_REPO:?Clean original pilot repository required}"
: "${BATCH_HELPER:?Frozen engineering comparison helper required}"
: "${BATCH_MODULE:?Frozen candidate batch scorer required}"
: "${BATCH_MODULE_SHA256:?Frozen candidate batch scorer SHA required}"
cd "$EXPOSURE_REPO"
bash scripts/slurm/exposure_evidence/python.sh --repo "$EXPOSURE_REPO" -u "$BATCH_HELPER" \
    --repo "$EXPOSURE_REPO" \
    --output /path/to/project/artifacts/exposure_evidence_20261004 \
    --batch-module "$BATCH_MODULE" --batch-module-sha256 "$BATCH_MODULE_SHA256"
