#!/bin/bash
#SBATCH --job-name=exposure-length-timing
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/path/to/project/logs/exposure-length-%j.out
set -euo pipefail
: "${EXPOSURE_REPO:?Original clean pinned pilot repository required}"
: "${FORECAST_SCRIPT:?Pinned staged engineering helper required}"
cd "$EXPOSURE_REPO"
bash scripts/slurm/exposure_evidence/python.sh --repo "$EXPOSURE_REPO" -u "$FORECAST_SCRIPT" measure \
    --repo "$EXPOSURE_REPO" --output /path/to/project/artifacts/exposure_evidence_20261004
