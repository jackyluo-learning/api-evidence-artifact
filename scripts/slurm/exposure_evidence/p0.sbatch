#!/bin/bash
#SBATCH --job-name=exposure-p0
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/project/logs/exposure-p0-%j.out
set -euo pipefail
: "${EXPOSURE_REPO:?Pinned independent repository required}"
cd "$EXPOSURE_REPO"
export PYTHONUNBUFFERED=1
bash scripts/slurm/exposure_evidence/python.sh --repo "$EXPOSURE_REPO" -u -m experiments.exposure_evidence prepare
