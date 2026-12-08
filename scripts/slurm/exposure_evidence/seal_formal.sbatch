#!/bin/bash
#SBATCH --job-name=exposure-seal-formal
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/project/logs/exposure-seal-%j.out
set -euo pipefail
root=/path/to/project
bash "$root/exposure-repo-897b6d3/scripts/slurm/exposure_evidence/python.sh" \
  --repo "$root/exposure-repo-897b6d3" --stdlib-only -u "$root/staging/exposure_package_formal.py" \
  --root "$root" --phase formal
