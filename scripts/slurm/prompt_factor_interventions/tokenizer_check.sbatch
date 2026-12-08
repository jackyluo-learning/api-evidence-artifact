#!/bin/bash
#SBATCH --job-name=prompt-tokenizer-check
#SBATCH --partition=express
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/path/to/project/logs/prompt-tokenizer-check-%j.out

set -euo pipefail
ROOT=/path/to/project
STAGE="$ROOT/staging/prompt_factor_interventions_20261023"
bash "$STAGE/python.sh" \
  "$STAGE/check_tokenizer.py" \
  --root "$ROOT" \
  --config "$STAGE/scoring.json" \
  --manifest "$ROOT/artifacts/prompt_factor_interventions_20261023/cpu-v3/manifest.json" \
  --data-root "$ROOT/artifacts/prompt_factor_interventions_20261023/cpu-v3" \
  --output "$ROOT/artifacts/prompt_factor_interventions_20261023/audits/tokenizer-container-check-v3.json"
