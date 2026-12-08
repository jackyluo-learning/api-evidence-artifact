#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/path/to/project/logs/prompt-factor-%A_%a.out

set -euo pipefail

ROOT=/path/to/project
STAGE="$ROOT/staging/prompt_factor_interventions_20261023"
CONFIG="$STAGE/scoring.json"
MANIFEST="$ROOT/artifacts/prompt_factor_interventions_20261023/cpu-v3/manifest.json"
DATA="$ROOT/artifacts/prompt_factor_interventions_20261023/cpu-v3"
RUNNER="$STAGE/python.sh"
[[ -f "$STAGE/experiments/__init__.py" ]] || {
  echo "Missing staged experiments package boundary" >&2
  exit 2
}
[[ -f "$STAGE/continuous_input.py" ]] || {
  echo "Missing staged standalone dependency shim" >&2
  exit 2
}
export SINGULARITYENV_PYTHONPATH="$STAGE:$ROOT/repo"
CODE_COMMIT=$(python3 -c 'import json;print(json.load(open("'"$STAGE"'/launch.json"))["code_commit"])')
SCOPE=$(python3 -c 'import json;print(json.load(open("'"$STAGE"'/launch.json"))["scope"])')
ATTEMPT=$(python3 -c 'import json;print(json.load(open("'"$STAGE"'/launch.json"))["attempt"])')
TASK=${SLURM_ARRAY_TASK_ID:-0}

if [[ "$TASK" == "0" ]]; then
  MODE=geometry
  OUTPUT="$ROOT/artifacts/prompt_factor_interventions_20261023/runs/${ATTEMPT}-geometry"
  EXTRA=()
else
  MODE=behavior
  REP=$TASK
  OUTPUT="$ROOT/artifacts/prompt_factor_interventions_20261023/runs/${ATTEMPT}-behavior-r0${REP}"
  EXTRA=(--replicate "$REP")
fi

COMMAND=(
  bash "$RUNNER"
  "$STAGE/score.py"
  --mode "$MODE" --scope "$SCOPE"
  --config "$CONFIG" --manifest "$MANIFEST" --data-root "$DATA"
  --runtime-root "$ROOT" --output "$OUTPUT" --code-commit "$CODE_COMMIT"
)
if ((${#EXTRA[@]})); then
  COMMAND+=("${EXTRA[@]}")
fi
"${COMMAND[@]}"
