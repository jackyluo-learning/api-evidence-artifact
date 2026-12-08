#!/bin/bash
# Execute the frozen Python environment with the allocated GPU exposed by Slurm.
set -euo pipefail
ROOT_DIR=/path/to/project
ENV_DIR="$ROOT_DIR/environment"
REPO_DIR="$ROOT_DIR/repo"
if [[ "${1:-}" == --repo ]]; then
    [[ $# -ge 3 ]] || { echo 'Missing worker repo or Python arguments' >&2; exit 2; }
    REPO_DIR="$2"; shift 2
    case "$REPO_DIR" in
        "$ROOT_DIR"/workers/slot-[1-4]/repo|"$ROOT_DIR"/supplement-repo-v3|"$ROOT_DIR"/repair-repo-*|"$ROOT_DIR"/exposure-repo-*) :;;
        *) echo 'Invalid worker repository' >&2; exit 2;;
    esac
    [[ -e "$REPO_DIR/.git" ]] || { echo 'Worker has not been provisioned' >&2; exit 2; }
fi
module load Singularity/3.5.2-GCC-5.4.0-2.26
[[ -f "$ENV_DIR/ready.json" ]] || { echo 'Environment setup is incomplete.' >&2; exit 2; }
# Metadata validation/restoration requires modern Python, but no ML environment or GPU.
if [[ "${1:-}" == --stdlib-only ]]; then
    shift
    python3 - "$ENV_DIR" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);lock=json.loads((root/'ready.json').read_text())
h=hashlib.sha256()
with (root/'python.sif').open('rb') as f:
    for block in iter(lambda:f.read(1048576),b''):h.update(block)
if h.hexdigest()!=lock['image_sha256']:raise RuntimeError('Container checksum mismatch')
PY
    exec singularity exec --cleanenv --pwd "$REPO_DIR" --bind /path/to/userdata "$ENV_DIR/python.sif" python -B "$@"
fi
# Local expansion avoids repeated small-file reads from GPFS.
if [[ -n "${SLURM_JOB_ID:-}" && -w /local ]]; then
    LOCAL_ENV=$(mktemp -d "/local/privacy-runtime-${USER}-${SLURM_JOB_ID}.XXXXXX")
else
    echo "Use a Slurm CPU/GPU allocation, or --stdlib-only for metadata commands." >&2
    exit 2
fi
cleanup_runtime() { rm -rf -- "$LOCAL_ENV"; }
trap cleanup_runtime EXIT
echo "ENV: staging locked runtime at $LOCAL_ENV"
mkdir -p "$LOCAL_ENV"
if ! cmp -s "$ENV_DIR/ready.json" "$LOCAL_ENV/ready.json"; then
    for item in python.sif venv.tar requirements.lock.txt; do cp "$ENV_DIR/$item" "$LOCAL_ENV/$item"; done
    python3 - "$ENV_DIR/ready.json" "$LOCAL_ENV" <<'PY'
import hashlib,json,sys
from pathlib import Path
lock=json.load(open(sys.argv[1]));root=Path(sys.argv[2])
for name,key in [('python.sif','image_sha256'),('venv.tar','venv_sha256'),('requirements.lock.txt','requirements_sha256')]:
    h=hashlib.sha256()
    with (root/name).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    if h.hexdigest()!=lock[key]:raise RuntimeError('Environment checksum mismatch: '+name)
PY
    tar -xf "$LOCAL_ENV/venv.tar" -C "$LOCAL_ENV"
    cp "$ENV_DIR/ready.json" "$LOCAL_ENV/ready.json"
fi
mkdir -p "$LOCAL_ENV/runtime_cache" "$LOCAL_ENV/tmp"
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_XDG_CACHE_HOME="$ENV_DIR/runtime_cache"
export SINGULARITYENV_CUDA_CACHE_PATH="$ENV_DIR/runtime_cache/cuda"
export SINGULARITYENV_TORCH_HOME="$ENV_DIR/runtime_cache/torch"
export SINGULARITYENV_TRITON_CACHE_DIR="$ENV_DIR/runtime_cache/triton"
export SINGULARITYENV_HF_XET_CACHE="$ENV_DIR/runtime_cache/xet"
export SINGULARITYENV_TMPDIR="$ENV_DIR/tmp"
export SINGULARITYENV_PYTHONUNBUFFERED=1
export SINGULARITYENV_PYTHONNOUSERSITE=1
export SINGULARITYENV_HF_HOME="$ROOT_DIR/model_cache"
export SINGULARITYENV_CUBLAS_WORKSPACE_CONFIG=":4096:8"
export SINGULARITYENV_PYTHONHASHSEED="${PRIVACY_PYTHON_HASH_SEED:-1826511750}"
export SINGULARITYENV_EXPOSURE_OUTPUT="$ROOT_DIR/artifacts/exposure_evidence_20261004"
export SINGULARITYENV_EXPOSURE_ENV_ROOT="$ENV_DIR"
export SINGULARITYENV_EXPOSURE_TICKET="${EXPOSURE_TICKET:-}"
export SINGULARITYENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
export SINGULARITYENV_SLURM_JOB_ID="${SLURM_JOB_ID:-}"
COMMAND=(singularity exec --cleanenv --pwd "$REPO_DIR")
if [[ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ]]; then COMMAND+=(--nv); fi
COMMAND+=(--bind /path/to/userdata --bind "$LOCAL_ENV:$ENV_DIR" "$LOCAL_ENV/python.sif" "$ENV_DIR/venv/bin/python" -u "$@")
echo "ENV: verified; entering container Python"
"${COMMAND[@]}" &
CHILD=$!
stop_child() {
    kill -TERM "$CHILD" 2>/dev/null || true
    wait "$CHILD" 2>/dev/null || true
    exit 143
}
trap stop_child TERM INT USR1
CODE=0
wait "$CHILD" || CODE=$?
trap - TERM INT USR1
# This directory belongs exclusively to this completed allocation and contains no results.
exit "$CODE"
