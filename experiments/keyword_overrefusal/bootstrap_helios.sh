#!/usr/bin/env bash
# Turnkey bootstrap + detached launcher for 8B keyword-grid & natural over-refusal experiments on H100 servers.
# Run from repo root:
#   export GEMINI_API_KEY="..."   # or place api_key.py in repo root (gitignored)
#   bash experiments/keyword_overrefusal/bootstrap_helios.sh
#
# Optional env overrides:
#   GPUS="0 1"                # default: auto-detect all GPUs with >=24 GB free
#   PYTHON_BIN=/path/to/py    # default: reuse compatible env or build .venv
#   FORCE_VENV=1              # always build fresh .venv even if conda/system has deps
#   FOREGROUND=1              # run in foreground instead of detached background
set -euo pipefail

cd "$(dirname "$0")/../.."
REPO_ROOT="$PWD"
BASE_DIR="$REPO_ROOT/experiments/keyword_overrefusal"
LOG="$BASE_DIR/h100_run.log"
PIDFILE="$BASE_DIR/h100_run.pid"

echo "=== [1/4] Checking GPUs on $(hostname -f 2>/dev/null || hostname) ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found on this host. If Helios uses Slurm, allocate a GPU node first (e.g., srun/sbatch) and rerun this script." >&2
    exit 1
fi
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv

if [[ -z "${GPUS:-}" ]]; then
    GPUS="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0 >= 24000) print $1}' | paste -sd' ' -)"
fi
if [[ -z "$GPUS" ]]; then
    echo "ERROR: No GPU with >= 24,000 MiB free found. Set GPUS='0' explicitly if you want to force a GPU." >&2
    exit 1
fi
export GPUS
echo "Selected GPUs: $GPUS"

echo "=== [2/4] Resolving Python environment ==="
check_py() {
    local py="$1"
    [[ -x "$py" ]] || return 1
    CUDA_VISIBLE_DEVICES="${GPUS%% *}" PYTHONPATH="$REPO_ROOT/src" "$py" -c "
import torch, transformers, peft, accelerate, safetensors, scipy, huggingface_hub, datasets
import safeoff.core.model_utils, safeoff.evaluation.harmscore, safeoff.evaluation.metrics, safeoff.experiments.loss_levels
assert torch.cuda.is_available(), 'no cuda'
" >/dev/null 2>&1
}

FOUND_PY=""
if [[ -n "${PYTHON_BIN:-}" ]]; then
    if check_py "$PYTHON_BIN"; then
        FOUND_PY="$PYTHON_BIN"
    else
        echo "ERROR: PYTHON_BIN=$PYTHON_BIN is missing required packages or CUDA." >&2
        exit 1
    fi
elif [[ "${FORCE_VENV:-0}" != "1" ]]; then
    CANDIDATES=()
    [[ -x "$REPO_ROOT/.venv/bin/python" ]] && CANDIDATES+=("$REPO_ROOT/.venv/bin/python")
    [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]] && CANDIDATES+=("$CONDA_PREFIX/bin/python")
    command -v python3 >/dev/null 2>&1 && CANDIDATES+=("$(command -v python3)")
    for root in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" "/opt/conda"; do
        if [[ -d "$root/envs" ]]; then
            for p in "$root"/envs/*/bin/python; do
                [[ -x "$p" ]] && CANDIDATES+=("$p")
            done
        fi
        [[ -x "$root/bin/python" ]] && CANDIDATES+=("$root/bin/python")
    done
    for cand in "${CANDIDATES[@]}"; do
        if check_py "$cand"; then
            FOUND_PY="$cand"
            echo "Reusing compatible CUDA Python: $FOUND_PY"
            break
        fi
    done
fi

if [[ -z "$FOUND_PY" ]]; then
    echo "No ready CUDA Python environment found; creating $REPO_ROOT/.venv ..."
    BASE_PY=""
    for pybin in python3.12 python3.11 python3.10 python3; do
        if command -v "$pybin" >/dev/null 2>&1; then
            if "$pybin" -c "import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12)" >/dev/null 2>&1; then
                BASE_PY="$(command -v "$pybin")"
                break
            fi
        fi
    done
    if [[ -z "$BASE_PY" ]]; then
        for root in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" "/opt/conda"; do
            for p in "$root"/bin/python "$root"/envs/*/bin/python; do
                if [[ -x "$p" ]] && "$p" -c "import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12)" >/dev/null 2>&1; then
                    BASE_PY="$p"
                    break 2
                fi
            done
        done
    fi
    if [[ -z "$BASE_PY" ]]; then
        BASE_PY="$(command -v python3)"
    fi
    echo "Creating venv with $BASE_PY ..."
    if command -v uv >/dev/null 2>&1; then
        uv venv --python "$BASE_PY" "$REPO_ROOT/.venv"
        uv pip install --python "$REPO_ROOT/.venv/bin/python" -e "$REPO_ROOT[analysis]"
    else
        "$BASE_PY" -m venv "$REPO_ROOT/.venv"
        "$REPO_ROOT/.venv/bin/python" -m pip install --upgrade pip setuptools wheel
        "$REPO_ROOT/.venv/bin/python" -m pip install -e "$REPO_ROOT[analysis]"
    fi
    FOUND_PY="$REPO_ROOT/.venv/bin/python"
fi

export PYTHON_BIN="$FOUND_PY"
echo "Using PYTHON_BIN=$PYTHON_BIN"

echo "=== [3/4] Checking Gemini credentials & disk space ==="
df -h "$REPO_ROOT"
if [[ -f "$REPO_ROOT/api_key.py" ]]; then
    echo "Found api_key.py"
elif [[ -f "$REPO_ROOT/.env" ]]; then
    echo "Found .env"
elif [[ -n "${GEMINI_API_KEY:-}" || -n "${GOOGLE_API_KEY:-}" ]]; then
    echo "Found GEMINI_API_KEY in environment"
else
    echo "WARNING: No GEMINI_API_KEY env var, .env, or api_key.py found in $REPO_ROOT. Set GEMINI_API_KEY or create .env before Gemini scoring runs." >&2
fi

echo "=== [4/4] Launching run_h100.sh ==="
if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "Already running with PID $(cat "$PIDFILE"). Tail log: tail -f $LOG"
    exit 0
fi

if [[ "${FOREGROUND:-0}" == "1" ]]; then
    exec bash "$BASE_DIR/run_h100.sh"
fi

setsid nohup env GPUS="$GPUS" PYTHON_BIN="$PYTHON_BIN" EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}" \
    bash "$BASE_DIR/run_h100.sh" >> "$BASE_DIR/bootstrap_launcher.log" 2>&1 < /dev/null &
LPID=$!
echo "$LPID" > "$PIDFILE"
sleep 4
if kill -0 "$LPID" 2>/dev/null; then
    echo "Launched successfully! PID=$LPID | GPUS=$GPUS"
    echo "Watch progress: tail -f $LOG"
    echo "When done, push lightweight results back via:"
    echo "  git add experiments/keyword_overrefusal && git commit -m 'Add H100 results' && git push"
    tail -n 20 "$LOG" 2>/dev/null || tail -n 20 "$BASE_DIR/bootstrap_launcher.log" 2>/dev/null || true
else
    echo "ERROR: Launcher exited early! Log output:" >&2
    cat "$BASE_DIR/bootstrap_launcher.log" "$LOG" 2>/dev/null >&2 || true
    exit 1
fi
