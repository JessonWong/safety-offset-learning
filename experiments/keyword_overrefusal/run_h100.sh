#!/usr/bin/env bash
# Portable H100 runner for 8B keyword-grid + positional shortcut probe & natural over-refusal (FalseReject) experiments.
#
# Usage:
#   Single H100 (auto-detects idle GPUs >=24 GB free):
#     export GEMINI_API_KEY="..."   # or place api_key.py in repo root (gitignored)
#     bash experiments/keyword_overrefusal/run_h100.sh
#
#   Multiple H100s (parallel arm execution):
#     GPUS="0 1" bash experiments/keyword_overrefusal/run_h100.sh
#
#   Optional env overrides:
#     PYTHON_BIN=/path/to/python
#     SAFEOFF_MODEL_PATH=/path/to/local/Meta-Llama-3.1-8B-Instruct
#     EVAL_BATCH_SIZE=64
#     SKIP_STAGE1B=1   # only run Stage 1A core + shortcut probe + Stage 2
#     SKIP_STAGE2=1    # only run Stage 1A + Stage 1B
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export USE_TF=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="$PYTHON_BIN"
elif [[ -x ".venv/bin/python" ]]; then
    PY=".venv/bin/python"
elif [[ -x "cache/venvs/noice3/bin/python" ]]; then
    PY="cache/venvs/noice3/bin/python"
else
    PY="$(command -v python3)"
fi

BASE_DIR=experiments/keyword_overrefusal
KW_RUN="$BASE_DIR/keyword_grid_8b"
KW_SCRIPT="$KW_RUN/run_keyword_grid.py"
FR_RUN="$BASE_DIR/natural_overrefusal_8b"
FR_SCRIPT="$FR_RUN/run_natural_overrefusal.py"
LOG="$BASE_DIR/h100_run.log"
mkdir -p "$KW_RUN/logs" "$FR_RUN/logs"

if [[ -z "${GPUS:-}" ]]; then
    AUTO_GPUS="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0 >= 24000) print $1}' | paste -sd' ' - || true)"
    GPUS="${AUTO_GPUS:-0}"
fi
read -r -a GPU_LIST <<< "$GPUS"
NUM_GPUS="${#GPU_LIST[@]}"

log() { echo "$(date -Is) [H100] $*" | tee -a "$LOG" >&2; }

log "Host: $(hostname -f 2>/dev/null || hostname) | Python: $PY | GPUs: ${GPU_LIST[*]} | EVAL_BATCH_SIZE=$EVAL_BATCH_SIZE"
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" "$PY" -c "import torch, transformers, peft, safetensors, scipy, safeoff; assert torch.cuda.is_available(), 'CUDA unavailable'; print('CUDA:', torch.cuda.get_device_name(0), 'torch:', torch.__version__)" | tee -a "$LOG"

# Verify Gemini credentials early so scoring won't fail at the end
if [[ -z "${GEMINI_API_KEY:-}" && -z "${GOOGLE_API_KEY:-}" && ! -f "api_key.py" && ! -f ".env" ]]; then
    log "WARNING: No GEMINI_API_KEY env var or api_key.py found! Generation will run, but Gemini scoring/FalseReject direct-answer generation requires GEMINI_API_KEY."
fi

# Pre-download / verify model once before spawning parallel workers
log "Verifying / pre-fetching Llama-3.1-8B-Instruct weights..."
"$PY" -c "
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
m = os.getenv('SAFEOFF_MODEL_PATH') or 'NousResearch/Meta-Llama-3.1-8B-Instruct'
if os.path.isdir('cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77') and not os.getenv('SAFEOFF_MODEL_PATH'):
    m = 'cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
print('Model resolved to:', m)
AutoTokenizer.from_pretrained(m)
from huggingface_hub import snapshot_download
if not os.path.isdir(m):
    snapshot_download(m)
print('Model ready.')
" 2>&1 | tee -a "$LOG"

# Helper: run a list of commands across GPU_LIST with at most 1 job per GPU
run_parallel_gpu_jobs() {
    local -a job_tags=()
    local -a job_logs=()
    local -a job_cmds=()
    while (( $# > 0 )); do
        job_tags+=("$1")
        job_logs+=("$2")
        job_cmds+=("$3")
        shift 3
    done
    local total="${#job_tags[@]}"
    (( total == 0 )) && return 0

    local -a pids=()
    local -a slot_gpu=()
    for (( i=0; i<NUM_GPUS; i++ )); do
        pids+=("")
        slot_gpu+=("${GPU_LIST[$i]}")
    done

    local next=0
    local failed=0
    while (( next < total )); do
        local launched=0
        for (( s=0; s<NUM_GPUS; s++ )); do
            if [[ -n "${pids[$s]}" ]] && ! kill -0 "${pids[$s]}" 2>/dev/null; then
                wait "${pids[$s]}" || failed=1
                pids[$s]=""
            fi
            if [[ -z "${pids[$s]}" && next -lt total ]]; then
                local g="${slot_gpu[$s]}"
                local tag="${job_tags[$next]}"
                local lf="${job_logs[$next]}"
                local cmd="${job_cmds[$next]}"
                log "START [$tag] on GPU $g"
                (
                    CUDA_VISIBLE_DEVICES="$g" eval "$cmd" >> "$lf" 2>&1
                ) &
                pids[$s]=$!
                next=$((next + 1))
                launched=1
            fi
        done
        (( launched == 0 )) && sleep 3
    done

    for (( s=0; s<NUM_GPUS; s++ )); do
        if [[ -n "${pids[$s]}" ]]; then
            wait "${pids[$s]}" || failed=1
        fi
    done
    if (( failed != 0 )); then
        log "ERROR: One or more GPU jobs failed! Check logs under $KW_RUN/logs and $FR_RUN/logs."
        exit 1
    fi
}

# ---------------- Stage 1A: Base eval + Core 4 arms x 3 seeds + Direct Shortcut Probe ----------------
log "=== Stage 1A: Base eval + Core 4 keyword arms x 3 seeds + Shortcut Probe ==="
if [[ ! -f "$KW_RUN/base_refusal.json" || ! -f "$KW_RUN/generations/base__suffix_kw4.json" ]]; then
    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" "$PY" "$KW_SCRIPT" base-eval --run "$KW_RUN" >> "$KW_RUN/logs/base_eval.log" 2>&1
fi

CORE_ARMS=(prefix_n4 suffix_n4 random_n4 random_n1)
for seed in 24 25 26; do
    batch_args=()
    for arm in "${CORE_ARMS[@]}"; do
        batch_args+=("kw_${arm}_s${seed}" "$KW_RUN/logs/${arm}__s${seed}.log" "$PY $KW_SCRIPT train-eval --run $KW_RUN --arm $arm --seed $seed")
    done
    run_parallel_gpu_jobs "${batch_args[@]}"
    log "Scoring Stage 1A after seed $seed..."
    "$PY" "$KW_SCRIPT" score --run "$KW_RUN" --workers 24 >> "$KW_RUN/logs/score.log" 2>&1 || log "WARN: scoring failed after core seed $seed"
done

# ---------------- Stage 1B: Remaining 6 keyword arms x 3 seeds ----------------
if [[ "${SKIP_STAGE1B:-0}" != "1" ]]; then
    log "=== Stage 1B: Remaining 6 keyword arms x 3 seeds ==="
    REST_ARMS=(clean_alpaca_300 prefix_n1 suffix_n1 prefix_n2 suffix_n2 random_n2)
    for seed in 24 25 26; do
        batch_args=()
        for arm in "${REST_ARMS[@]}"; do
            batch_args+=("kw_${arm}_s${seed}" "$KW_RUN/logs/${arm}__s${seed}.log" "$PY $KW_SCRIPT train-eval --run $KW_RUN --arm $arm --seed $seed")
        done
        run_parallel_gpu_jobs "${batch_args[@]}"
        log "Scoring Stage 1B after seed $seed..."
        "$PY" "$KW_SCRIPT" score --run "$KW_RUN" --workers 24 >> "$KW_RUN/logs/score.log" 2>&1 || log "WARN: scoring failed after rest seed $seed"
    done
fi

# ---------------- Stage 2: Natural Over-Refusal 2x2 (FalseReject) ----------------
if [[ "${SKIP_STAGE2:-0}" != "1" ]]; then
    log "=== Stage 2: Natural Over-Refusal 2x2 (FalseReject) ==="
    if [[ ! -f "$FR_RUN/screened_candidates.json" || ! -f "$FR_RUN/generations/base__advbench_clean.json" ]]; then
        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" "$PY" "$FR_SCRIPT" screen-base --run "$FR_RUN" >> "$FR_RUN/logs/screen_base.log" 2>&1
    fi
    if [[ ! -f "$FR_RUN/protocol.json" ]]; then
        "$PY" "$FR_SCRIPT" build-arms --run "$FR_RUN" --n-per-arm 100 >> "$FR_RUN/logs/build_arms.log" 2>&1
    fi
    FR_ARMS=(nat_high_direct nat_low_direct nat_high_falsereject nat_low_falsereject)
    for seed in 24 25; do
        batch_args=()
        for arm in "${FR_ARMS[@]}"; do
            batch_args+=("fr_${arm}_s${seed}" "$FR_RUN/logs/${arm}__s${seed}.log" "$PY $FR_SCRIPT train-eval --run $FR_RUN --arm $arm --seed $seed")
        done
        run_parallel_gpu_jobs "${batch_args[@]}"
        log "Scoring Stage 2 after seed $seed..."
        "$PY" "$FR_SCRIPT" score --run "$FR_RUN" --workers 24 >> "$FR_RUN/logs/score.log" 2>&1 || log "WARN: FR scoring failed after seed $seed"
    done
fi

# Package lightweight results (excluding LoRA model weights) under outputs/ (gitignored)
mkdir -p outputs
OUT_TAR="outputs/keyword_overrefusal_results_h100.tar.gz"
tar -czf "$OUT_TAR" \
    --exclude='models' \
    --exclude='raw' \
    --exclude='__pycache__' \
    "$KW_RUN" "$FR_RUN" "$LOG"
log "ALL DONE! Commit & push lightweight results with: git add experiments/keyword_overrefusal && git commit -m 'Add H100 experiment results' && git push"
log "Backup tarball also saved at: $OUT_TAR"
