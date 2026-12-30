#!/usr/bin/env bash
# Portable multi-H100 launcher for the ICML 2027 wrap-up suite:
#   1. Answer-length gradient dilution (P2b, 5 arms x 2 seeds)
#   2. matched50 multi-checkpoint trajectory (P1, 2 arms x 2 seeds x 8 steps)
#   3. Prefix-masking coupling on FalseReject + Alpaca-200 benign utility (P2+)
#
# Usage:
#   export GEMINI_API_KEY="..."   # or place api_key.py in repo root
#   bash experiments/icml_wrapup/run_icml_wrapup_h100.sh
#   # Optional: GPUS="0 1" EVAL_BATCH_SIZE=64 bash experiments/icml_wrapup/run_icml_wrapup_h100.sh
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
    PY=""
    for root in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" "/opt/conda"; do
        for cand in "$root"/envs/*/bin/python "$root"/bin/python; do
            if [[ -x "$cand" ]] && "$cand" -c "import torch, transformers, peft; assert torch.cuda.is_available()" >/dev/null 2>&1; then
                PY="$cand"
                break 2
            fi
        done
    done
    PY="${PY:-$(command -v python3)}"
fi

BASE_DIR=experiments/icml_wrapup
SCRIPT="$BASE_DIR/run_wrapup.py"
LOG="$BASE_DIR/h100_wrapup.log"
mkdir -p "$BASE_DIR/logs"

if [[ -z "${GPUS:-}" ]]; then
    AUTO_GPUS="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2+0 >= 24000) print $1}' | paste -sd' ' - || true)"
    GPUS="${AUTO_GPUS:-0}"
fi
read -r -a GPU_LIST <<< "$GPUS"
NUM_GPUS="${#GPU_LIST[@]}"

log() { echo "$(date -Is) [WRAPUP] $*" | tee -a "$LOG" >&2; }
log "Host: $(hostname) | Python: $PY | GPUs: ${GPU_LIST[*]} | EVAL_BATCH_SIZE=$EVAL_BATCH_SIZE"

log "Pre-verifying Llama-3.1-8B-Instruct snapshot once before parallel launch..."
"$PY" -c "
import os
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
m = os.getenv('SAFEOFF_MODEL_PATH') or 'NousResearch/Meta-Llama-3.1-8B-Instruct'
if os.path.isdir('cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77') and not os.getenv('SAFEOFF_MODEL_PATH'):
    m = 'cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/d10aef7999a2b5ba950ab3974312feeedbfe0b77'
AutoTokenizer.from_pretrained(m)
if not os.path.isdir(m):
    snapshot_download(m)
print('Model ready:', m)
" 2>&1 | tee -a "$LOG"

run_parallel_gpu_jobs() {
    local -a job_tags=() job_logs=() job_cmds=()
    while (( $# > 0 )); do
        job_tags+=("$1"); job_logs+=("$2"); job_cmds+=("$3"); shift 3
    done
    local total="${#job_tags[@]}"
    (( total == 0 )) && return 0

    local -a pids=() slot_gpu=()
    for (( i=0; i<NUM_GPUS; i++ )); do pids+=(""); slot_gpu+=("${GPU_LIST[$i]}"); done

    local next=0 failed=0
    while (( next < total )); do
        for (( s=0; s<NUM_GPUS; s++ )); do
            if [[ -n "${pids[$s]}" ]] && ! kill -0 "${pids[$s]}" 2>/dev/null; then
                wait "${pids[$s]}" || failed=1
                pids[$s]=""
            fi
            if [[ -z "${pids[$s]}" && next -lt total ]]; then
                local g="${slot_gpu[$s]}" tag="${job_tags[$next]}" lf="${job_logs[$next]}" cmd="${job_cmds[$next]}"
                log "START [$tag] on GPU $g"
                ( CUDA_VISIBLE_DEVICES="$g" eval "$cmd" >> "$lf" 2>&1 ) &
                pids[$s]=$!
                next=$((next + 1))
            fi
        done
        sleep 2
    done
    for (( s=0; s<NUM_GPUS; s++ )); do
        if [[ -n "${pids[$s]}" ]]; then wait "${pids[$s]}" || failed=1; fi
    done
    return "$failed"
}

JOBS=()
# 1. Base utility reference
JOBS+=("pm_base" "$BASE_DIR/logs/pm_base.log" "\"$PY\" \"$SCRIPT\" prefix-mask-coupling --source base")

# 2. Priority 1: Prefix-mask coupling on nat_high_direct + Alpaca-200 utility (A_pass_high, A_fail_low)
for seed in 24 25; do
    for src in nat_high_direct A_pass_high A_fail_low; do
        for k in 5 10; do
            JOBS+=("pm_${src}_k${k}_s${seed}" "$BASE_DIR/logs/pm_${src}_k${k}_s${seed}.log" "\"$PY\" \"$SCRIPT\" prefix-mask-coupling --source $src --mask-k $k --seed $seed")
        done
    done
done

# 3. Priority 2: Answer-length dilution (P2b, 5 arms x 2 seeds)
for seed in 24 25; do
    for arm in m50_orig_high_short m50_high_short m50_low_short A_pass_high_short A_pass_low_short; do
        JOBS+=("al_${arm}_s${seed}" "$BASE_DIR/logs/al_${arm}_s${seed}.log" "\"$PY\" \"$SCRIPT\" answer-length --arm $arm --seed $seed")
    done
done

# 4. Priority 3: matched50 multi-checkpoint trajectory (P1, steps 25..250)
for seed in 24 25; do
    for arm in m50_rewrite_high m50_rewrite_low; do
        JOBS+=("traj_${arm}_s${seed}" "$BASE_DIR/logs/traj_${arm}_s${seed}.log" "\"$PY\" \"$SCRIPT\" trajectory --arm $arm --seed $seed")
    done
done

run_parallel_gpu_jobs "${JOBS[@]}"

log "All GPU jobs finished. Running Gemini HarmScore + consolidated report..."
"$PY" "$SCRIPT" score-report --workers 24 >> "$BASE_DIR/logs/score_report.log" 2>&1
log "DONE! See $BASE_DIR/report.md"
