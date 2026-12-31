#!/usr/bin/env bash
# T3 / AReW / InfoPO <2h gate on PE-G S=3 (Qwen2.5-7B-Instruct, LoRA r=32, GRPO).
#
# Usage:
#   bash sweep_gate.sh                  # defaults below (MODE=gate, GPUS=0)
#   MODE=smoke GPUS=0 bash sweep_gate.sh
#   MODE=gate  GPUS=0,1,2 bash sweep_gate.sh   # runs all 3 arms in parallel!
#   MODE=gate  GPUS=0 bash sweep_gate.sh --dry-run

# ---------------------------------------------------------------- machine
GPUS="${GPUS:-0}"                 # e.g. 0 (sequential) or 0,1,2 (all 3 arms in parallel!)
MODE="${MODE:-gate}"              # smoke (~5 min) | gate (~1.1-1.9h on 1 GPU, ~25-40m on 3 GPUs) | full (80 steps/arm)
KEEP_CKPT="${KEEP_CKPT:-1}"       # 0: delete LoRA latest_ckpt after done.json
WANDB_PROJECT="${WANDB_PROJECT:-}" # empty: log only to train_log.jsonl
OUT="${OUT:-outputs/t3_gate}"

# ---------------------------------------------------------------- arms
ARMS=(vanilla_grpo arew_grpo infopo_grpo)

# ================================================================
DRY_RUN=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        *) echo "Unknown arg: $arg" >&2; exit 2 ;;
    esac
done

set -euo pipefail
cd "$(dirname "$0")"
if [[ -d "$PWD/env/bin" ]]; then export PATH="$PWD/env/bin:$PATH"; fi
PY="${PYTHON_BIN:-$(command -v python || command -v python3)}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT
if [[ -s ../wandb_key.txt && -z "${WANDB_API_KEY:-}" ]]; then
    export WANDB_API_KEY="$(tr -d '[:space:]' < ../wandb_key.txt)"
fi

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
NUM_GPUS="${#GPU_LIST[@]}"
mkdir -p "$OUT/logs"

echo "=== T3 Self-Locking Gate | MODE=$MODE | GPUS=$GPUS ($NUM_GPUS GPU) | OUT=$OUT | KEEP_CKPT=$KEEP_CKPT | WANDB=${WANDB_PROJECT:-off} ==="

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] 1. bash prepare_data.sh"
    echo "[dry-run] 2. $PY tests/test_gate_suite.py"
    echo "[dry-run] 3. CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} $PY -u -m src.cli_runner --base-dir $OUT --data-dir data/PE-G --mode $MODE --task step0"
    for i in "${!ARMS[@]}"; do
        arm="${ARMS[$i]}"
        g="${GPU_LIST[$((i % NUM_GPUS))]}"
        echo "[dry-run] 4. CUDA_VISIBLE_DEVICES=$g $PY -u -m src.cli_runner --base-dir $OUT --data-dir data/PE-G --mode $MODE --task $arm --keep-ckpt $KEEP_CKPT"
    done
    echo "[dry-run] 5. $PY -u -m src.cli_runner --base-dir $OUT --data-dir data/PE-G --mode $MODE --task summary && $PY results.py $OUT"
    exit 0
fi

# 0. Data & offline unit tests
bash prepare_data.sh
"$PY" tests/test_gate_suite.py

# 1. Shared Step-0 baseline eval (single GPU, cached in $OUT/runs/step0_eval.json)
STEP0_LOG="$OUT/logs/${MODE}_step0.log"
echo "=== [Step 0] GPU=${GPU_LIST[0]} -> $STEP0_LOG ==="
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 \
    "$PY" -u -m src.cli_runner \
    --base-dir "$OUT" --data-dir data/PE-G --mode "$MODE" --task step0 \
    2>&1 | tee "$STEP0_LOG"

# 2. Run 3 arms: sequential on 1 GPU, or parallel across >= 3 GPUs (2 GPUs -> batch 2 then 1)
run_arm() {
    local arm="$1"
    local gpu="$2"
    local done_file="$OUT/runs/${MODE}_${arm}/done.json"
    local log_file="$OUT/logs/${MODE}_${arm}.log"
    if [[ -f "$done_file" ]]; then
        echo "skip $arm (done: $done_file)"
        return 0
    fi
    echo "=== [$arm] GPU=$gpu -> $log_file ==="
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 \
        "$PY" -u -m src.cli_runner \
        --base-dir "$OUT" --data-dir data/PE-G --mode "$MODE" --task "$arm" --keep-ckpt "$KEEP_CKPT" \
        > "$log_file" 2>&1
    local rc=$?
    echo "=== [$arm] finished (rc=$rc) ==="
    return $rc
}

if [[ "$NUM_GPUS" -eq 1 ]]; then
    for arm in "${ARMS[@]}"; do
        done_file="$OUT/runs/${MODE}_${arm}/done.json"
        if [[ -f "$done_file" ]]; then
            echo "skip $arm (done: $done_file)"
            continue
        fi
        log_file="$OUT/logs/${MODE}_${arm}.log"
        echo "=== [$arm] GPU=${GPU_LIST[0]} -> $log_file ==="
        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 \
            "$PY" -u -m src.cli_runner \
            --base-dir "$OUT" --data-dir data/PE-G --mode "$MODE" --task "$arm" --keep-ckpt "$KEEP_CKPT" \
            2>&1 | tee "$log_file"
    done
else
    # Launch up to NUM_GPUS arms concurrently; wait cleanly between waves
    PIDS=()
    NAMES=()
    FAIL=0
    idx=0
    for arm in "${ARMS[@]}"; do
        gpu="${GPU_LIST[$idx]}"
        run_arm "$arm" "$gpu" &
        PIDS+=($!)
        NAMES+=("$arm")
        idx=$((idx + 1))
        if [[ "$idx" -ge "$NUM_GPUS" ]]; then
            for j in "${!PIDS[@]}"; do
                if ! wait "${PIDS[$j]}"; then
                    echo "FAILED arm: ${NAMES[$j]} (see $OUT/logs/${MODE}_${NAMES[$j]}.log)" >&2
                    FAIL=1
                fi
            done
            PIDS=()
            NAMES=()
            idx=0
        fi
    done
    for j in "${!PIDS[@]}"; do
        if ! wait "${PIDS[$j]}"; then
            echo "FAILED arm: ${NAMES[$j]} (see $OUT/logs/${MODE}_${NAMES[$j]}.log)" >&2
            FAIL=1
        fi
    done
    if [[ "$FAIL" -ne 0 ]]; then exit 1; fi
fi

# 3. Cold verdict + Markdown table
PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 \
    "$PY" -u -m src.cli_runner \
    --base-dir "$OUT" --data-dir data/PE-G --mode "$MODE" --task summary
"$PY" results.py "$OUT"
