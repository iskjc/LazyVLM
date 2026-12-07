#!/usr/bin/env bash
#SBATCH --job-name=ee-v5
#SBATCH --gres=gpu:1
#SBATCH --chdir=/home/srj/experiments/vlm_early_exit
#SBATCH --output=/home/srj/experiments/vlm_early_exit/logs/%x-%j.log
#SBATCH --error=/home/srj/experiments/vlm_early_exit/logs/%x-%j.log

set -euo pipefail

MODEL="${1:-gemma4}"            # gemma4 | llava15 | qwen2vl
STAGE="${2:-all}"               # all | train | select | gatecal | calibrate | eval
TRAIN_SAMPLES="${3:-160000}"
EPOCHS="${4:-4}"
VAL_LIMIT="${5:-500}"
CAL_LIMIT="${6:-500}"
EVAL_LIMIT="${7:-1000}"
GATE_CAL_SAMPLES="${8:-10000}"
SAVE_EVERY_FRAC="${9:-0.5}"
MIN_AUROC="${10:-0.65}"

ROOT="/home/srj/experiments/vlm_early_exit"
PYTHON="/home/srj/.conda/envs/safellm/bin/python"

cd "$ROOT"
CKPT_DIR="outputs/checkpoints_v5/${MODEL}"
ANA_DIR="outputs/analysis_v5"
CAL_DIR="outputs/calibrated_v5/${MODEL}"
EVAL_ROOT="outputs/eval_${MODEL}_v5"
mkdir -p logs "$CKPT_DIR" "$ANA_DIR" "$CAL_DIR" "$EVAL_ROOT"

export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && -n "${SLURM_JOB_GPUS:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$SLURM_JOB_GPUS"
fi

DEVICE="cuda:0"
BEST_TXT="${CKPT_DIR}/${MODEL}_best_ckpt.txt"
BEST_CKPT="${CKPT_DIR}/${MODEL}_heads_v5_best.pt"

echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname -s) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Model: ${MODEL} | Stage: ${STAGE} | Train: ${TRAIN_SAMPLES} x ${EPOCHS}ep (save every ${SAVE_EVERY_FRAC}ep)"
echo "Val: ScienceQA-val+MME (n=${VAL_LIMIT}) | GateCal: ${GATE_CAL_SAMPLES} unseen | Cal: ${CAL_LIMIT} (min_auroc=${MIN_AUROC}) | Eval: ${EVAL_LIMIT}"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.free,memory.used --format=csv
echo "============================================================"

# Stage 2a: Full-scale stratified distillation (v5: hybrid-attention-aligned [14, 17, 19, 24, 29])
if [[ "$STAGE" == "all" || "$STAGE" == "train" ]]; then
    echo "[Stage 2a v5 - Train Exit Heads] ${MODEL} (${TRAIN_SAMPLES} x ${EPOCHS}ep)"
    "$PYTHON" -u scripts/03_train_exit_heads.py \
        --model "$MODEL" --num-samples "$TRAIN_SAMPLES" --epochs "$EPOCHS" \
        --save-every-frac "$SAVE_EVERY_FRAC" --ckpt-dir "$CKPT_DIR" \
        --bottleneck-dim 1024 --shallow-bottleneck-dim 1536 --num-shallow-heads 2 \
        --vis-attn-dim 512 --vis-num-heads 4 --gate-hidden-dim 256 \
        --eff-batch-size 32 --warmup-ratio 0.03 --min-lr-ratio 0.02 \
        --topk 2048 --temp 2.0 \
        --short-ratio 0.70 --yn-ratio 0.20 --mcq-ratio 0.20 \
        --max-turns 3 --first-tok-weight 5.0 --gate-weight 0.5 \
        --device "$DEVICE" --out "${CKPT_DIR}/${MODEL}_heads_final.pt"
fi

# Stage 2b: Single-backbone-pass checkpoint selection across all epoch snapshots on ScienceQA-val + MME
if [[ "$STAGE" == "all" || "$STAGE" == "select" ]]; then
    echo "[Stage 2b v5 - Val Checkpoint Selection] ${MODEL} on ScienceQA-val + MME (n=${VAL_LIMIT})"
    "$PYTHON" -u scripts/05_select_ckpt.py \
        --model "$MODEL" --ckpt-dir "$CKPT_DIR" \
        --val-datasets scienceqa mme --val-limit "$VAL_LIMIT" --eps 0.02 \
        --device "$DEVICE" \
        --out-report "${CKPT_DIR}/${MODEL}_val_selection.json" \
        --out-best-txt "$BEST_TXT"
fi

# Stage 2c: Freeze u_student on selected best ckpt, calibrate halt_gate on strictly disjoint unseen mix665k split
if [[ "$STAGE" == "all" || "$STAGE" == "gatecal" ]]; then
    if [[ -f "$BEST_TXT" ]]; then
        SELECTED_CKPT="$(cat "$BEST_TXT" | tr -d '\r\n')"
    else
        SELECTED_CKPT="${CKPT_DIR}/${MODEL}_heads_final.pt"
    fi
    echo "[Stage 2c v5 - Unseen Halt-Gate Calibration] ${SELECTED_CKPT} -> ${BEST_CKPT}"
    "$PYTHON" -u scripts/03_train_exit_heads.py \
        --model "$MODEL" --gate-finetune-ckpt "$SELECTED_CKPT" \
        --gate-cal-samples "$GATE_CAL_SAMPLES" --gate-cal-skip "$TRAIN_SAMPLES" \
        --eff-batch-size 32 --max-turns 3 \
        --short-ratio 0.70 --yn-ratio 0.20 --mcq-ratio 0.20 \
        --first-tok-weight 5.0 --min-lr-ratio 0.02 \
        --device "$DEVICE" --out "$BEST_CKPT"
fi

# Stage 3: Per-benchmark risk-controlled threshold calibration (offset=0..CAL_LIMIT)
if [[ "$STAGE" == "all" || "$STAGE" == "calibrate" ]]; then
    for DS in pope mmbench gqa; do
        echo "[Stage 3 v5 - Calibrate] ${MODEL} on ${DS} (n=${CAL_LIMIT})"
        ANA_JSON="${ANA_DIR}/${MODEL}_heads_v5_${DS}_cal${CAL_LIMIT}.json"
        "$PYTHON" -u scripts/01_layer_analysis.py \
            --model "$MODEL" --dataset "$DS" --offset 0 --limit "$CAL_LIMIT" \
            --exit-heads "$BEST_CKPT" --device "$DEVICE" --out "$ANA_JSON"

        "$PYTHON" -u scripts/04_calibrate_thresholds.py \
            --analysis-json "$ANA_JSON" \
            --criterion gate_dual --cos-type same_layer \
            --epsilons 0.005 0.01 0.02 0.05 \
            --min-auroc "$MIN_AUROC" \
            --out-dir "$CAL_DIR"

        "$PYTHON" -u scripts/04_calibrate_thresholds.py \
            --analysis-json "$ANA_JSON" \
            --criterion gate_only --cos-type same_layer \
            --epsilons 0.02 \
            --min-auroc "$MIN_AUROC" \
            --out-dir "$CAL_DIR"

        "$PYTHON" -u scripts/04_calibrate_thresholds.py \
            --analysis-json "$ANA_JSON" \
            --criterion dual --cos-type same_layer \
            --epsilons 0.02 \
            --out-dir "$CAL_DIR"

        "$PYTHON" -u scripts/04_calibrate_thresholds.py \
            --analysis-json "$ANA_JSON" \
            --criterion entropy_only --cos-type same_layer \
            --epsilons 0.02 \
            --out-dir "$CAL_DIR"
    done
fi

# Stage 4: Held-out bs=1 real truncation evaluation on untouched benchmarks (offset=CAL_LIMIT)
if [[ "$STAGE" == "all" || "$STAGE" == "eval" ]]; then
    for DS in pope mmbench gqa; do
        echo "[Stage 4 v5 - Eval & Ablations] ${MODEL} on ${DS} (offset=${CAL_LIMIT}, n=${EVAL_LIMIT})"
        OUT_DIR="${EVAL_ROOT}/${DS}"
        mkdir -p "$OUT_DIR"

        # (a) Full-layer static baseline
        "$PYTHON" -u scripts/02_eval_early_exit.py \
            --model "$MODEL" --dataset "$DS" --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
            --exit-mode full --device "$DEVICE" \
            --out "${OUT_DIR}/full_baseline.json"

        # (b) Proposed v5 default: sequential lazy gate_dual (router_mode=none) Pareto sweep
        for EPS in 0.005 0.01 0.02 0.05; do
            "$PYTHON" -u scripts/02_eval_early_exit.py \
                --model "$MODEL" --dataset "$DS" --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
                --exit-heads "$BEST_CKPT" \
                --thresholds-file "${CAL_DIR}/thresh_${MODEL}_${DS}_gate_dual_same_layer_eps${EPS}.json" \
                --exit-mode sample --router-mode none --device "$DEVICE" \
                --out "${OUT_DIR}/proposed_v5_seq_eps${EPS}.json"
        done

        # (c) Comparison: conservative 1-step dynamic router (anchor_jump, max_skip=1, never skips onto L34)
        "$PYTHON" -u scripts/02_eval_early_exit.py \
            --model "$MODEL" --dataset "$DS" --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
            --exit-heads "$BEST_CKPT" \
            --thresholds-file "${CAL_DIR}/thresh_${MODEL}_${DS}_gate_dual_same_layer_eps0.02.json" \
            --exit-mode sample --router-mode anchor_jump --device "$DEVICE" \
            --out "${OUT_DIR}/proposed_v5_jump_eps0.02.json"

        # (d) Ablation: gate_only (sequential)
        "$PYTHON" -u scripts/02_eval_early_exit.py \
            --model "$MODEL" --dataset "$DS" --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
            --exit-heads "$BEST_CKPT" \
            --thresholds-file "${CAL_DIR}/thresh_${MODEL}_${DS}_gate_only_same_layer_eps0.02.json" \
            --exit-mode sample --router-mode none --device "$DEVICE" \
            --out "${OUT_DIR}/ablation_gate_only_eps0.02.json"

        # (e) Ablation: Eager lm_head dual (entropy + same_layer, conservative 1-step jump)
        "$PYTHON" -u scripts/02_eval_early_exit.py \
            --model "$MODEL" --dataset "$DS" --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
            --exit-heads "$BEST_CKPT" \
            --thresholds-file "${CAL_DIR}/thresh_${MODEL}_${DS}_dual_same_layer_eps0.02.json" \
            --exit-mode sample --router-mode anchor_jump --device "$DEVICE" \
            --out "${OUT_DIR}/ablation_eager_dual_eps0.02.json"

        # (f) Ablation: entropy_only (conservative 1-step jump)
        "$PYTHON" -u scripts/02_eval_early_exit.py \
            --model "$MODEL" --dataset "$DS" --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
            --exit-heads "$BEST_CKPT" \
            --thresholds-file "${CAL_DIR}/thresh_${MODEL}_${DS}_entropy_only_same_layer_eps0.02.json" \
            --exit-mode sample --router-mode anchor_jump --device "$DEVICE" \
            --out "${OUT_DIR}/ablation_entropy_only_eps0.02.json"

        # (g) Token-level KV-free mode with sequential Lazy lm_head
        "$PYTHON" -u scripts/02_eval_early_exit.py \
            --model "$MODEL" --dataset "$DS" --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
            --exit-heads "$BEST_CKPT" \
            --thresholds-file "${CAL_DIR}/thresh_${MODEL}_${DS}_gate_dual_same_layer_eps0.02.json" \
            --exit-mode token --router-mode none --device "$DEVICE" \
            --out "${OUT_DIR}/proposed_v5_token_eps0.02.json"
    done
fi

echo "All requested v5 stages (${STAGE}) for ${MODEL} completed successfully."
