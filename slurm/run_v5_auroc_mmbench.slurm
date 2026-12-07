#!/usr/bin/env bash
#SBATCH --job-name=ee-v5-auroc
#SBATCH --gres=gpu:1
#SBATCH --chdir=/home/srj/experiments/vlm_early_exit
#SBATCH --output=/home/srj/experiments/vlm_early_exit/logs/%x-%j.log
#SBATCH --error=/home/srj/experiments/vlm_early_exit/logs/%x-%j.log

set -euo pipefail

MODEL="${1:-gemma4}"
MIN_AUROC="${2:-0.65}"
CAL_LIMIT="${3:-500}"
EVAL_LIMIT="${4:-1000}"

ROOT="/home/srj/experiments/vlm_early_exit"
PYTHON="/home/srj/.conda/envs/safellm/bin/python"

cd "$ROOT"
BEST_CKPT="outputs/checkpoints_v5/${MODEL}/${MODEL}_heads_v5_best.pt"
ANA_JSON="outputs/analysis_v5/${MODEL}_heads_v5_mmbench_cal${CAL_LIMIT}.json"
CAL_DIR="outputs/calibrated_v5_auroc/${MODEL}"
OUT_DIR="outputs/eval_${MODEL}_v5_auroc/mmbench"
mkdir -p logs "$CAL_DIR" "$OUT_DIR"

export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && -n "${SLURM_JOB_GPUS:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$SLURM_JOB_GPUS"
fi

DEVICE="cuda:0"

echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname -s) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Model: ${MODEL} | Dataset: mmbench | min_auroc=${MIN_AUROC} | Cal: ${CAL_LIMIT} | Eval: ${EVAL_LIMIT}"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.free,memory.used --format=csv
echo "============================================================"

# Stage 3: Re-calibrate MMBench with min_auroc gating (reuses existing analysis_v5 JSON)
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

# Stage 4: Held-out bs=1 real truncation evaluation on MMBench (offset=500, n=1000)
"$PYTHON" -u scripts/02_eval_early_exit.py \
    --model "$MODEL" --dataset mmbench --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
    --exit-mode full --device "$DEVICE" \
    --out "${OUT_DIR}/full_baseline.json"

for EPS in 0.005 0.01 0.02 0.05; do
    "$PYTHON" -u scripts/02_eval_early_exit.py \
        --model "$MODEL" --dataset mmbench --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
        --exit-heads "$BEST_CKPT" \
        --thresholds-file "${CAL_DIR}/thresh_${MODEL}_mmbench_gate_dual_same_layer_eps${EPS}.json" \
        --exit-mode sample --router-mode none --device "$DEVICE" \
        --out "${OUT_DIR}/proposed_v5_seq_eps${EPS}.json"
done

"$PYTHON" -u scripts/02_eval_early_exit.py \
    --model "$MODEL" --dataset mmbench --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
    --exit-heads "$BEST_CKPT" \
    --thresholds-file "${CAL_DIR}/thresh_${MODEL}_mmbench_gate_dual_same_layer_eps0.02.json" \
    --exit-mode sample --router-mode anchor_jump --device "$DEVICE" \
    --out "${OUT_DIR}/proposed_v5_jump_eps0.02.json"

"$PYTHON" -u scripts/02_eval_early_exit.py \
    --model "$MODEL" --dataset mmbench --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
    --exit-heads "$BEST_CKPT" \
    --thresholds-file "${CAL_DIR}/thresh_${MODEL}_mmbench_gate_only_same_layer_eps0.02.json" \
    --exit-mode sample --router-mode none --device "$DEVICE" \
    --out "${OUT_DIR}/ablation_gate_only_eps0.02.json"

"$PYTHON" -u scripts/02_eval_early_exit.py \
    --model "$MODEL" --dataset mmbench --offset "$CAL_LIMIT" --limit "$EVAL_LIMIT" \
    --exit-heads "$BEST_CKPT" \
    --thresholds-file "${CAL_DIR}/thresh_${MODEL}_mmbench_gate_dual_same_layer_eps0.02.json" \
    --exit-mode token --router-mode none --device "$DEVICE" \
    --out "${OUT_DIR}/proposed_v5_token_eps0.02.json"

echo "v5 MMBench min_auroc=${MIN_AUROC} calibration + eval completed successfully."
