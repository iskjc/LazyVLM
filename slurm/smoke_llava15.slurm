#!/usr/bin/env bash
#SBATCH --job-name=smoke-llava15
#SBATCH --gres=gpu:1
#SBATCH --chdir=/home/srj/experiments/vlm_early_exit
#SBATCH --output=/home/srj/experiments/vlm_early_exit/logs/%x-%j.log
#SBATCH --error=/home/srj/experiments/vlm_early_exit/logs/%x-%j.log

set -euo pipefail

ROOT="/home/srj/experiments/vlm_early_exit"
PYTHON="/home/srj/.conda/envs/safellm/bin/python"
SMOKE_DIR="outputs/smoke_llava15"
mkdir -p logs "$SMOKE_DIR"

cd "$ROOT"
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" && -n "${SLURM_JOB_GPUS:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$SLURM_JOB_GPUS"
fi

echo "============================================================"
echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname -s) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.free,memory.used --format=csv
echo "============================================================"

echo "[1/4] Stage 1 zero-shot analysis + numerical equivalence (POPE n=20)"
"$PYTHON" -u scripts/01_layer_analysis.py     --model llava15 --dataset pope --offset 0 --limit 20     --device cuda:0 --out "${SMOKE_DIR}/pope_zeroshot_20.json"

echo "[2/4] Stage 2 batched distillation smoke (16 samples x 1ep, bs=4, eff_bs=8)"
"$PYTHON" -u scripts/03_train_exit_heads.py     --model llava15 --num-samples 16 --epochs 1     --batch-size 4 --eff-batch-size 8     --bottleneck-dim 1024 --shallow-bottleneck-dim 1536 --num-shallow-heads 2     --vis-attn-dim 512 --vis-num-heads 4 --gate-hidden-dim 256     --topk 2048 --temp 2.0     --short-ratio 0.70 --yn-ratio 0.20 --mcq-ratio 0.20     --max-turns 3 --first-tok-weight 5.0 --gate-weight 0.5     --device cuda:0 --out "${SMOKE_DIR}/llava15_heads_smoke.pt"

echo "[3/4] Stage 3 trained-head analysis + threshold calibration (POPE n=20)"
"$PYTHON" -u scripts/01_layer_analysis.py     --model llava15 --dataset pope --offset 0 --limit 20     --exit-heads "${SMOKE_DIR}/llava15_heads_smoke.pt"     --device cuda:0 --out "${SMOKE_DIR}/pope_heads_20.json"

"$PYTHON" -u scripts/04_calibrate_thresholds.py     --analysis-json "${SMOKE_DIR}/pope_heads_20.json"     --criterion gate_dual --cos-type same_layer     --epsilons 0.02 --out-dir "${SMOKE_DIR}/cal"

echo "[4/4] Stage 4 held-out bs=1 eval (POPE offset=20, n=15: full / seq / jump)"
"$PYTHON" -u scripts/02_eval_early_exit.py     --model llava15 --dataset pope --offset 20 --limit 15     --exit-mode full --device cuda:0 --out "${SMOKE_DIR}/eval_full.json"

"$PYTHON" -u scripts/02_eval_early_exit.py     --model llava15 --dataset pope --offset 20 --limit 15     --exit-heads "${SMOKE_DIR}/llava15_heads_smoke.pt"     --thresholds-file "${SMOKE_DIR}/cal/thresh_llava15_pope_gate_dual_same_layer_eps0.02.json"     --exit-mode sample --router-mode none --device cuda:0 --out "${SMOKE_DIR}/eval_seq.json"

"$PYTHON" -u scripts/02_eval_early_exit.py     --model llava15 --dataset pope --offset 20 --limit 15     --exit-heads "${SMOKE_DIR}/llava15_heads_smoke.pt"     --thresholds-file "${SMOKE_DIR}/cal/thresh_llava15_pope_gate_dual_same_layer_eps0.02.json"     --exit-mode sample --router-mode anchor_jump --device cuda:0 --out "${SMOKE_DIR}/eval_jump.json"

echo "LLaVA-1.5 end-to-end smoke test completed successfully!"
