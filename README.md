# LazyVLM

**LazyVLM** is an adaptive early-exit inference framework for Vision-Language Models (VLMs) targeting edge deployment. It combines decoupled visual-augmented exit heads, a lightweight `halt_gate` for **lazy vocabulary projection (`lm_head`)**, cross-modal visual alignment (`cos_same_layer`), and risk-controlled threshold calibration with real `batch_size=1` layer truncation.

## Core Design

- **Decoupled Bottleneck Exit Heads (`vlm_ee/exit_head.py`)**: Lightweight RMSNorm + single/multi-head low-rank visual cross-attention + bottleneck residual MLP + a tiny `halt_gate` trained on top of a frozen VLM backbone via top-$k$ logit self-distillation.
- **Lazy `lm_head` Early-Exit Criterion (`vlm_ee/criteria.py`, `vlm_ee/runner.py`)**: Checks `halt_gate` (and cross-modal hidden-state cosine alignment) *before* reading and projecting through large vocabulary heads (e.g., 262k tokens / ~805 MB on Gemma-4), avoiding unnecessary DRAM weight reads on non-exiting checkpoints (`gate_dual` / `gate_only`).
- **True Forward-Pass Truncation & KV-Sharing Support (`vlm_ee/adapter.py`, `vlm_ee/runner.py`)**: Supports `Gemma-4-E2B-it` (Per-Layer Embeddings, hybrid sliding/full attention, KV-sharing enabling KV-free token-level early exit), `LLaVA-1.5-7B`, and `Qwen2-VL-7B`.
- **Risk-Controlled Threshold Calibration (`scripts/04_calibrate_thresholds.py`)**: Sequential per-layer threshold search under target risk budget $\epsilon$, with `min_auroc` layer gating and unused budget rollover.

## Repository Structure

```text
├── configs/
│   └── default.yaml                 # Model paths, dataset paths, candidate exit layers, criteria & router defaults
├── vlm_ee/
│   ├── adapter.py                   # Unified frozen VLM adapters (Gemma4, LLaVA-1.5, Qwen2-VL)
│   ├── criteria.py                  # Gate confidence, entropy, and cross-modal alignment signals
│   ├── datasets.py                  # Evaluators & stratified LLaVA-Instruct distillation sampler
│   ├── exit_head.py                 # Visual-fused BottleneckExitHead + halt_gate
│   ├── metrics.py                   # Benchmark scoring & AUROC utilities
│   ├── router.py                    # Sequential ('none'), static, and conservative 'anchor_jump' routing
│   └── runner.py                    # True layer-truncated prefill/decode runner & CUDA Event/DRAM profiler
├── scripts/
│   ├── 01_layer_analysis.py         # Per-layer probing, HF equivalence check, & calibration trace export
│   ├── 02_eval_early_exit.py        # Held-out bs=1 early-exit evaluation & latency/FLOPs/DRAM measurement
│   ├── 03_train_exit_heads.py       # Batched multi-turn self-distillation & unseen halt_gate calibration
│   ├── 04_calibrate_thresholds.py   # Risk-controlled per-layer threshold calibration (--min-auroc)
│   ├── 05_select_ckpt.py            # Single-backbone-pass checkpoint selection on ScienceQA-val + MME
│   └── 06_export_paper_assets.py    # Pareto figures, exit distributions, and LaTeX result tables
└── slurm/
    ├── run_ee_pipeline_v5.slurm     # End-to-end training, selection, gate calibration, calibration, and eval
    ├── run_v5_auroc_mmbench.slurm   # Re-calibration & eval with --min-auroc gating
    └── smoke_llava15.slurm          # End-to-end smoke test for LLaVA-1.5-7B
```

## Pipeline Overview

1. **Train Exit Heads (Stage 2a)**:
   ```bash
   python scripts/03_train_exit_heads.py --model gemma4 --num-samples 160000 --epochs 4
   ```
2. **Validation Checkpoint Selection & Unseen Gate Calibration (Stages 2b–2c)**:
   ```bash
   python scripts/05_select_ckpt.py --model gemma4 --ckpt-dir outputs/checkpoints_v5/gemma4
   python scripts/03_train_exit_heads.py --model gemma4 --gate-finetune-ckpt <selected_ckpt> --gate-cal-samples 10000
   ```
3. **Per-Benchmark Analysis & Risk-Controlled Calibration (Stage 3)**:
   ```bash
   python scripts/01_layer_analysis.py --model gemma4 --dataset pope --limit 500 --exit-heads <best_ckpt> --out <ana.json>
   python scripts/04_calibrate_thresholds.py --analysis-json <ana.json> --criterion gate_dual --min-auroc 0.65 --epsilons 0.005 0.01 0.02 0.05
   ```
4. **Held-out Single-Sample (`batch_size=1`) Evaluation (Stage 4)**:
   ```bash
   python scripts/02_eval_early_exit.py --model gemma4 --dataset pope --offset 500 --limit 1000 \
     --exit-heads <best_ckpt> --thresholds-file <thresh.json> --exit-mode sample --router-mode none
   ```
5. **Full Slurm Pipeline**:
   ```bash
   sbatch --gres=gpu:1 slurm/run_ee_pipeline_v5.slurm gemma4 all 160000 4
   ```
