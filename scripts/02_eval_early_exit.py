import argparse
import json
import os
import sys
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm_ee.adapter import load_adapter
from vlm_ee.datasets import load_dataset_samples
from vlm_ee.exit_head import load_exit_heads
from vlm_ee.metrics import score_sample
from vlm_ee.router import ComplexityRouter
from vlm_ee.runner import EarlyExitRunner


def main():
    parser = argparse.ArgumentParser(description="Stage 4: Single-sample truncated early-exit evaluation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default="gemma4", choices=["gemma4", "llava15", "qwen2vl"])
    parser.add_argument("--dataset", default="pope", choices=["pope", "mmbench", "gqa", "scienceqa", "mme"])
    parser.add_argument("--split", default="random")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--exit-mode", default="sample", choices=["full", "sample", "token"])
    parser.add_argument("--router-mode", default="none", choices=["none", "static", "anchor_jump"])
    parser.add_argument(
        "--criterion",
        default="gate_dual",
        choices=["gate_dual", "gate_only", "entropy_only", "cos_only", "dual", "weighted"],
    )
    parser.add_argument("--tau-g", type=float, default=0.70)
    parser.add_argument("--tau-h", type=float, default=0.15)
    parser.add_argument("--tau-s", type=float, default=0.25)
    parser.add_argument("--entropy-type", default="norm", choices=["norm", "topk"])
    parser.add_argument("--cos-type", default="same_layer", choices=["same_layer", "attn_layer", "proj_global"])
    parser.add_argument("--exit-heads", default=None)
    parser.add_argument("--thresholds-file", default=None)
    parser.add_argument("--probe-layers", type=int, nargs="*", default=None)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.device.startswith("cuda"):
        torch.cuda.init()
    samples = load_dataset_samples(
        args.dataset, cfg["datasets"], split=args.split, limit=args.limit, offset=args.offset
    )
    adapter = load_adapter(args.model, cfg["models"][args.model], device=args.device)
    exit_heads = load_exit_heads(args.exit_heads, device=args.device, dtype=adapter.dtype) if args.exit_heads else None
    runner = EarlyExitRunner(adapter, exit_heads=exit_heads)

    layer_thresholds = None
    if args.thresholds_file:
        with open(args.thresholds_file) as f:
            cal = json.load(f)
        args.entropy_type = cal.get("entropy_type", args.entropy_type)
        args.cos_type = cal.get("cos_type", args.cos_type)
        args.criterion = cal.get("criterion", args.criterion)
        is_gate = args.criterion in ("gate_dual", "gate_only")
        if is_gate:
            layer_thresholds = {
                int(k): v for k, v in cal["layer_thresholds"].items() if v.get("tau_g", 2.0) <= 1.0
            }
        else:
            layer_thresholds = {
                int(k): v for k, v in cal["layer_thresholds"].items() if v.get("tau_h", -1.0) >= 0.0
            }

    cand_layers = args.probe_layers or (
        sorted(layer_thresholds.keys()) if layer_thresholds else cfg["early_exit"]["candidate_layers"][args.model]
    )
    r_cfg = cfg["early_exit"]["router"]
    router = ComplexityRouter(
        candidate_layers=cand_layers,
        num_layers=adapter.num_layers,
        anchor_layer=r_cfg["anchor_layer"][args.model],
        delta_near=r_cfg["delta_near"],
        delta_far=r_cfg["delta_far"],
        gate_near=r_cfg.get("gate_near", 0.30),
        gate_far=r_cfg.get("gate_far", 0.60),
        alpha_img=r_cfg["alpha_img"],
        max_text_words=r_cfg["max_text_words"],
        low_thresh=r_cfg["low_thresh"],
        high_thresh=r_cfg["high_thresh"],
    )
    criteria_kwargs = {
        "mode": args.criterion,
        "tau_g": args.tau_g,
        "tau_h": args.tau_h,
        "tau_s": args.tau_s,
        "entropy_type": args.entropy_type,
        "cos_type": args.cos_type,
        "layer_thresholds": layer_thresholds,
    }

    for w in samples[: min(args.warmup, len(samples))]:
        runner.generate(
            w.image, w.prompt, max_new_tokens=args.max_new_tokens,
            router=router, router_mode=args.router_mode,
            exit_mode=args.exit_mode, criteria_kwargs=criteria_kwargs,
        )

    correct = 0.0
    total_exit = 0.0
    total_flops = 0.0
    total_bytes = 0.0
    total_probes = 0
    total_gates = 0
    sum_vit_ms = 0.0
    sum_pre_ms = 0.0
    sum_dec_ms = 0.0
    sum_tot_ms = 0.0
    details = []

    for idx, s in enumerate(samples):
        res = runner.generate(
            s.image, s.prompt, max_new_tokens=args.max_new_tokens,
            router=router, router_mode=args.router_mode,
            exit_mode=args.exit_mode, criteria_kwargs=criteria_kwargs,
        )
        sc = score_sample(s.dataset, res.text, s.answer)
        correct += sc
        total_exit += res.avg_exit_layer
        total_flops += res.flops_ratio
        total_bytes += res.bytes_ratio
        total_probes += res.num_probes
        total_gates += res.num_gate_checks
        sum_vit_ms += res.vit_ms
        sum_pre_ms += res.prefill_llm_ms
        sum_dec_ms += res.decode_llm_ms
        sum_tot_ms += res.latency_ms
        details.append({
            "sample_id": s.sample_id,
            "category": s.category,
            "gold": s.answer,
            "pred": res.text,
            "correct": sc,
            "exit_layers": res.exit_layers,
            "num_probes": res.num_probes,
            "num_gate_checks": res.num_gate_checks,
            "flops_ratio": round(res.flops_ratio, 4),
            "bytes_ratio": round(res.bytes_ratio, 4),
            "vit_ms": round(res.vit_ms, 2),
            "prefill_llm_ms": round(res.prefill_llm_ms, 2),
            "decode_llm_ms": round(res.decode_llm_ms, 2),
            "latency_ms": round(res.latency_ms, 2),
        })
        if (idx + 1) % 50 == 0 or (idx + 1) == len(samples):
            print(
                f"[{idx + 1}/{len(samples)}] acc={100*correct/(idx+1):.2f}% "
                f"avg_exit={total_exit/(idx+1):.2f} lm_probes={total_probes/(idx+1):.2f} "
                f"gates={total_gates/(idx+1):.2f}"
            )

    n = len(samples)
    summary = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        "n": n,
        "has_trained_heads": bool(exit_heads),
        "exit_mode": args.exit_mode,
        "router_mode": args.router_mode,
        "criterion": args.criterion,
        "cos_type": args.cos_type,
        "calibrated": bool(layer_thresholds),
        "tau_g": args.tau_g,
        "tau_h": args.tau_h,
        "tau_s": args.tau_s,
        "probe_layers": cand_layers,
        "accuracy_pct": round(100.0 * correct / n, 2),
        "avg_exit_layer": round(total_exit / n, 2),
        "avg_lm_probes_per_sample": round(total_probes / n, 2),
        "avg_gate_checks_per_sample": round(total_gates / n, 2),
        "decoder_flops_saved_pct": round(100.0 * (1.0 - total_flops / n), 2),
        "dram_weight_bytes_saved_pct": round(100.0 * (1.0 - total_bytes / n), 2),
        "avg_vit_ms": round(sum_vit_ms / n, 2),
        "avg_prefill_llm_ms": round(sum_pre_ms / n, 2),
        "avg_decode_llm_ms": round(sum_dec_ms / n, 2),
        "avg_total_latency_ms": round(sum_tot_ms / n, 2),
    }
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if args.out:
        os.makedirs(os.path.dirname(out_path := args.out), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"summary": summary, "samples": details}, f, indent=2)
        print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
