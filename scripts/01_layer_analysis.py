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
from vlm_ee.metrics import compute_auroc, cumulative_fraction, score_sample
from vlm_ee.router import ComplexityRouter
from vlm_ee.runner import EarlyExitRunner


def first_converge_layer(layer_records: list[dict]) -> int:
    final_id = layer_records[-1]["top1_id"]
    conv = len(layer_records) - 1
    for rec in reversed(layer_records):
        if rec["top1_id"] == final_id:
            conv = rec["layer"]
        else:
            break
    return conv


def main():
    parser = argparse.ArgumentParser(description="Stage 1/3: Layer-wise probing & convergence analysis")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default="gemma4", choices=["gemma4", "llava15", "qwen2vl"])
    parser.add_argument("--dataset", default="pope", choices=["pope", "mmbench", "gqa", "scienceqa", "mme"])
    parser.add_argument("--split", default="random")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--exit-heads", default=None, help="Optional trained BottleneckExitHead checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.device.startswith("cuda"):
        torch.cuda.init()
    samples = load_dataset_samples(
        args.dataset, cfg["datasets"], split=args.split, limit=args.limit, offset=args.offset
    )
    print(f"Loaded {len(samples)} samples from {args.dataset} (split={args.split}, offset={args.offset})")

    adapter = load_adapter(args.model, cfg["models"][args.model], device=args.device)
    exit_heads = load_exit_heads(args.exit_heads, device=args.device, dtype=adapter.dtype) if args.exit_heads else None
    if exit_heads:
        print(f"Loaded trained exit heads for layers: {sorted(exit_heads.keys())}")

    runner = EarlyExitRunner(adapter, exit_heads=exit_heads)
    r_cfg = cfg["early_exit"]["router"]
    router = ComplexityRouter(
        candidate_layers=cfg["early_exit"]["candidate_layers"][args.model],
        num_layers=adapter.num_layers,
        anchor_layer=r_cfg["anchor_layer"][args.model],
        delta_near=r_cfg["delta_near"],
        delta_far=r_cfg["delta_far"],
        gate_near=r_cfg.get("gate_near", 0.15),
        gate_far=r_cfg.get("gate_far", 0.35),
        alpha_img=r_cfg["alpha_img"],
        max_text_words=r_cfg["max_text_words"],
        low_thresh=r_cfg["low_thresh"],
        high_thresh=r_cfg["high_thresh"],
    )
    layer_weights = adapter.layer_flops_weights()

    eq = runner.verify_equivalence(samples[0].image, samples[0].prompt)
    print(f"[Equivalence check] {eq}")
    assert eq["hf_top1"] == eq["our_top1"], f"Top-1 mismatch with native HF forward: {eq}"

    n_layers = adapter.num_layers
    agg = {
        i: {
            "acc": 0.0,
            "agree": 0.0,
            "norm_h": 0.0,
            "topk_h": 0.0,
            "halt_p": 0.0,
            "cos_attn": 0.0,
            "cos_same": 0.0,
            "cos_proj": 0.0,
            "vis_mass": 0.0,
            "halt_scores": [],
            "agree_labels": [],
        }
        for i in range(n_layers)
    }
    records_out = []
    for idx, s in enumerate(samples):
        img_ent, txt_comp, comp = router.score(s.image, s.prompt)
        res = runner.probe_all_prefill(s.image, s.prompt)
        layers = res["layers"]
        final_id = layers[-1]["top1_id"]
        conv_layer = first_converge_layer(layers)

        for rec in layers:
            i = rec["layer"]
            rec["correct"] = score_sample(s.dataset, rec["top1_str"], s.answer)
            rec["agree_final"] = 1.0 if rec["top1_id"] == final_id else 0.0
            agg[i]["acc"] += rec["correct"]
            agg[i]["agree"] += rec["agree_final"]
            agg[i]["norm_h"] += rec["norm_entropy"]
            agg[i]["topk_h"] += rec["topk_entropy"]
            hp = rec.get("halt_prob", -1.0)
            agg[i]["halt_p"] += max(0.0, hp)
            if hp >= 0.0:
                agg[i]["halt_scores"].append(hp)
                agg[i]["agree_labels"].append(rec["agree_final"])
            agg[i]["cos_attn"] += rec["cos_attn_layer"]
            agg[i]["cos_same"] += rec["cos_same_layer"]
            agg[i]["cos_proj"] += rec["cos_proj_global"]
            agg[i]["vis_mass"] += rec["vis_attn_mass"]

        records_out.append({
            "sample_id": s.sample_id,
            "category": s.category,
            "gold": s.answer,
            "final_pred": layers[-1]["top1_str"],
            "final_correct": layers[-1]["correct"],
            "converge_layer": conv_layer,
            "img_entropy": round(img_ent, 4),
            "text_complexity": round(txt_comp, 4),
            "complexity": round(comp, 4),
            "num_vis_tokens": res["num_vis_tokens"],
            "num_text_tokens": res["num_text_tokens"],
            "layers": layers,
        })
        if (idx + 1) % 25 == 0 or (idx + 1) == len(samples):
            print(f"Processed {idx + 1}/{len(samples)} samples...")

    n = len(samples)
    print("\nLayer | FLOPs% |   Acc% | Agree% | NormH  | HaltP  | AUROC  | CosSame | VisMass")
    print("-" * 86)
    summary_layers = []
    for i in range(n_layers):
        auroc = (
            compute_auroc(agg[i]["halt_scores"], agg[i]["agree_labels"])
            if agg[i]["halt_scores"]
            else 0.0
        )
        row = {
            "layer": i,
            "has_trained_head": bool(exit_heads and i in exit_heads),
            "flops_pct": round(100.0 * cumulative_fraction(i, layer_weights), 2),
            "acc_pct": round(100.0 * agg[i]["acc"] / n, 2),
            "agree_pct": round(100.0 * agg[i]["agree"] / n, 2),
            "norm_entropy": round(agg[i]["norm_h"] / n, 4),
            "topk_entropy": round(agg[i]["topk_h"] / n, 4),
            "halt_prob": round(agg[i]["halt_p"] / n, 4),
            "halt_auroc": round(auroc, 4),
            "cos_attn_layer": round(agg[i]["cos_attn"] / n, 4),
            "cos_same_layer": round(agg[i]["cos_same"] / n, 4),
            "cos_proj_global": round(agg[i]["cos_proj"] / n, 4),
            "vis_attn_mass": round(agg[i]["vis_mass"] / n, 4),
        }
        summary_layers.append(row)
        mark = "*" if row["has_trained_head"] else " "
        print(
            f"{i:4d}{mark} | {row['flops_pct']:5.1f}% | {row['acc_pct']:5.1f}% | {row['agree_pct']:5.1f}% | "
            f"{row['norm_entropy']:.4f} | {row['halt_prob']:.4f} | {row['halt_auroc']:.4f} | "
            f"{row['cos_same_layer']:+7.4f} |  {row['vis_attn_mass']:.4f}"
        )

    tag = "heads" if exit_heads else "zeroshot"
    out_path = args.out or f"outputs/layer_analysis_{args.model}_{tag}_{args.dataset}_{args.split}_n{n}.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "meta": vars(args),
                "equivalence": eq,
                "layer_weights": layer_weights,
                "summary_by_layer": summary_layers,
                "samples": records_out,
            },
            f,
            indent=2,
        )
    print(f"\nSaved detailed analysis to {out_path}")


if __name__ == "__main__":
    main()
