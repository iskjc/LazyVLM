import argparse
import glob
import json
import os
import sys
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vlm_ee.adapter import load_adapter
from vlm_ee.criteria import compute_exit_signals
from vlm_ee.datasets import load_dataset_samples
from vlm_ee.exit_head import load_exit_heads
from vlm_ee.metrics import compute_auroc, score_sample
from importlib import import_module

cal_mod = import_module("04_calibrate_thresholds")
calibrate_for_epsilon = cal_mod.calibrate_for_epsilon


@torch.no_grad()
def evaluate_ckpts_on_val(
    adapter,
    ckpt_paths: list[str],
    val_datasets: list[str],
    cfg_datasets: dict,
    candidate_layers: list[int],
    val_limit: int = 400,
    epsilon: float = 0.02,
) -> dict:
    """Single-backbone-pass multi-checkpoint validator.
    Runs the frozen backbone ONCE per val sample, then evaluates every candidate checkpoint's
    exit heads on the cached intermediate states (6x faster, mathematically exact).
    """
    last_layer = adapter.num_layers - 1
    early_layers = sorted(l for l in set(candidate_layers) if 0 <= l < last_layer)
    early_set = set(early_layers)
    layer_weights = adapter.layer_flops_weights()

    loaded_ckpts = {
        p: load_exit_heads(p, device=adapter.device, dtype=adapter.dtype) for p in ckpt_paths
    }
    first_heads = next(iter(loaded_ckpts.values()))
    if first_heads:
        early_layers = sorted(l for l in first_heads.keys() if 0 <= l < last_layer)
        early_set = set(early_layers)
        candidate_layers = early_layers + [last_layer]
        print(f"[Val Select] Auto-detected exit layers from ckpt: {candidate_layers}")
    # per_ckpt[ckpt_path][ds_name] -> list of sample dicts compatible with calibrate_for_epsilon
    per_ckpt: dict[str, dict[str, list[dict]]] = {
        p: {ds: [] for ds in val_datasets} for p in ckpt_paths
    }

    for ds in val_datasets:
        samples = load_dataset_samples(ds, cfg_datasets, split="validation", limit=val_limit, offset=0)
        print(f"[Val Select] Running frozen backbone once on {ds} (n={len(samples)}) for {len(ckpt_paths)} ckpts...")

        for idx, s in enumerate(samples):
            inputs = adapter.format_inputs(s.image, s.prompt)
            ctx = adapter.prepare_prefill(inputs)
            h = ctx.inputs_embeds
            vis_mask = ctx.vis_mask

            cached_h_last = {}
            cached_vis = {}
            cached_vmean = {}
            for i in range(adapter.num_layers):
                h = adapter.run_layer(i, h, ctx)
                if i in early_set:
                    cached_h_last[i] = h[:, -1:, :].detach()
                    if vis_mask is not None and ctx.num_vis_tokens > 0:
                        vt = h[vis_mask].detach()
                        cached_vis[i] = vt
                        cached_vmean[i] = vt.mean(dim=0)
                    else:
                        cached_vis[i] = None
                        cached_vmean[i] = None

            final_logits = adapter.project_logits(h[:, -1:, :])[0, 0]
            final_id = int(final_logits.argmax(dim=-1).item())
            final_str = adapter.decode_ids([final_id])
            final_correct = score_sample(s.dataset, final_str, s.answer)

            for p in ckpt_paths:
                heads = loaded_ckpts[p]
                layer_recs = [None] * adapter.num_layers
                for l in early_layers:
                    head = heads.get(l)
                    h_last_l = cached_h_last[l]
                    vt_l = cached_vis[l]
                    vm_l = cached_vmean[l]
                    if head is not None:
                        u_l = head(h_last_l, vis_tokens=vt_l)
                        hp = head.predict_halt_prob(u_l) if hasattr(head, "predict_halt_prob") else -1.0
                        logits_l = adapter.project_from_normed(u_l)[0, 0]
                    else:
                        hp = -1.0
                        logits_l = adapter.project_logits(h_last_l)[0, 0]

                    sig = compute_exit_signals(
                        logits_l, h_last_l[0, 0], ctx.v_global, vm_l, v_layer_attn=vm_l, halt_prob=hp
                    )
                    pred_str = adapter.decode_ids([sig.top1_id])
                    layer_recs[l] = {
                        "layer": l,
                        "top1_id": sig.top1_id,
                        "norm_entropy": sig.norm_entropy,
                        "topk_entropy": sig.topk_entropy,
                        "halt_prob": sig.halt_prob,
                        "cos_same_layer": sig.cos_same_layer,
                        "cos_attn_layer": sig.cos_same_layer,
                        "cos_proj_global": sig.cos_proj_global,
                        "correct": score_sample(s.dataset, pred_str, s.answer),
                        "agree_final": 1.0 if sig.top1_id == final_id else 0.0,
                    }

                layer_recs[last_layer] = {
                    "layer": last_layer,
                    "top1_id": final_id,
                    "norm_entropy": 0.0,
                    "topk_entropy": 0.0,
                    "halt_prob": 1.0,
                    "cos_same_layer": 1.0,
                    "cos_attn_layer": 1.0,
                    "cos_proj_global": 0.0,
                    "correct": final_correct,
                    "agree_final": 1.0,
                }
                per_ckpt[p][ds].append({
                    "sample_id": s.sample_id,
                    "final_correct": final_correct,
                    "layers": layer_recs,
                })

            if (idx + 1) % 100 == 0 or (idx + 1) == len(samples):
                print(f"  [{ds}] {idx + 1}/{len(samples)}")

    # Score every checkpoint
    rankings = []
    print("\n=== Validation Checkpoint Selection Report ===")
    for p in ckpt_paths:
        ds_stats = {}
        flops_saved_list = []
        early_agree_list = []
        auroc_list = []

        for ds in val_datasets:
            recs = per_ckpt[p][ds]
            cal = calibrate_for_epsilon(
                samples=recs,
                candidate_layers=candidate_layers,
                layer_weights=layer_weights,
                epsilon=epsilon,
                criterion="gate_dual",
                cos_type="same_layer",
                min_exit_frac=0.02,
            )
            layer_agree = {}
            layer_auroc = {}
            for l in early_layers:
                ag = sum(r["layers"][l]["agree_final"] for r in recs) / len(recs)
                sc = [r["layers"][l]["halt_prob"] for r in recs]
                lb = [r["layers"][l]["agree_final"] for r in recs]
                au = compute_auroc(sc, lb)
                layer_agree[f"L{l}"] = round(100.0 * ag, 2)
                layer_auroc[f"L{l}"] = round(au, 4)
                auroc_list.append(au)
                if l <= early_layers[min(1, len(early_layers) - 1)]:
                    early_agree_list.append(100.0 * ag)

            flops_saved_list.append(cal["cal_flops_saved_pct"])
            ds_stats[ds] = {
                "full_acc_pct": cal["cal_full_acc_pct"],
                "cal_ee_acc_pct": cal["cal_ee_acc_pct"],
                "cal_flops_saved_pct": cal["cal_flops_saved_pct"],
                "agree_pct": layer_agree,
                "halt_auroc": layer_auroc,
            }

        mean_flops_saved = sum(flops_saved_list) / len(flops_saved_list)
        mean_early_agree = sum(early_agree_list) / max(1, len(early_agree_list))
        mean_auroc = sum(auroc_list) / max(1, len(auroc_list))
        # Primary objective: FLOPs saved at eps=0.02; tie-break with early-layer agree & gate AUROC
        composite_score = mean_flops_saved + 0.15 * mean_early_agree + 5.0 * mean_auroc

        entry = {
            "ckpt": p,
            "composite_score": round(composite_score, 3),
            "mean_val_flops_saved_pct": round(mean_flops_saved, 2),
            "mean_early_agree_pct": round(mean_early_agree, 2),
            "mean_halt_auroc": round(mean_auroc, 4),
            "datasets": ds_stats,
        }
        rankings.append(entry)
        print(
            f"{os.path.basename(p):30s} | FLOPsSaved={entry['mean_val_flops_saved_pct']:5.2f}% | "
            f"EarlyAgree={entry['mean_early_agree_pct']:5.2f}% | AUROC={entry['mean_halt_auroc']:.4f} | "
            f"Score={entry['composite_score']:.3f}"
        )

    rankings.sort(key=lambda x: x["composite_score"], reverse=True)
    best = rankings[0]
    print(f"\n>>> Selected Best Checkpoint: {best['ckpt']} (Score={best['composite_score']:.3f})")
    return {"best_ckpt": best["ckpt"], "rankings": rankings}


def main():
    parser = argparse.ArgumentParser(description="Select best exit-head checkpoint on held-out val sets (ScienceQA-val + MME)")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default="gemma4", choices=["gemma4", "llava15", "qwen2vl"])
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument("--ckpts", nargs="*", default=None)
    parser.add_argument("--val-datasets", nargs="+", default=["scienceqa", "mme"])
    parser.add_argument("--val-limit", type=int, default=400)
    parser.add_argument("--eps", type=float, default=0.02)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-report", default=None)
    parser.add_argument("--out-best-txt", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt_paths = list(args.ckpts or [])
    if args.ckpt_dir:
        ckpt_paths.extend(sorted(glob.glob(os.path.join(args.ckpt_dir, f"{args.model}_heads_ep*.pt"))))
    ckpt_paths = sorted(set(ckpt_paths))
    if not ckpt_paths:
        raise FileNotFoundError(f"No checkpoints found in ckpt_dir={args.ckpt_dir} or ckpts={args.ckpts}")

    if args.device.startswith("cuda"):
        torch.cuda.init()
    adapter = load_adapter(args.model, cfg["models"][args.model], device=args.device)
    cands = cfg["early_exit"]["candidate_layers"][args.model]

    report = evaluate_ckpts_on_val(
        adapter=adapter,
        ckpt_paths=ckpt_paths,
        val_datasets=args.val_datasets,
        cfg_datasets=cfg["datasets"],
        candidate_layers=cands,
        val_limit=args.val_limit,
        epsilon=args.eps,
    )

    out_report = args.out_report or os.path.join(args.ckpt_dir or "outputs", f"{args.model}_val_selection.json")
    os.makedirs(os.path.dirname(out_report), exist_ok=True)
    with open(out_report, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved validation selection report to {out_report}")

    out_txt = args.out_best_txt or os.path.join(args.ckpt_dir or "outputs", f"{args.model}_best_ckpt.txt")
    with open(out_txt, "w") as f:
        f.write(report["best_ckpt"].strip() + "\n")
    print(f"Wrote best checkpoint path to {out_txt}")


if __name__ == "__main__":
    main()
