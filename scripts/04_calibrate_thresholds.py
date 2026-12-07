import argparse
import json
import math
import os
import yaml


def hoeffding_ucb(emp_risk: float, n: int, delta: float) -> float:
    if n <= 0:
        return 1.0
    margin = math.sqrt(math.log(1.0 / max(delta, 1e-12)) / (2.0 * n))
    return min(1.0, emp_risk + margin)


def _get_vals(rec: dict, entropy_type: str, cos_type: str) -> tuple[float, float, float]:
    h = rec["norm_entropy"] if entropy_type == "norm" else rec["topk_entropy"]
    g = rec.get("halt_prob", -1.0)
    if cos_type == "attn_layer":
        s = rec["cos_attn_layer"]
    elif cos_type == "same_layer":
        s = rec["cos_same_layer"]
    else:
        s = rec["cos_proj_global"]
    return h, g, s


def calibrate_for_epsilon(
    samples: list[dict],
    candidate_layers: list[int],
    layer_weights: list[float],
    epsilon: float,
    delta: float = 0.10,
    use_ucb: bool = False,
    risk_metric: str = "acc_drop",
    entropy_type: str = "norm",
    cos_type: str = "same_layer",
    criterion: str = "gate_dual",
    min_exit_frac: float = 0.02,
    min_auroc: float = 0.0,
    layer_aurocs: dict[int, float] | None = None,
) -> dict:
    """Sequential risk-controlled per-layer threshold calibration with unused-budget rollover.
    Supports both Lazy-lm_head gate criteria ('gate_dual', 'gate_only') and entropy criteria ('dual', 'entropy_only').
    If a shallow layer cannot safely exit >= min_exit_frac of samples (or has gate AUROC < min_auroc),
    it is disabled (zero probe overhead) and 100% of its unused risk budget rolls forward to deeper layers.
    """
    n_total = len(samples)
    min_exits = max(5, int(math.ceil(min_exit_frac * n_total)))
    last_layer = len(layer_weights) - 1
    early_layers = [l for l in sorted(candidate_layers) if l < last_layer]
    cum_flops = [sum(layer_weights[: i + 1]) for i in range(len(layer_weights))]
    is_gate = criterion in ("gate_dual", "gate_only")
    use_cos = criterion in ("gate_dual", "dual")

    def _auroc_blocked(layer_idx: int) -> bool:
        return is_gate and min_auroc > 0.0 and layer_aurocs is not None and layer_aurocs.get(layer_idx, 1.0) < min_auroc

    remaining_budget = epsilon
    eligible_total = max(1, sum(1 for l in early_layers if not _auroc_blocked(l)))
    per_layer_delta = delta / eligible_total
    remaining = list(samples)
    calibrated: dict[str, dict[str, float]] = {}

    for idx, l in enumerate(early_layers):
        if not remaining or remaining_budget <= 1e-9 or _auroc_blocked(l):
            calibrated[str(l)] = {"tau_g": 2.0, "tau_h": -1.0, "tau_s": 2.0, "cal_exit_count": 0}
            continue

        rem_layers = sum(1 for ll in early_layers[idx:] if not _auroc_blocked(ll))
        layer_eps = remaining_budget / max(1, rem_layers)

        q_steps = 30
        if is_gate:
            p_list = sorted(_get_vals(s["layers"][l], entropy_type, cos_type)[1] for s in remaining)
            if p_list[-1] < 0.0:
                calibrated[str(l)] = {"tau_g": 2.0, "tau_h": -1.0, "tau_s": 2.0, "cal_exit_count": 0}
                continue
            primary_grid = [p_list[min(len(p_list) - 1, int(q * len(p_list) / q_steps))] for q in range(q_steps)] + [p_list[-1]]
        else:
            p_list = sorted(_get_vals(s["layers"][l], entropy_type, cos_type)[0] for s in remaining)
            primary_grid = [p_list[min(len(p_list) - 1, int(q * len(p_list) / q_steps))] for q in range(q_steps)] + [p_list[-1]]

        s_list = sorted(_get_vals(s["layers"][l], entropy_type, cos_type)[2] for s in remaining)
        s_grid = (
            [-1.0]
            if not use_cos
            else [s_list[min(len(s_list) - 1, int(q * len(s_list) / q_steps))] for q in range(q_steps)]
        )

        best_tuple = None
        best_exited = -1

        for tp in sorted(set(primary_grid)):
            for ts in sorted(set(s_grid)):
                exited = 0
                losses = 0.0
                for s in remaining:
                    rec = s["layers"][l]
                    hv, gv, sv = _get_vals(rec, entropy_type, cos_type)
                    if is_gate:
                        ok = (gv >= tp) if not use_cos else ((gv >= tp) and (sv >= ts))
                    else:
                        ok = (hv <= tp) if not use_cos else ((hv <= tp) and (sv >= ts))
                    if ok:
                        exited += 1
                        if risk_metric == "disagree":
                            losses += 1.0 - rec["agree_final"]
                        else:
                            losses += max(0.0, s["final_correct"] - rec["correct"])

                if exited < min_exits:
                    continue
                emp_risk = losses / n_total
                bound = hoeffding_ucb(emp_risk, n_total, per_layer_delta) if use_ucb else emp_risk
                if bound <= layer_eps and exited > best_exited:
                    best_exited = exited
                    best_tuple = (tp, ts, emp_risk)

        if best_tuple is None:
            calibrated[str(l)] = {"tau_g": 2.0, "tau_h": -1.0, "tau_s": 2.0, "cal_exit_count": 0}
        else:
            tp, ts, r_val = best_tuple
            remaining_budget = max(0.0, remaining_budget - r_val)
            entry = {
                "tau_g": round(float(tp), 5) if is_gate else -1.0,
                "tau_h": round(float(tp), 5) if not is_gate else 1.0,
                "tau_s": round(float(ts), 5),
                "cal_exit_count": best_exited,
                "cal_risk_contrib": round(r_val, 5),
            }
            calibrated[str(l)] = entry
            next_rem = []
            for s in remaining:
                hv, gv, sv = _get_vals(s["layers"][l], entropy_type, cos_type)
                if is_gate:
                    ok = (gv >= tp) if not use_cos else ((gv >= tp) and (sv >= ts))
                else:
                    ok = (hv <= tp) if not use_cos else ((hv <= tp) and (sv >= ts))
                if not ok:
                    next_rem.append(s)
            remaining = next_rem

    calibrated[str(last_layer)] = {"tau_g": 0.0, "tau_h": 1.0, "tau_s": -1.0, "cal_exit_count": len(remaining)}

    # Evaluate calibrated policy on calibration set
    cal_acc = 0.0
    cal_flops = 0.0
    full_acc = sum(s["final_correct"] for s in samples) / n_total
    for s in samples:
        chosen = last_layer
        for l in early_layers:
            th_d = calibrated[str(l)]
            hv, gv, sv = _get_vals(s["layers"][l], entropy_type, cos_type)
            if is_gate:
                tg, ts = th_d["tau_g"], th_d["tau_s"]
                if tg > 1.0:
                    continue
                ok = (gv >= tg) if not use_cos else ((gv >= tg) and (sv >= ts))
            else:
                th, ts = th_d["tau_h"], th_d["tau_s"]
                if th < 0.0:
                    continue
                ok = (hv <= th) if not use_cos else ((hv <= th) and (sv >= ts))
            if ok:
                chosen = l
                break
        cal_acc += s["layers"][chosen]["correct"]
        cal_flops += cum_flops[chosen]

    return {
        "epsilon": epsilon,
        "use_ucb": use_ucb,
        "risk_metric": risk_metric,
        "criterion": criterion,
        "entropy_type": entropy_type,
        "cos_type": cos_type,
        "min_exit_frac": min_exit_frac,
        "min_auroc": min_auroc,
        "cal_full_acc_pct": round(100.0 * full_acc, 2),
        "cal_ee_acc_pct": round(100.0 * cal_acc / n_total, 2),
        "cal_flops_saved_pct": round(100.0 * (1.0 - cal_flops / n_total), 2),
        "layer_thresholds": calibrated,
    }


def main():
    parser = argparse.ArgumentParser(description="Risk-controlled per-layer calibration with budget rollover")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--analysis-json", required=True)
    parser.add_argument("--candidate-layers", type=int, nargs="*", default=None)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05])
    parser.add_argument("--risk-metric", default="acc_drop", choices=["acc_drop", "disagree"])
    parser.add_argument("--criterion", default="gate_dual", choices=["gate_dual", "gate_only", "dual", "entropy_only"])
    parser.add_argument("--entropy-type", default="norm", choices=["norm", "topk"])
    parser.add_argument("--cos-type", default="same_layer", choices=["same_layer", "attn_layer", "proj_global"])
    parser.add_argument("--min-exit-frac", type=float, default=0.02)
    parser.add_argument("--min-auroc", type=float, default=0.0, help="Disable gate exit layers whose cal halt_auroc < min_auroc")
    parser.add_argument("--use-ucb", action="store_true")
    parser.add_argument("--delta", type=float, default=0.10)
    parser.add_argument("--out-dir", default="outputs/calibrated_v2")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    with open(args.analysis_json) as f:
        data = json.load(f)

    model_key = data["meta"]["model"]
    dataset = data["meta"]["dataset"]
    layer_aurocs = {
        int(r["layer"]): float(r.get("halt_auroc", 1.0))
        for r in data.get("summary_by_layer", [])
    }
    if args.candidate_layers:
        cands = args.candidate_layers
    else:
        trained_layers = [
            int(r["layer"]) for r in data.get("summary_by_layer", []) if r.get("has_trained_head")
        ]
        last_layer = len(data["layer_weights"]) - 1
        cands = (
            sorted(set(trained_layers + [last_layer]))
            if trained_layers
            else cfg["early_exit"]["candidate_layers"][model_key]
        )
    layer_weights = data["layer_weights"]
    samples = data["samples"]

    os.makedirs(args.out_dir, exist_ok=True)
    print(
        f"Calibrating on {len(samples)} samples ({model_key} / {dataset}, "
        f"cands={cands}, criterion={args.criterion}, cos={args.cos_type}, min_auroc={args.min_auroc}):"
    )
    print("Epsilon | FullAcc% | CalAcc% | FLOPsSaved% | ActiveExits | OutFile")
    print("-" * 92)

    for eps in args.epsilons:
        res = calibrate_for_epsilon(
            samples=samples,
            candidate_layers=cands,
            layer_weights=layer_weights,
            epsilon=eps,
            delta=args.delta,
            use_ucb=args.use_ucb,
            risk_metric=args.risk_metric,
            entropy_type=args.entropy_type,
            cos_type=args.cos_type,
            criterion=args.criterion,
            min_exit_frac=args.min_exit_frac,
            min_auroc=args.min_auroc,
            layer_aurocs=layer_aurocs,
        )
        res["model"] = model_key
        res["dataset"] = dataset
        res["source_analysis"] = args.analysis_json

        out_path = os.path.join(
            args.out_dir,
            f"thresh_{model_key}_{dataset}_{args.criterion}_{args.cos_type}_eps{eps:g}.json",
        )
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
        exits_str = " ".join(
            f"L{k}:{v['cal_exit_count']}"
            for k, v in res["layer_thresholds"].items()
            if v.get("cal_exit_count", 0) > 0
        )
        print(
            f"{eps:7.3f} | {res['cal_full_acc_pct']:7.2f}% | {res['cal_ee_acc_pct']:6.2f}% | "
            f"{res['cal_flops_saved_pct']:10.2f}% | {exits_str} | {out_path}"
        )


if __name__ == "__main__":
    main()
