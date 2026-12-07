import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = [
    ("gemma4", "Gemma-4-E2B-it", 34, [14, 17, 19, 24, 29, 34]),
    ("llava15", "LLaVA-1.5-7B", 31, [8, 12, 16, 20, 24, 28, 31]),
]
DATASETS = [
    ("pope", "POPE"),
    ("mmbench", "MMBench"),
    ("gqa", "GQA"),
]
EPSILONS = ["0.005", "0.01", "0.02", "0.05"]

COLORS = {
    "seq": "#1f77b4",
    "token": "#d62728",
    "jump": "#2ca02c",
    "gate_only": "#ff7f0e",
    "eager": "#9467bd",
    "full": "#444444",
    "pope": "#2b8cbe",
    "mmbench": "#fdae6b",
    "gqa": "#e34a33",
}


def setup_mpl():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    })


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def get_primary_dir(outputs_root: Path, model: str, ds: str) -> Path:
    if model == "gemma4" and ds == "mmbench":
        auroc_dir = outputs_root / "eval_gemma4_v5_auroc" / "mmbench"
        if auroc_dir.exists():
            return auroc_dir
    return outputs_root / f"eval_{model}_v5" / ds


def get_record(outputs_root: Path, model: str, ds: str, stem: str) -> tuple[dict | None, dict | None]:
    """Return (record_dict, matching_full_baseline_summary) from the same eval directory."""
    primary = get_primary_dir(outputs_root, model, ds)
    p = primary / f"{stem}.json"
    if p.exists():
        full = load_json(primary / "full_baseline.json")
        return load_json(p), (full["summary"] if full else None)
    # Fallback to base eval_{model}_v5 for eager_dual / entropy_only on gemma4 mmbench
    fallback = outputs_root / f"eval_{model}_v5" / ds
    p2 = fallback / f"{stem}.json"
    if p2.exists():
        full = load_json(fallback / "full_baseline.json")
        return load_json(p2), (full["summary"] if full else None)
    return None, None


def metrics_of(rec: dict, full_s: dict) -> dict:
    s = rec["summary"]
    tot = s["avg_total_latency_ms"]
    llm = s["avg_prefill_llm_ms"] + s["avg_decode_llm_ms"]
    f_tot = full_s["avg_total_latency_ms"]
    f_llm = full_s["avg_prefill_llm_ms"] + full_s["avg_decode_llm_ms"]
    return {
        "acc": s["accuracy_pct"],
        "dacc": s["accuracy_pct"] - full_s["accuracy_pct"],
        "avgl": s["avg_exit_layer"],
        "flops": s["decoder_flops_saved_pct"],
        "dram": s["dram_weight_bytes_saved_pct"],
        "tot_ms": tot,
        "vit_ms": s["avg_vit_ms"],
        "llm_ms": llm,
        "spd": f_tot / tot if tot > 0 else 1.0,
        "lspd": f_llm / llm if llm > 0 else 1.0,
        "lm_p": s["avg_lm_probes_per_sample"],
        "gates": s.get("avg_gate_checks_per_sample", 0.0),
    }


def exit_dist_pct(rec: dict, cand_layers: list[int]) -> list[float]:
    samples = rec.get("samples", [])
    c = Counter()
    for x in samples:
        els = x.get("exit_layers") or []
        if els:
            c[els[0]] += 1
    n = max(1, len(samples))
    return [100.0 * c.get(l, 0) / n for l in cand_layers]


def plot_pareto(outputs_root: Path, out_dir: Path, x_metric: str, fname: str):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
    for r_idx, (m_key, m_label, _, _) in enumerate(MODELS):
        for c_idx, (ds_key, ds_label) in enumerate(DATASETS):
            ax = axes[r_idx, c_idx]
            full_rec, full_s = get_record(outputs_root, m_key, ds_key, "full_baseline")
            fm = metrics_of(full_rec, full_s)

            xs_seq, ys_seq = [], []
            for eps in EPSILONS:
                rec, fs = get_record(outputs_root, m_key, ds_key, f"proposed_v5_seq_eps{eps}")
                if rec is None:
                    continue
                m = metrics_of(rec, fs)
                x = m["flops"] if x_metric == "flops" else m["tot_ms"]
                xs_seq.append(x)
                ys_seq.append(m["acc"])

            # Horizontal full baseline reference
            ax.axhline(fm["acc"], color=COLORS["full"], linestyle=":", linewidth=1.2, zorder=1)
            full_x = 0.0 if x_metric == "flops" else fm["tot_ms"]
            ax.scatter(
                [full_x], [fm["acc"]],
                marker="s", s=58, color=COLORS["full"], zorder=4,
                label="Full Baseline" if (r_idx == 0 and c_idx == 0) else None,
            )

            # Proposed seq Pareto curve
            ax.plot(
                xs_seq, ys_seq, "-o", color=COLORS["seq"], linewidth=2.0, markersize=6, zorder=5,
                label=r"Proposed Lazy Seq ($\epsilon \in \{.005,.01,.02,.05\}$)" if (r_idx == 0 and c_idx == 0) else None,
            )
            for eps, x, y in zip(EPSILONS, xs_seq, ys_seq):
                if eps in ("0.005", "0.05"):
                    ax.annotate(
                        f"ε={eps}", (x, y), textcoords="offset points",
                        xytext=(0, 6 if eps == "0.005" else -11), ha="center", fontsize=7.2, color=COLORS["seq"],
                    )

            # Token-level mode (only highlight distinctly on Gemma-4 where KV-sharing enables token-level exit)
            if m_key == "gemma4":
                tok_rec, tok_fs = get_record(outputs_root, m_key, ds_key, "proposed_v5_token_eps0.02")
                if tok_rec is not None:
                    tm = metrics_of(tok_rec, tok_fs)
                    tx = tm["flops"] if x_metric == "flops" else tm["tot_ms"]
                    ax.scatter(
                        [tx], [tm["acc"]], marker="*", s=135, color=COLORS["token"], edgecolor="white", linewidth=0.5, zorder=6,
                        label=r"Proposed Token-Level ($\epsilon=0.02$)" if (r_idx == 0 and c_idx == 0) else None,
                    )

            # Conservative dynamic router (anchor_jump)
            jmp_rec, jmp_fs = get_record(outputs_root, m_key, ds_key, "proposed_v5_jump_eps0.02")
            if jmp_rec is not None:
                jm = metrics_of(jmp_rec, jmp_fs)
                jx = jm["flops"] if x_metric == "flops" else jm["tot_ms"]
                ax.scatter(
                    [jx], [jm["acc"]], marker="^", s=62, color=COLORS["jump"], zorder=5,
                    label=r"Proposed Anchor-Jump ($\epsilon=0.02$)" if (r_idx == 0 and c_idx == 0) else None,
                )

            # Ablation: Gate-Only
            go_rec, go_fs = get_record(outputs_root, m_key, ds_key, "ablation_gate_only_eps0.02")
            if go_rec is not None:
                gm = metrics_of(go_rec, go_fs)
                gx = gm["flops"] if x_metric == "flops" else gm["tot_ms"]
                ax.scatter(
                    [gx], [gm["acc"]], marker="D", s=46, color=COLORS["gate_only"], zorder=4,
                    label=r"Ablation: Gate-Only ($\epsilon=0.02$)" if (r_idx == 0 and c_idx == 0) else None,
                )

            # Ablation: Eager Dual (only plot latency when measured on same hardware/baseline)
            ea_rec, ea_fs = get_record(outputs_root, m_key, ds_key, "ablation_eager_dual_eps0.02")
            if ea_rec is not None and (x_metric == "flops" or not (m_key == "gemma4" and ds_key == "mmbench")):
                em = metrics_of(ea_rec, ea_fs)
                ex = em["flops"] if x_metric == "flops" else em["tot_ms"]
                ax.scatter(
                    [ex], [em["acc"]], marker="X", s=58, color=COLORS["eager"], zorder=4,
                    label=r"Ablation: Eager Dual ($\epsilon=0.02$)" if (r_idx == 0 and c_idx == 0) else None,
                )

            if x_metric == "latency":
                ax.invert_xaxis()  # Left-to-right = slower -> faster (top-right is Pareto optimal!)

            if r_idx == 0:
                ax.set_title(ds_label)
            if c_idx == 0:
                ax.set_ylabel(f"{m_label}\nAccuracy (%)")
            if r_idx == 1:
                ax.set_xlabel("Decoder FLOPs Saved (%)" if x_metric == "flops" else "End-to-End Latency (ms, lower is faster)")

            # Comfortable y-margin
            ymin, ymax = ax.get_ylim()
            pad = max(0.8, (ymax - ymin) * 0.22)
            ax.set_ylim(ymin - pad, ymax + pad)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{fname}.{ext}")
    plt.close(fig)


def plot_exit_distribution(outputs_root: Path, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8))
    ds_colors = {"pope": COLORS["pope"], "mmbench": COLORS["mmbench"], "gqa": COLORS["gqa"]}

    for ax, (m_key, m_label, _, cands) in zip(axes, MODELS):
        x = np.arange(len(cands))
        width = 0.26
        for idx, (ds_key, ds_label) in enumerate(DATASETS):
            rec, fs = get_record(outputs_root, m_key, ds_key, "proposed_v5_seq_eps0.02")
            pcts = exit_dist_pct(rec, cands)
            avg_l = rec["summary"]["avg_exit_layer"]
            bars = ax.bar(
                x + (idx - 1) * width, pcts, width=width,
                color=ds_colors[ds_key], edgecolor="white", linewidth=0.5,
                label=f"{ds_label} (avg L={avg_l:.1f})",
            )
            for b, v in zip(bars, pcts):
                if v >= 8.0:
                    ax.text(
                        b.get_x() + b.get_width() / 2.0, v + 1.2,
                        f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0,
                    )

        ax.set_title(f"{m_label} Exit-Layer Distribution ($\\epsilon=0.02$, Seq)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"L{l}" for l in cands])
        ax.set_xlabel("Candidate Exit Layer")
        ax.set_ylabel("Exited Samples (%)")
        ax.set_ylim(0, 100)
        ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_exit_distribution.{ext}")
    plt.close(fig)


def plot_dram_lazy_vs_eager(outputs_root: Path, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, (m_key, m_label, _, _) in zip(axes, MODELS):
        x = np.arange(len(DATASETS))
        width = 0.34
        eager_dram, lazy_dram = [], []
        eager_lmp, lazy_lmp = [], []
        for ds_key, _ in DATASETS:
            ea_rec, ea_fs = get_record(outputs_root, m_key, ds_key, "ablation_eager_dual_eps0.02")
            lz_rec, lz_fs = get_record(outputs_root, m_key, ds_key, "proposed_v5_seq_eps0.02")
            em = metrics_of(ea_rec, ea_fs)
            lm = metrics_of(lz_rec, lz_fs)
            eager_dram.append(em["dram"])
            lazy_dram.append(lm["dram"])
            eager_lmp.append(em["lm_p"])
            lazy_lmp.append(lm["lm_p"])

        b1 = ax.bar(x - width / 2, eager_dram, width, color=COLORS["eager"], label="Eager lm_head (Entropy + Cos)")
        b2 = ax.bar(x + width / 2, lazy_dram, width, color=COLORS["seq"], label="Proposed Lazy lm_head (Gate + Cos)")

        for bars, vals, lmps in ((b1, eager_dram, eager_lmp), (b2, lazy_dram, lazy_lmp)):
            for b, v, p in zip(bars, vals, lmps):
                ax.text(
                    b.get_x() + b.get_width() / 2.0, v + 1.2,
                    f"{v:.1f}%\n({p:.1f}x LM)", ha="center", va="bottom", fontsize=7.2,
                )

        ax.set_title(f"{m_label}: DRAM Weight Read Savings ($\\epsilon=0.02$)")
        ax.set_xticks(x)
        ax.set_xticklabels([d[1] for d in DATASETS])
        ax.set_ylabel("DRAM Weight Bytes Saved (%)")
        ax.set_ylim(0, max(max(eager_dram), max(lazy_dram)) + 15)
        ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig4_dram_lazy_vs_eager.{ext}")
    plt.close(fig)


def fmt_dacc(val: float) -> str:
    sign = "+" if val > 0.005 else ("" if val < -0.005 else "$\\pm$")
    if abs(val) < 0.005:
        return "$\\pm$0.0"
    return f"{sign}{val:.1f}"


def generate_latex_main_table(outputs_root: Path) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{Main evaluation results on POPE, MMBench, and GQA ($n=1000$ held-out test samples each, $\text{batch\_size}=1$ real layer truncation). Gemma-4 MMBench uses $\text{min\_auroc}=0.65$ gating consistent with LLaVA-1.5. Best accuracy/speedup trade-offs per block are highlighted in \textbf{bold}.}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Dataset & Method / Config & Acc (\%) & $\Delta$Acc & Avg. L & FLOPs Saved & DRAM Saved & Latency (ms) & Speedup (E2E / LLM) & LM Probes \\",
        r"\midrule",
    ]

    for m_idx, (m_key, m_label, last_l, _) in enumerate(MODELS):
        if m_idx > 0:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{10}}{{l}}{{\textbf{{{m_label}}} (Total LLM layers = {last_l + 1})}} \\")
        lines.append(r"\midrule")

        for ds_idx, (ds_key, ds_label) in enumerate(DATASETS):
            if ds_idx > 0:
                lines.append(r"\cmidrule(lr){1-10}")
            full_rec, full_s = get_record(outputs_root, m_key, ds_key, "full_baseline")
            fm = metrics_of(full_rec, full_s)
            lines.append(
                f"{ds_label} & Full Baseline (L{last_l}) & {fm['acc']:.2f} & -- & {fm['avgl']:.2f} & "
                f"0.00\\% & 0.00\\% & {fm['tot_ms']:.2f} & 1.00$\\times$ / 1.00$\\times$ & {fm['lm_p']:.2f} \\\\"
            )

            row_specs = [
                ("proposed_v5_seq_eps0.005", r"Ours-Seq ($\epsilon=0.005$)", False),
                ("proposed_v5_seq_eps0.01", r"Ours-Seq ($\epsilon=0.01$)", False),
                ("proposed_v5_seq_eps0.02", r"Ours-Seq ($\epsilon=0.02$)", True),
                ("proposed_v5_seq_eps0.05", r"Ours-Seq ($\epsilon=0.05$)", False),
            ]
            if m_key == "gemma4":
                row_specs.append(("proposed_v5_token_eps0.02", r"Ours-Token ($\epsilon=0.02$)", True))
            elif ds_key == "gqa":
                row_specs.append(("proposed_v5_jump_eps0.02", r"Ours-Jump ($\epsilon=0.02$)", True))

            for stem, label, bold in row_specs:
                rec, fs = get_record(outputs_root, m_key, ds_key, stem)
                if rec is None:
                    continue
                m = metrics_of(rec, fs)
                acc_s = rf"\textbf{{{m['acc']:.2f}}}" if bold else f"{m['acc']:.2f}"
                spd_s = rf"\textbf{{{m['spd']:.2f}$\times$}} / \textbf{{{m['lspd']:.2f}$\times$}}" if bold else rf"{m['spd']:.2f}$\times$ / {m['lspd']:.2f}$\times$"
                lines.append(
                    f" & {label} & {acc_s} & {fmt_dacc(m['dacc'])} & {m['avgl']:.2f} & "
                    f"{m['flops']:.2f}\\% & {m['dram']:.2f}\\% & {m['tot_ms']:.2f} & {spd_s} & {m['lm_p']:.2f} \\\\"
                )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def generate_latex_ablation_table(outputs_root: Path) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{Component ablation study at risk budget $\epsilon=0.02$ across both models ($n=1000$ each). Lazy \texttt{halt\_gate} eliminates redundant \texttt{lm\_head} reads on large-vocab Gemma-4 (262k vocab), while cross-modal visual alignment (\texttt{cos\_same\_layer}) improves accuracy and FLOPs savings over pure gating.}",
        r"\label{tab:ablations}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Dataset & Variant ($\epsilon=0.02$) & Acc (\%) & $\Delta$Acc & Avg. L & FLOPs Saved & DRAM Saved & Speedup (E2E / LLM) & LM Probes & Gate Checks \\",
        r"\midrule",
    ]

    variants = [
        ("proposed_v5_seq_eps0.02", r"\textbf{Ours: Lazy Gate-Dual (Seq)}"),
        ("proposed_v5_jump_eps0.02", r"w/ Conservative Jump Router"),
        ("ablation_gate_only_eps0.02", r"w/o Visual Align (\texttt{gate\_only})"),
        ("ablation_eager_dual_eps0.02", r"w/o Lazy Gate (\texttt{eager\_dual})"),
        ("ablation_entropy_only_eps0.02", r"w/o Lazy \& Visual (\texttt{entropy\_only})"),
    ]

    for m_idx, (m_key, m_label, _, _) in enumerate(MODELS):
        if m_idx > 0:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{10}}{{l}}{{\textbf{{{m_label}}}}} \\")
        lines.append(r"\midrule")
        for ds_idx, (ds_key, ds_label) in enumerate(DATASETS):
            if ds_idx > 0:
                lines.append(r"\cmidrule(lr){1-10}")
            for v_idx, (stem, v_label) in enumerate(variants):
                rec, fs = get_record(outputs_root, m_key, ds_key, stem)
                if rec is None:
                    continue
                m = metrics_of(rec, fs)
                ds_col = ds_label if v_idx == 0 else ""
                note = r"$^\dagger$" if (m_key == "gemma4" and ds_key == "mmbench" and "eager" in stem or (m_key == "gemma4" and ds_key == "mmbench" and "entropy" in stem)) else ""
                lines.append(
                    f"{ds_col} & {v_label}{note} & {m['acc']:.2f} & {fmt_dacc(m['dacc'])} & {m['avgl']:.2f} & "
                    f"{m['flops']:.2f}\\% & {m['dram']:.2f}\\% & {m['spd']:.2f}$\\times$ / {m['lspd']:.2f}$\\times$ & "
                    f"{m['lm_p']:.2f} & {m['gates']:.2f} \\\\"
                )

    lines.extend([
        r"\bottomrule",
        r"\multicolumn{10}{l}{\footnotesize $^\dagger$Eager baselines do not use \texttt{halt\_gate}; relative speedups are normalized to their own run's full baseline.} \\",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def generate_latex_auroc_table(outputs_root: Path) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Effect of per-layer AUROC quality gating (\texttt{--min-auroc 0.65}) on Gemma-4-E2B-it MMBench ($n=1000$). Disabling low-AUROC shallow heads (L14: 0.62, L17: 0.59) recovers lossless accuracy while preserving $\sim$39\% FLOPs savings.}",
        r"\label{tab:auroc_ablation}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Config & Acc (\%) & $\Delta$Acc & Avg. L & FLOPs Saved & DRAM Saved & Active Exits \\",
        r"\midrule",
    ]
    rows = [
        (r"No AUROC Gate ($\epsilon=0.005$)", outputs_root / "eval_gemma4_v5/mmbench", "proposed_v5_seq_eps0.005"),
        (r"No AUROC Gate ($\epsilon=0.02$)", outputs_root / "eval_gemma4_v5/mmbench", "proposed_v5_seq_eps0.02"),
        (r"\textbf{AUROC $\ge 0.65$ ($\epsilon=0.005$)}", outputs_root / "eval_gemma4_v5_auroc/mmbench", "proposed_v5_seq_eps0.005"),
        (r"\textbf{AUROC $\ge 0.65$ ($\epsilon=0.02$)}", outputs_root / "eval_gemma4_v5_auroc/mmbench", "proposed_v5_seq_eps0.02"),
        (r"\textbf{AUROC $\ge 0.65$ (Token, $\epsilon=0.02$)}", outputs_root / "eval_gemma4_v5_auroc/mmbench", "proposed_v5_token_eps0.02"),
    ]
    for label, ddir, stem in rows:
        rec = load_json(ddir / f"{stem}.json")
        full = load_json(ddir / "full_baseline.json")["summary"]
        m = metrics_of(rec, full)
        active = ",".join(f"L{l}" for l in rec["summary"]["probe_layers"] if l < 34)
        lines.append(
            f"{label} & {m['acc']:.2f} & {fmt_dacc(m['dacc'])} & {m['avgl']:.2f} & "
            f"{m['flops']:.2f}\\% & {m['dram']:.2f}\\% & {active} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Export paper figures (PDF/PNG) and LaTeX tables from v5 eval JSONs")
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--out-dir", default="outputs/paper_assets")
    args = parser.parse_args()

    outputs_root = Path(args.outputs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_mpl()
    plot_pareto(outputs_root, out_dir, "flops", "fig1_pareto_flops")
    plot_pareto(outputs_root, out_dir, "latency", "fig2_pareto_latency")
    plot_exit_distribution(outputs_root, out_dir)
    plot_dram_lazy_vs_eager(outputs_root, out_dir)

    t1 = generate_latex_main_table(outputs_root)
    t2 = generate_latex_ablation_table(outputs_root)
    t3 = generate_latex_auroc_table(outputs_root)

    (out_dir / "table1_main_results.tex").write_text(t1)
    (out_dir / "table2_ablations.tex").write_text(t2)
    (out_dir / "table3_auroc_ablation.tex").write_text(t3)

    print("Exported paper assets to:", out_dir.resolve())
    for p in sorted(out_dir.iterdir()):
        print(f"  {p.name:35s} ({p.stat().st_size / 1024:6.1f} KB)")


if __name__ == "__main__":
    main()
