import math
from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class ExitSignals:
    top1_id: int
    top1_prob: float
    margin: float
    norm_entropy: float       # full-vocab normalized entropy in [0, 1]
    topk_entropy: float       # top-k normalized entropy in [0, 1]
    cos_attn_layer: float     # attention-weighted foreground visual cosine alignment
    cos_same_layer: float     # uniform mean same-layer visual cosine alignment
    cos_proj_global: float    # layer-0 projected global visual cosine alignment
    vis_attn_mass: float      # fraction of last-token attention mass on visual tokens
    halt_prob: float = -1.0   # learned halt-gate agreement probability P(agree | u_l) in [0, 1]


@torch.no_grad()
def compute_cos_signals(
    h_last: torch.Tensor,
    v_global: torch.Tensor | None,
    v_layer_mean: torch.Tensor | None,
    v_layer_attn: torch.Tensor | None = None,
) -> tuple[float, float, float]:
    """Compute cross-modal cosine alignments without invoking lm_head."""
    h_f = h_last.float().unsqueeze(0)
    cos_proj = (
        F.cosine_similarity(h_f, v_global.float().unsqueeze(0)).item()
        if v_global is not None
        else 0.0
    )
    cos_same = (
        F.cosine_similarity(h_f, v_layer_mean.float().unsqueeze(0)).item()
        if v_layer_mean is not None
        else cos_proj
    )
    cos_attn = (
        F.cosine_similarity(h_f, v_layer_attn.float().unsqueeze(0)).item()
        if v_layer_attn is not None
        else cos_same
    )
    return cos_attn, cos_same, cos_proj


@torch.no_grad()
def compute_exit_signals(
    logits_last: torch.Tensor,
    h_last: torch.Tensor,
    v_global: torch.Tensor | None,
    v_layer_mean: torch.Tensor | None,
    v_layer_attn: torch.Tensor | None = None,
    vis_attn_mass: float = 0.0,
    halt_prob: float = -1.0,
    topk: int = 64,
) -> ExitSignals:
    logits_f = logits_last.float()
    vocab_size = logits_f.numel()

    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum().item()
    norm_entropy = entropy / math.log(vocab_size)

    k = min(topk, vocab_size)
    top_vals, top_idx = torch.topk(logits_f, k=k, dim=-1)
    top_log_p = F.log_softmax(top_vals, dim=-1)
    top_p = top_log_p.exp()
    topk_entropy = -(top_p * top_log_p).sum().item() / math.log(k)

    full_top2 = probs[top_idx[:2]]
    top1_id = int(top_idx[0].item())
    top1_prob = float(full_top2[0].item())
    margin = float((full_top2[0] - full_top2[1]).item())

    cos_attn, cos_same, cos_proj = compute_cos_signals(h_last, v_global, v_layer_mean, v_layer_attn)

    return ExitSignals(
        top1_id=top1_id,
        top1_prob=top1_prob,
        margin=margin,
        norm_entropy=norm_entropy,
        topk_entropy=topk_entropy,
        cos_attn_layer=cos_attn,
        cos_same_layer=cos_same,
        cos_proj_global=cos_proj,
        vis_attn_mass=float(vis_attn_mass),
        halt_prob=float(halt_prob),
    )


def get_cos_by_type(
    cos_attn: float,
    cos_same: float,
    cos_proj: float,
    cos_type: str = "same_layer",
) -> float:
    if cos_type == "attn_layer":
        return cos_attn
    if cos_type == "same_layer":
        return cos_same
    if cos_type == "proj_global":
        return cos_proj
    raise ValueError(f"Unknown cos_type: {cos_type}")


def get_entropy_and_cos(
    signals: ExitSignals,
    entropy_type: str = "norm",
    cos_type: str = "same_layer",
) -> tuple[float, float]:
    h_val = signals.norm_entropy if entropy_type == "norm" else signals.topk_entropy
    s_val = get_cos_by_type(
        signals.cos_attn_layer, signals.cos_same_layer, signals.cos_proj_global, cos_type=cos_type
    )
    return h_val, s_val


def should_exit_from_gate(
    halt_prob: float,
    cos_val: float,
    layer_idx: int | None = None,
    mode: str = "gate_dual",
    tau_g: float = 0.70,
    tau_s: float = 0.25,
    layer_thresholds: dict[int, dict[str, float]] | None = None,
) -> bool:
    """Lazy lm_head decision evaluated BEFORE touching lm_head weights."""
    if halt_prob < 0.0:
        return False
    if layer_thresholds is not None and layer_idx is not None:
        if layer_idx not in layer_thresholds:
            return False
        th = layer_thresholds[layer_idx]
        tau_g = th.get("tau_g", tau_g)
        tau_s = th.get("tau_s", tau_s)
    if tau_g > 1.0:
        return False
    if mode == "gate_only":
        return halt_prob >= tau_g
    if mode == "gate_dual":
        return (halt_prob >= tau_g) and (cos_val >= tau_s)
    raise ValueError(f"Invalid gate mode: {mode}")


def should_exit(
    signals: ExitSignals,
    layer_idx: int | None = None,
    mode: str = "dual",
    tau_h: float = 0.15,
    tau_s: float = 0.25,
    tau_g: float = 0.70,
    entropy_type: str = "norm",
    cos_type: str = "same_layer",
    weight_h: float = 0.6,
    tau_fused: float = 0.70,
    layer_thresholds: dict[int, dict[str, float]] | None = None,
) -> bool:
    if layer_thresholds is not None and layer_idx is not None:
        if layer_idx not in layer_thresholds:
            return False
        th = layer_thresholds[layer_idx]
        tau_h = th.get("tau_h", tau_h)
        tau_s = th.get("tau_s", tau_s)
        tau_g = th.get("tau_g", tau_g)

    h_val, s_val = get_entropy_and_cos(signals, entropy_type=entropy_type, cos_type=cos_type)

    if mode == "gate_only":
        return signals.halt_prob >= tau_g
    if mode == "gate_dual":
        return (signals.halt_prob >= tau_g) and (s_val >= tau_s)
    if mode == "entropy_only":
        return h_val <= tau_h
    if mode == "cos_only":
        return s_val >= tau_s
    if mode == "dual":
        return (h_val <= tau_h) and (s_val >= tau_s)
    if mode == "weighted":
        s_norm = 0.5 * (s_val + 1.0)
        score = weight_h * (1.0 - h_val) + (1.0 - weight_h) * s_norm
        return score >= tau_fused
    raise ValueError(f"Unknown exit criterion mode: {mode}")
