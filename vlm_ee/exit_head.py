import torch
import torch.nn as nn


class BottleneckExitHead(nn.Module):
    """Lightweight decoupled exit adapter (v3):
    1) RMSNorm (initialized from backbone final norm)
    2) Multi-head low-rank Visual Cross-Attention (default 4 heads, dim=512) so shallow/mid layers
       can simultaneously attend to multiple visual regions (objects, spatial relations, OCR text)
    3) Low-rank residual bottleneck MLP (default dim=1024) projecting into final-layer RMSNorm space
    4) Tiny Halt Gate predicting P(top1 agrees with final layer | u_l) for Lazy lm_head evaluation.
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int = 1024,
        vis_attn_dim: int = 512,
        vis_num_heads: int = 4,
        gate_hidden_dim: int = 256,
        use_vis_fusion: bool = True,
        use_halt_gate: bool = True,
        eps: float = 1e-6,
        base_norm_weight: torch.Tensor | None = None,
    ):
        super().__init__()
        if use_vis_fusion and vis_attn_dim % vis_num_heads != 0:
            raise ValueError(f"vis_attn_dim ({vis_attn_dim}) must be divisible by vis_num_heads ({vis_num_heads})")

        self.hidden_size = hidden_size
        self.bottleneck_dim = bottleneck_dim
        self.vis_attn_dim = vis_attn_dim
        self.vis_num_heads = vis_num_heads
        self.vis_head_dim = vis_attn_dim // max(1, vis_num_heads)
        self.gate_hidden_dim = gate_hidden_dim
        self.use_vis_fusion = use_vis_fusion
        self.use_halt_gate = use_halt_gate
        self.eps = eps

        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        if base_norm_weight is not None:
            self.norm.weight.data.copy_(base_norm_weight.detach().to(self.norm.weight.dtype))

        if use_vis_fusion:
            self.vis_norm = nn.RMSNorm(hidden_size, eps=eps)
            self.vis_q = nn.Linear(hidden_size, vis_attn_dim, bias=False)
            self.vis_k = nn.Linear(hidden_size, vis_attn_dim, bias=False)
            self.vis_v = nn.Linear(hidden_size, vis_attn_dim, bias=False)
            self.vis_out = nn.Linear(vis_attn_dim, hidden_size, bias=False)
            nn.init.zeros_(self.vis_out.weight)

        self.down = nn.Linear(hidden_size, bottleneck_dim, bias=False)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, hidden_size, bias=False)
        nn.init.zeros_(self.up.weight)

        if use_halt_gate:
            self.halt_gate = nn.Sequential(
                nn.Linear(hidden_size, gate_hidden_dim),
                nn.GELU(),
                nn.Linear(gate_hidden_dim, 1),
            )

    def weight_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())

    def compute_vis_kv(self, vis_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-project visual tokens (N_vis, D) -> (K, V) of shape (H, N_vis, head_dim)."""
        n_vis = vis_tokens.shape[0]
        vn = self.vis_norm(vis_tokens)
        k = self.vis_k(vn).view(n_vis, self.vis_num_heads, self.vis_head_dim).transpose(0, 1).contiguous()
        v = self.vis_v(vn).view(n_vis, self.vis_num_heads, self.vis_head_dim).transpose(0, 1).contiguous()
        return k, v

    def _apply_vis_cross_attn(
        self,
        h: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = h.shape
        h_flat = h.reshape(-1, self.hidden_size)
        n_q = h_flat.shape[0]
        q = self.vis_q(h_flat).view(n_q, self.vis_num_heads, self.vis_head_dim).transpose(0, 1)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.vis_head_dim ** -0.5)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(attn, v).transpose(0, 1).reshape(n_q, self.vis_attn_dim)
        return h + self.vis_out(ctx).view(orig_shape)

    def forward(
        self,
        hidden_states: torch.Tensor,
        vis_tokens: torch.Tensor | None = None,
        vis_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = self.norm(hidden_states)
        if self.use_vis_fusion and (vis_kv is not None or (vis_tokens is not None and vis_tokens.numel() > 0)):
            k, v = vis_kv if vis_kv is not None else self.compute_vis_kv(vis_tokens)
            h = self._apply_vis_cross_attn(h, k, v)
        return h + self.up(self.act(self.down(h)))

    def predict_halt_prob(self, u: torch.Tensor) -> float:
        if not self.use_halt_gate:
            return -1.0
        logit = self.halt_gate(u).squeeze()
        return float(torch.sigmoid(logit.float()).item())

    def forward_batched(
        self,
        h_ans: torch.Tensor,
        vis_tokens_per_sample: list[torch.Tensor],
        b_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Batched training forward supporting variable visual token counts per sample."""
        h = self.norm(h_ans)
        if self.use_vis_fusion and vis_tokens_per_sample:
            vis_delta = torch.zeros_like(h)
            for b, vtoks in enumerate(vis_tokens_per_sample):
                if vtoks is None or vtoks.numel() == 0:
                    continue
                mask_b = b_idx == b
                if not mask_b.any():
                    continue
                k, v = self.compute_vis_kv(vtoks)
                h_b = h[mask_b]
                n_q = h_b.shape[0]
                q = self.vis_q(h_b).view(n_q, self.vis_num_heads, self.vis_head_dim).transpose(0, 1)
                scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.vis_head_dim ** -0.5)
                attn = torch.softmax(scores, dim=-1).to(v.dtype)
                ctx = torch.matmul(attn, v).transpose(0, 1).reshape(n_q, self.vis_attn_dim)
                vis_delta[mask_b] = self.vis_out(ctx)
            h = h + vis_delta

        u = h + self.up(self.act(self.down(h)))
        halt_logits = self.halt_gate(u.detach()).squeeze(-1) if self.use_halt_gate else None
        return u, halt_logits


def save_exit_heads(heads: dict[int, BottleneckExitHead], path: str, meta: dict | None = None) -> None:
    first = next(iter(heads.values()))
    layer_configs = {
        str(k): {
            "bottleneck_dim": v.bottleneck_dim,
            "vis_attn_dim": v.vis_attn_dim,
            "vis_num_heads": v.vis_num_heads,
            "gate_hidden_dim": v.gate_hidden_dim,
            "use_vis_fusion": v.use_vis_fusion,
            "use_halt_gate": v.use_halt_gate,
            "eps": v.eps,
        }
        for k, v in heads.items()
    }
    payload = {
        "version": 4,
        "hidden_size": first.hidden_size,
        "bottleneck_dim": first.bottleneck_dim,
        "vis_attn_dim": first.vis_attn_dim,
        "vis_num_heads": first.vis_num_heads,
        "gate_hidden_dim": first.gate_hidden_dim,
        "use_vis_fusion": first.use_vis_fusion,
        "use_halt_gate": first.use_halt_gate,
        "eps": first.eps,
        "layers": sorted(heads.keys()),
        "layer_configs": layer_configs,
        "state_dict": {
            str(k): {pn: pv.detach().cpu() for pn, pv in v.state_dict().items()}
            for k, v in heads.items()
        },
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_exit_heads(
    path: str,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[int, BottleneckExitHead]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    version = ckpt.get("version", 1)
    default_vis = ckpt.get("use_vis_fusion", version >= 2)
    default_gate = ckpt.get("use_halt_gate", version >= 2)
    default_vdim = ckpt.get("vis_attn_dim", 256)
    default_vheads = ckpt.get("vis_num_heads", 1)
    default_gdim = ckpt.get("gate_hidden_dim", 128)
    layer_cfgs = ckpt.get("layer_configs", {})
    heads = {}
    for k_str, sd in ckpt["state_dict"].items():
        lc = layer_cfgs.get(k_str, {})
        head = BottleneckExitHead(
            hidden_size=ckpt["hidden_size"],
            bottleneck_dim=lc.get("bottleneck_dim", ckpt["bottleneck_dim"]),
            vis_attn_dim=lc.get("vis_attn_dim", default_vdim),
            vis_num_heads=lc.get("vis_num_heads", default_vheads),
            gate_hidden_dim=lc.get("gate_hidden_dim", default_gdim),
            use_vis_fusion=lc.get("use_vis_fusion", default_vis),
            use_halt_gate=lc.get("use_halt_gate", default_gate),
            eps=lc.get("eps", ckpt.get("eps", 1e-6)),
        )
        head.load_state_dict(sd)
        heads[int(k_str)] = head.to(device=device, dtype=dtype).eval()
    return heads
