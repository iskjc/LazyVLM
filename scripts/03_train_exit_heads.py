import argparse
import math
import os
import sys
import time
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlm_ee.adapter import load_adapter
from vlm_ee.datasets import load_llava_instruct
from vlm_ee.exit_head import BottleneckExitHead, load_exit_heads, save_exit_heads


def _load_batch_pairs(chunk):
    pairs = []
    for it in chunk:
        try:
            with Image.open(it.image_path) as im:
                pairs.append((im.convert("RGB"), it.turns))
        except OSError as e:
            print(f"[Warn] Skipping unreadable image {it.image_path}: {e}")
    return pairs


def full_denom_topk_kl(
    z_student: torch.Tensor,
    z_teacher: torch.Tensor,
    weights: torch.Tensor | None = None,
    topk: int = 2048,
    temp: float = 2.0,
    chunk_tokens: int = 256,
) -> torch.Tensor:
    """Exact full-denominator Top-K KL divergence with per-token importance weights,
    chunked over tokens to bound peak VRAM on large batches."""
    n_tok = z_student.shape[0]
    k = min(topk, z_teacher.shape[-1])
    total_kl = 0.0
    total_w = 0.0

    for s in range(0, n_tok, chunk_tokens):
        e = min(n_tok, s + chunk_tokens)
        zt = z_teacher[s:e]
        zs = z_student[s:e]
        with torch.no_grad():
            zt_s = zt.float() / temp
            top_vals_t, top_idx = torch.topk(zt_s, k=k, dim=-1)
            lse_t = torch.logsumexp(zt_s, dim=-1, keepdim=True)
            log_p_t = top_vals_t - lse_t
            p_t = log_p_t.exp()

        zs_s = zs.float() / temp
        lse_s = torch.logsumexp(zs_s, dim=-1, keepdim=True)
        zs_top = torch.gather(zs_s, dim=-1, index=top_idx)
        log_p_s_full = zs_top - lse_s
        kl_per_tok = (p_t * (log_p_t - log_p_s_full)).sum(dim=-1)
        if weights is not None:
            wc = weights[s:e]
            total_kl = total_kl + (kl_per_tok * wc).sum()
            total_w = total_w + float(wc.sum().item())
        else:
            total_kl = total_kl + kl_per_tok.sum()
            total_w = total_w + (e - s)

    return (total_kl / max(1e-6, total_w)) * (temp * temp)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.05,
):
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 10 else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_gate_finetune(args, cfg, adapter):
    """Freeze u_student weights and calibrate ONLY halt_gate on unseen held-out mix665k samples,
    eliminating train-set optimism bias in halt_prob."""
    heads = load_exit_heads(args.gate_finetune_ckpt, device=adapter.device, dtype=adapter.dtype)
    target_layers = sorted(heads.keys())
    target_set = set(target_layers)

    gate_params = []
    for h in heads.values():
        h.requires_grad_(False)
        h.eval()
        if h.use_halt_gate:
            h.halt_gate.requires_grad_(True)
            h.halt_gate.train()
            gate_params.extend(h.halt_gate.parameters())

    if not gate_params:
        raise RuntimeError(f"Checkpoint {args.gate_finetune_ckpt} has no halt_gate parameters to calibrate.")

    ds_cfg = cfg["datasets"]
    items = load_llava_instruct(
        json_path=ds_cfg["llava_instruct_json"],
        coco_train2017=ds_cfg["coco_train2017"],
        data_root=ds_cfg["data_root"],
        num_samples=args.gate_cal_samples,
        skip_samples=args.gate_cal_skip,
        max_turns=args.max_turns,
        short_ratio=args.short_ratio,
        yn_ratio=args.yn_ratio,
        mcq_ratio=args.mcq_ratio,
        seed=args.seed,
    )
    print(
        f"[Gate Calib] Fine-tuning halt_gate only on {len(items)} unseen samples "
        f"(skip={args.gate_cal_skip}, layers={target_layers}, bs={args.batch_size}, accum={args.grad_accum})"
    )

    num_batches = (len(items) + args.batch_size - 1) // args.batch_size
    total_steps = max(1, num_batches // args.grad_accum)
    optimizer = torch.optim.AdamW(gate_params, lr=args.gate_lr, weight_decay=args.weight_decay)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_steps, warmup_ratio=0.05, min_lr_ratio=args.min_lr_ratio
    )

    running_gt = {l: 0.0 for l in target_layers}
    running_ag = {l: 0.0 for l in target_layers}
    valid_batches = 0
    log_batches = 0
    seen = 0
    t0 = time.perf_counter()
    optimizer.zero_grad()

    for b_start in range(0, len(items), args.batch_size):
        chunk = items[b_start : b_start + args.batch_size]
        seen += len(chunk)
        batch_pairs = _load_batch_pairs(chunk)
        if not batch_pairs:
            continue
        formatted = adapter.format_distill_batch(
            batch_pairs, max_seq_len=args.max_seq_len, first_tok_weight=args.first_tok_weight
        )
        if formatted is None:
            continue
        dev_inputs, b_idx, p_idx, tok_weights = formatted
        bsz = len(batch_pairs)
        w_norm = tok_weights / tok_weights.mean().clamp_min(1e-6)

        with torch.no_grad():
            ctx = adapter.prepare_prefill(dev_inputs)
            h = ctx.inputs_embeds
            vis_mask = ctx.vis_mask
            captured_h = {}
            captured_vis = {}
            for i in range(adapter.num_layers):
                h = adapter.run_layer(i, h, ctx)
                if i in target_set:
                    captured_h[i] = h[b_idx, p_idx, :].detach()
                    captured_vis[i] = (
                        [h[b][vis_mask[b]].detach() for b in range(bsz)] if vis_mask is not None else []
                    )
            h_final_ans = h[b_idx, p_idx, :].detach()
            teacher_top1 = adapter.project_from_normed(adapter.final_norm(h_final_ans)).argmax(dim=-1)

        for l in target_layers:
            head = heads[l]
            with torch.no_grad():
                u_student, _ = head.forward_batched(captured_h[l], captured_vis[l], b_idx)
                student_top1 = adapter.project_from_normed(u_student).argmax(dim=-1)
                agree = (student_top1 == teacher_top1).float()
                ag_pct = float((agree * w_norm).sum().item() / w_norm.sum().item()) * 100.0

            halt_logits = head.halt_gate(u_student.detach()).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(halt_logits.float(), agree, reduction="none")
            loss = (w_norm * bce).mean() / args.grad_accum
            loss.backward()

            running_gt[l] += float((w_norm * bce).mean().item())
            running_ag[l] += ag_pct

        valid_batches += 1
        log_batches += 1
        if valid_batches % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(gate_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if log_batches >= 25 or seen >= len(items):
            gt_str = " ".join(f"L{l}:{running_gt[l]/log_batches:.3f}" for l in target_layers)
            ag_str = " ".join(f"L{l}:{running_ag[l]/log_batches:.1f}%" for l in target_layers)
            print(f"[GateCal | {seen}/{len(items)} | {time.perf_counter()-t0:.1f}s] UnseenAgree({ag_str}) GateBCE({gt_str})")
            running_gt = {l: 0.0 for l in target_layers}
            running_ag = {l: 0.0 for l in target_layers}
            log_batches = 0

    if valid_batches % args.grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(gate_params, 1.0)
        optimizer.step()
        optimizer.zero_grad()

    out_path = args.out or args.gate_finetune_ckpt.replace(".pt", "_gatecal.pt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_exit_heads(heads, out_path, meta={"source_ckpt": args.gate_finetune_ckpt, "gate_cal_samples": args.gate_cal_samples, "gate_cal_skip": args.gate_cal_skip})
    print(f"Saved gate-calibrated exit heads to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Stage 2 (v4): High-capacity stratified self-distillation & gate calibration")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default="gemma4", choices=["gemma4", "llava15", "qwen2vl"])
    parser.add_argument("--exit-layers", type=int, nargs="*", default=None)
    parser.add_argument("--bottleneck-dim", type=int, default=1024)
    parser.add_argument("--shallow-bottleneck-dim", type=int, default=None, help="Larger bottleneck dim for shallowest heads")
    parser.add_argument("--num-shallow-heads", type=int, default=2, help="Number of shallowest heads using shallow-bottleneck-dim")
    parser.add_argument("--vis-attn-dim", type=int, default=512)
    parser.add_argument("--vis-num-heads", type=int, default=4)
    parser.add_argument("--gate-hidden-dim", type=int, default=256)
    parser.add_argument("--no-vis-fusion", action="store_true")
    parser.add_argument("--no-halt-gate", action="store_true")
    parser.add_argument("--num-samples", type=int, default=160000)
    parser.add_argument("--short-ratio", type=float, default=0.70)
    parser.add_argument("--yn-ratio", type=float, default=0.20)
    parser.add_argument("--mcq-ratio", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=None, help="Default: 8 for gemma4, 4 for 7B models")
    parser.add_argument("--eff-batch-size", type=int, default=32, help="Target effective batch size via grad_accum")
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--save-every-frac", type=float, default=0.5, help="Save intermediate ckpt every N epochs (e.g. 0.5 or 1.0)")
    parser.add_argument("--ckpt-dir", default=None, help="Directory for periodic epoch checkpoints")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--min-lr-ratio", type=float, default=0.02)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--temp", type=float, default=2.0)
    parser.add_argument("--feat-weight", type=float, default=1.0)
    parser.add_argument("--gate-weight", type=float, default=0.5)
    parser.add_argument("--first-tok-weight", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=None)
    # Post-selection unseen halt-gate calibration mode
    parser.add_argument("--gate-finetune-ckpt", default=None, help="If set, freeze u_student and calibrate halt_gate on unseen samples")
    parser.add_argument("--gate-cal-samples", type=int, default=10000)
    parser.add_argument("--gate-cal-skip", type=int, default=160000)
    parser.add_argument("--gate-lr", type=float, default=5e-4)
    args = parser.parse_args()

    if args.batch_size is None:
        args.batch_size = 8 if args.model == "gemma4" else 4
    if args.grad_accum is None:
        args.grad_accum = max(1, args.eff_batch_size // args.batch_size)

    torch.manual_seed(args.seed)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    adapter = load_adapter(args.model, cfg["models"][args.model], device=args.device)
    adapter.model.requires_grad_(False)

    if args.gate_finetune_ckpt:
        run_gate_finetune(args, cfg, adapter)
        return

    use_vis_fusion = not args.no_vis_fusion
    use_halt_gate = not args.no_halt_gate
    last_layer = adapter.num_layers - 1
    raw_cands = args.exit_layers or cfg["early_exit"]["candidate_layers"][args.model]
    target_layers = sorted(l for l in set(raw_cands) if 0 <= l < last_layer)

    shallow_set = set(target_layers[: args.num_shallow_heads]) if args.shallow_bottleneck_dim else set()
    head_bdims = {
        l: (args.shallow_bottleneck_dim if l in shallow_set else args.bottleneck_dim)
        for l in target_layers
    }

    print(
        f"Training BottleneckExitHeads v4 at layers {target_layers} "
        f"(model={args.model}, bs={args.batch_size}, accum={args.grad_accum}, eff_bs={args.batch_size*args.grad_accum}, "
        f"bdims={head_bdims}, vdim={args.vis_attn_dim}x{args.vis_num_heads}h, "
        f"topk={args.topk}, T={args.temp}, epochs={args.epochs})"
    )

    base_eps = float(getattr(adapter.lm.norm, "eps", getattr(adapter.lm.norm, "variance_epsilon", 1e-6)))
    base_w = adapter.lm.norm.weight
    heads = {
        l: BottleneckExitHead(
            adapter.hidden_size,
            bottleneck_dim=head_bdims[l],
            vis_attn_dim=args.vis_attn_dim,
            vis_num_heads=args.vis_num_heads,
            gate_hidden_dim=args.gate_hidden_dim,
            use_vis_fusion=use_vis_fusion,
            use_halt_gate=use_halt_gate,
            eps=base_eps,
            base_norm_weight=base_w,
        ).to(device=adapter.device, dtype=adapter.dtype).train()
        for l in target_layers
    }
    params = [p for h in heads.values() for p in h.parameters()]
    total_params = sum(p.numel() for p in params)
    mb_str = " ".join(f"L{l}:{heads[l].weight_bytes()/(1024*1024):.1f}MB" for l in target_layers)
    print(f"Total trainable exit-head params: {total_params:,} ({total_params / 1e6:.2f}M | {mb_str})")

    ds_cfg = cfg["datasets"]
    items = load_llava_instruct(
        json_path=ds_cfg["llava_instruct_json"],
        coco_train2017=ds_cfg["coco_train2017"],
        data_root=ds_cfg["data_root"],
        num_samples=args.num_samples,
        skip_samples=0,
        max_turns=args.max_turns,
        short_ratio=args.short_ratio,
        yn_ratio=args.yn_ratio,
        mcq_ratio=args.mcq_ratio,
        seed=args.seed,
    )

    num_batches = (len(items) + args.batch_size - 1) // args.batch_size
    total_steps = max(1, (num_batches * args.epochs) // args.grad_accum)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, total_steps=total_steps, warmup_ratio=args.warmup_ratio, min_lr_ratio=args.min_lr_ratio
    )

    ckpt_dir = args.ckpt_dir or f"outputs/checkpoints_v4/{args.model}"
    os.makedirs(ckpt_dir, exist_ok=True)
    save_interval_samples = max(args.batch_size, int(round(len(items) * args.save_every_frac)))

    target_set = set(target_layers)
    running_kl = {l: 0.0 for l in target_layers}
    running_gt = {l: 0.0 for l in target_layers}
    running_ag = {l: 0.0 for l in target_layers}
    valid_batches = 0
    log_batches = 0
    total_seen = 0
    next_save_at = save_interval_samples
    t0 = time.perf_counter()
    optimizer.zero_grad()

    for ep in range(args.epochs):
        ep_seen = 0
        # Deterministic per-epoch reshuffle so repeated epochs vary batch groupings
        gen = torch.Generator().manual_seed(args.seed + ep * 997)
        perm = torch.randperm(len(items), generator=gen).tolist()
        ep_items = [items[i] for i in perm]

        for b_start in range(0, len(ep_items), args.batch_size):
            chunk = ep_items[b_start : b_start + args.batch_size]
            ep_seen += len(chunk)
            total_seen += len(chunk)
            batch_pairs = _load_batch_pairs(chunk)
            if not batch_pairs:
                continue
            formatted = adapter.format_distill_batch(
                batch_pairs,
                max_seq_len=args.max_seq_len,
                first_tok_weight=args.first_tok_weight,
            )
            if formatted is None:
                continue
            dev_inputs, b_idx, p_idx, tok_weights = formatted
            bsz = len(batch_pairs)
            w_norm = tok_weights / tok_weights.mean().clamp_min(1e-6)

            with torch.no_grad():
                ctx = adapter.prepare_prefill(dev_inputs)
                h = ctx.inputs_embeds
                vis_mask = ctx.vis_mask
                captured_h = {}
                captured_vis = {}
                for i in range(adapter.num_layers):
                    h = adapter.run_layer(i, h, ctx)
                    if i in target_set:
                        captured_h[i] = h[b_idx, p_idx, :].detach()
                        if use_vis_fusion and vis_mask is not None:
                            captured_vis[i] = [h[b][vis_mask[b]].detach() for b in range(bsz)]
                        else:
                            captured_vis[i] = []
                h_final_ans = h[b_idx, p_idx, :].detach()
                u_teacher = adapter.final_norm(h_final_ans).detach()
                z_teacher = adapter.project_from_normed(u_teacher).detach()
                teacher_top1 = z_teacher.argmax(dim=-1)

            for l in target_layers:
                u_student, halt_logits = heads[l].forward_batched(captured_h[l], captured_vis[l], b_idx)
                z_student = adapter.project_from_normed(u_student)

                loss_kl = full_denom_topk_kl(
                    z_student, z_teacher, weights=w_norm, topk=args.topk, temp=args.temp
                )
                cos_vec = 1.0 - F.cosine_similarity(u_student.float(), u_teacher.float(), dim=-1)
                cos_loss = (w_norm * cos_vec).mean()
                l1_loss = (
                    w_norm.unsqueeze(-1)
                    * F.smooth_l1_loss(u_student.float(), u_teacher.float(), reduction="none")
                ).mean()
                loss_feat = cos_loss + 0.1 * l1_loss

                with torch.no_grad():
                    agree = (z_student.argmax(dim=-1) == teacher_top1).float()
                    ag_pct = float((agree * w_norm).sum().item() / w_norm.sum().item()) * 100.0

                if use_halt_gate and halt_logits is not None:
                    bce = F.binary_cross_entropy_with_logits(halt_logits.float(), agree, reduction="none")
                    loss_gate = (w_norm * bce).mean()
                else:
                    loss_gate = torch.zeros((), device=adapter.device)

                loss = (loss_kl + args.feat_weight * loss_feat + args.gate_weight * loss_gate) / args.grad_accum
                loss.backward()

                running_kl[l] += float(loss_kl.item())
                running_gt[l] += float(loss_gate.item())
                running_ag[l] += ag_pct

            valid_batches += 1
            log_batches += 1
            if valid_batches % args.grad_accum == 0:
                for hd in heads.values():
                    torch.nn.utils.clip_grad_norm_(hd.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if log_batches >= 25 or ep_seen >= len(ep_items):
                kl_str = " ".join(f"L{l}:{running_kl[l]/log_batches:.2f}" for l in target_layers)
                ag_str = " ".join(f"L{l}:{running_ag[l]/log_batches:.1f}%" for l in target_layers)
                gt_str = " ".join(f"L{l}:{running_gt[l]/log_batches:.3f}" for l in target_layers)
                cur_lr = optimizer.param_groups[0]["lr"]
                elapsed = time.perf_counter() - t0
                print(
                    f"[ep {ep+1}/{args.epochs} | {ep_seen}/{len(ep_items)} | lr={cur_lr:.2e} | {elapsed:.1f}s] "
                    f"KL({kl_str}) Agree({ag_str}) Gate({gt_str})"
                )
                running_kl = {l: 0.0 for l in target_layers}
                running_gt = {l: 0.0 for l in target_layers}
                running_ag = {l: 0.0 for l in target_layers}
                log_batches = 0

            # Periodic checkpoint saving (every save_every_frac epochs)
            if total_seen >= next_save_at or ep_seen >= len(ep_items):
                if valid_batches % args.grad_accum != 0:
                    for hd in heads.values():
                        torch.nn.utils.clip_grad_norm_(hd.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    valid_batches = 0
                ep_float = total_seen / max(1, len(items))
                tag = f"ep{ep_float:.1f}"
                snap_path = os.path.join(ckpt_dir, f"{args.model}_heads_{tag}.pt")
                save_exit_heads(heads, snap_path, meta={**vars(args), "epoch_progress": round(ep_float, 3), "total_seen": total_seen})
                print(f"--> Saved snapshot checkpoint: {snap_path}")
                while next_save_at <= total_seen:
                    next_save_at += save_interval_samples

    out_path = args.out or os.path.join(ckpt_dir, f"{args.model}_heads_final.pt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_exit_heads(heads, out_path, meta={**vars(args), "total_seen": total_seen})
    print(f"Saved final v4 exit heads to {out_path}")


if __name__ == "__main__":
    main()
