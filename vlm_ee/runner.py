import time
from dataclasses import dataclass
from PIL import Image
import torch

from .adapter import BaseVLMAdapter
from .criteria import (
    ExitSignals,
    compute_cos_signals,
    compute_exit_signals,
    get_cos_by_type,
    get_entropy_and_cos,
    should_exit,
    should_exit_from_gate,
)
from .metrics import cumulative_fraction
from .router import ComplexityRouter


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    exit_layers: list[int]
    avg_exit_layer: float
    flops_ratio: float          # fraction of full decoder FLOPs executed
    bytes_ratio: float          # fraction of full decoder + lm_head DRAM weight bytes read per token
    num_probes: int             # total lm_head probe evaluations across generation
    num_gate_checks: int        # total lightweight exit-head / halt-gate checks
    vit_ms: float               # vision encoder + multimodal embedding preparation latency
    prefill_llm_ms: float       # LLM decoder prefill latency
    decode_llm_ms: float        # LLM autoregressive decode latency
    latency_ms: float           # end-to-end latency (vit + prefill + decode)
    prefill_signals: ExitSignals | None = None
    complexity: float | None = None


class EarlyExitRunner:
    def __init__(self, adapter: BaseVLMAdapter, exit_heads: dict[int, torch.nn.Module] | None = None):
        self.adapter = adapter
        self.exit_heads = exit_heads or {}
        self.layer_weights = adapter.layer_flops_weights()
        self.layer_bytes = adapter.layer_weight_bytes()
        self.lm_head_bytes = adapter.lm_head_weight_bytes()
        self.head_bytes = {
            l: (h.weight_bytes() if hasattr(h, "weight_bytes") else 0)
            for l, h in self.exit_heads.items()
        }
        self.full_step_bytes = sum(self.layer_bytes) + self.lm_head_bytes

    def _timer_start(self):
        if self.adapter.device.type == "cuda":
            stream = torch.cuda.current_stream(self.adapter.device)
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(stream)
            return ev
        return time.perf_counter()

    def _timer_end(self, start) -> float:
        if self.adapter.device.type == "cuda":
            stream = torch.cuda.current_stream(self.adapter.device)
            end = torch.cuda.Event(enable_timing=True)
            end.record(stream)
            end.synchronize()
            return float(start.elapsed_time(end))
        return (time.perf_counter() - start) * 1000.0

    def _step_bytes_ratio(self, exit_layer: int, lm_probes_in_step: int, head_eval_bytes: int = 0) -> float:
        layer_b = sum(self.layer_bytes[: exit_layer + 1])
        head_b = lm_probes_in_step * self.lm_head_bytes + head_eval_bytes
        return (layer_b + head_b) / max(1, self.full_step_bytes)

    @torch.no_grad()
    def verify_equivalence(self, image: Image.Image, prompt: str) -> dict[str, float]:
        inputs = self.adapter.format_inputs(image, prompt)
        hf_logits = self.adapter.model(**inputs, use_cache=False).logits[:, -1, :].float()

        ctx = self.adapter.prepare_prefill(inputs)
        h = ctx.inputs_embeds
        for i in range(self.adapter.num_layers):
            h = self.adapter.run_layer(i, h, ctx)
        our_logits = self.adapter.project_logits(h[:, -1:, :])[:, 0, :].float()

        diff = (hf_logits - our_logits).abs()
        return {
            "max_abs_diff": float(diff.max().item()),
            "mean_abs_diff": float(diff.mean().item()),
            "hf_top1": int(hf_logits.argmax(dim=-1).item()),
            "our_top1": int(our_logits.argmax(dim=-1).item()),
        }

    @torch.no_grad()
    def probe_all_prefill(self, image: Image.Image, prompt: str, topk: int = 64) -> dict:
        """Stage 1 / Stage 3 analysis: run all layers once and record exit signals + halt_prob at every layer."""
        inputs = self.adapter.format_inputs(image, prompt)
        ctx = self.adapter.prepare_prefill(inputs)
        h = ctx.inputs_embeds
        vis_mask = ctx.vis_mask

        layer_records = []
        for i in range(self.adapter.num_layers):
            h_in_last = h[:, -1:, :]
            h = self.adapter.run_layer(i, h, ctx)
            vis_toks = h[vis_mask] if (vis_mask is not None and ctx.num_vis_tokens > 0) else None
            v_mean = vis_toks.mean(dim=0) if vis_toks is not None else None
            v_attn, vis_mass = self.adapter.last_token_vis_attention(i, h_in_last, h, ctx)

            head = self.exit_heads.get(i)
            if head is not None:
                u_last = head(h[:, -1:, :], vis_tokens=vis_toks)
                halt_prob = head.predict_halt_prob(u_last) if hasattr(head, "predict_halt_prob") else -1.0
                logits_last = self.adapter.project_from_normed(u_last)[0, 0]
            else:
                halt_prob = -1.0
                logits_last = self.adapter.project_logits(h[:, -1:, :])[0, 0]

            sig = compute_exit_signals(
                logits_last,
                h[0, -1],
                ctx.v_global,
                v_mean,
                v_attn,
                vis_attn_mass=vis_mass,
                halt_prob=halt_prob,
                topk=topk,
            )
            layer_records.append({
                "layer": i,
                "top1_id": sig.top1_id,
                "top1_str": self.adapter.decode_ids([sig.top1_id]),
                "top1_prob": round(sig.top1_prob, 5),
                "margin": round(sig.margin, 5),
                "norm_entropy": round(sig.norm_entropy, 5),
                "topk_entropy": round(sig.topk_entropy, 5),
                "halt_prob": round(sig.halt_prob, 5),
                "cos_attn_layer": round(sig.cos_attn_layer, 5),
                "cos_same_layer": round(sig.cos_same_layer, 5),
                "cos_proj_global": round(sig.cos_proj_global, 5),
                "vis_attn_mass": round(sig.vis_attn_mass, 5),
            })

        return {
            "num_vis_tokens": ctx.num_vis_tokens,
            "num_text_tokens": ctx.num_text_tokens,
            "layers": layer_records,
        }

    def _effective_thresh(self, layer_idx: int, key: str, default_val: float, criteria_kwargs: dict) -> float:
        lt = criteria_kwargs.get("layer_thresholds")
        if lt and layer_idx in lt:
            return lt[layer_idx].get(key, criteria_kwargs.get(key, default_val))
        return criteria_kwargs.get(key, default_val)

    @torch.no_grad()
    def generate(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 8,
        probe_layers: list[int] | None = None,
        router: ComplexityRouter | None = None,
        router_mode: str = "anchor_jump",   # "none" | "static" | "anchor_jump"
        exit_mode: str = "sample",          # "full" | "sample" | "token"
        criteria_kwargs: dict | None = None,
    ) -> GenerationResult:
        """True early-exit generation with Lazy lm_head via Halt Gate, split CUDA timing, and honest DRAM accounting."""
        criteria_kwargs = dict(criteria_kwargs or {})
        last_layer = self.adapter.num_layers - 1
        crit_mode = criteria_kwargs.get("mode", "gate_dual")
        cos_type = criteria_kwargs.get("cos_type", "same_layer")
        entropy_type = criteria_kwargs.get("entropy_type", "norm")
        use_lazy_gate = crit_mode in ("gate_dual", "gate_only")

        if router is None:
            router = ComplexityRouter(probe_layers or [last_layer], self.adapter.num_layers)

        complexity = None
        if exit_mode == "full":
            next_probe = last_layer
        else:
            next_probe, complexity = router.initial_probe_layer(image, prompt, mode=router_mode)

        # 1) Vision encoder + multimodal input preparation timing
        t_vit = self._timer_start()
        inputs = self.adapter.format_inputs(image, prompt)
        ctx = self.adapter.prepare_prefill(inputs)
        vit_ms = self._timer_end(t_vit)

        # 2) LLM Decoder Prefill with real layer truncation & Lazy lm_head
        t_pre = self._timer_start()
        h = ctx.inputs_embeds
        vis_mask = ctx.vis_mask
        prefill_exit = last_layer
        prefill_sig = None
        next_token_id = None
        prefill_probes = 0
        prefill_gate_checks = 0
        prefill_head_bytes = 0
        cand_set = set(router.candidate_layers)

        for i in range(self.adapter.num_layers):
            h_in_last = h[:, -1:, :]
            h = self.adapter.run_layer(i, h, ctx)

            need_vis = vis_mask is not None and ctx.num_vis_tokens > 0 and (
                i == next_probe or (exit_mode == "token" and i in cand_set and i >= self.adapter.kv_free_exit_from)
            )
            vis_toks = None
            v_mean = None
            v_attn = None
            vis_mass = 0.0
            if need_vis:
                vis_toks = h[vis_mask]
                v_mean = vis_toks.mean(dim=0)
                ctx.vis_hidden_by_layer[i] = v_mean
                head_i = self.exit_heads.get(i)
                if head_i is not None and getattr(head_i, "use_vis_fusion", False):
                    ctx.vis_kv_by_layer[i] = head_i.compute_vis_kv(vis_toks)
                if cos_type == "attn_layer":
                    v_attn, vis_mass = self.adapter.last_token_vis_attention(i, h_in_last, h, ctx)

            if i == next_probe:
                if i == last_layer:
                    prefill_probes += 1
                    logits_last = self.adapter.project_logits(h[:, -1:, :])[0, 0]
                    next_token_id = int(logits_last.argmax(dim=-1).item())
                    prefill_exit = last_layer
                    break

                head = self.exit_heads.get(i)
                vis_kv = ctx.vis_kv_by_layer.get(i)

                # Fast Lazy lm_head path: decide via Halt Gate + visual alignment BEFORE reading lm_head!
                if use_lazy_gate and head is not None and getattr(head, "use_halt_gate", False):
                    prefill_gate_checks += 1
                    prefill_head_bytes += self.head_bytes.get(i, 0)
                    u_last = head(h[:, -1:, :], vis_tokens=None if vis_kv is not None else vis_toks, vis_kv=vis_kv)
                    halt_prob = head.predict_halt_prob(u_last)
                    cos_attn, cos_same, cos_proj = compute_cos_signals(h[0, -1], ctx.v_global, v_mean, v_attn)
                    cos_val = get_cos_by_type(cos_attn, cos_same, cos_proj, cos_type=cos_type)

                    if should_exit_from_gate(
                        halt_prob,
                        cos_val,
                        layer_idx=i,
                        mode=crit_mode,
                        tau_g=criteria_kwargs.get("tau_g", 0.70),
                        tau_s=criteria_kwargs.get("tau_s", 0.25),
                        layer_thresholds=criteria_kwargs.get("layer_thresholds"),
                    ):
                        prefill_probes += 1  # ONLY 1 lm_head read upon confirmed exit!
                        logits_last = self.adapter.project_from_normed(u_last)[0, 0]
                        next_token_id = int(logits_last.argmax(dim=-1).item())
                        prefill_exit = i
                        break

                    next_probe = router.next_probe_layer_from_gate(
                        i,
                        halt_prob,
                        self._effective_thresh(i, "tau_g", 0.70, criteria_kwargs),
                        mode=router_mode,
                    )
                    continue

                # Standard lm_head-probing path (for entropy_only / dual ablations or v1 heads)
                prefill_probes += 1
                prefill_head_bytes += self.head_bytes.get(i, 0)
                if head is not None:
                    u_last = head(h[:, -1:, :], vis_tokens=None if vis_kv is not None else vis_toks, vis_kv=vis_kv)
                    halt_prob = head.predict_halt_prob(u_last) if hasattr(head, "predict_halt_prob") else -1.0
                    logits_last = self.adapter.project_from_normed(u_last)[0, 0]
                else:
                    halt_prob = -1.0
                    logits_last = self.adapter.project_logits(h[:, -1:, :])[0, 0]

                sig = compute_exit_signals(
                    logits_last,
                    h[0, -1],
                    ctx.v_global,
                    v_mean,
                    v_attn,
                    vis_attn_mass=vis_mass,
                    halt_prob=halt_prob,
                )
                if should_exit(sig, layer_idx=i, **criteria_kwargs):
                    prefill_exit = i
                    prefill_sig = sig
                    next_token_id = sig.top1_id
                    break
                h_val, _ = get_entropy_and_cos(sig, entropy_type=entropy_type, cos_type=cos_type)
                next_probe = router.next_probe_layer(
                    i,
                    h_val,
                    self._effective_thresh(i, "tau_h", 0.15, criteria_kwargs),
                    mode=router_mode,
                )

        prefill_llm_ms = self._timer_end(t_pre)

        generated = [next_token_id]
        exit_layers = [prefill_exit]
        step_bytes_list = [self._step_bytes_ratio(prefill_exit, prefill_probes, prefill_head_bytes)]
        total_probes = prefill_probes
        total_gate_checks = prefill_gate_checks

        # 3) Autoregressive decode
        can_token_exit = exit_mode == "token" and prefill_exit >= self.adapter.kv_free_exit_from
        decode_max_layer = last_layer if can_token_exit else prefill_exit

        t_dec = self._timer_start()
        for _ in range(max_new_tokens - 1):
            if next_token_id in self.adapter.eos_token_ids:
                break
            ctx = self.adapter.prepare_decode_step(next_token_id, ctx)
            h = ctx.inputs_embeds
            step_exit = decode_max_layer
            step_probes = 0
            step_head_bytes = 0

            if can_token_exit:
                valid_cands = [c for c in router.candidate_layers if c >= self.adapter.kv_free_exit_from]
                step_next_probe = valid_cands[0]
            else:
                step_next_probe = decode_max_layer

            for i in range(decode_max_layer + 1):
                h_in_last = h[:, -1:, :]
                h = self.adapter.run_layer(i, h, ctx)
                if i == step_next_probe:
                    head = self.exit_heads.get(i) if i < last_layer else None
                    vis_kv = ctx.vis_kv_by_layer.get(i)

                    if i == decode_max_layer:
                        step_probes += 1
                        if head is not None:
                            step_head_bytes += self.head_bytes.get(i, 0)
                            u_last = head(h[:, -1:, :], vis_kv=vis_kv)
                            logits_last = self.adapter.project_from_normed(u_last)[0, 0]
                        else:
                            logits_last = self.adapter.project_logits(h[:, -1:, :])[0, 0]
                        next_token_id = int(logits_last.argmax(dim=-1).item())
                        step_exit = i
                        break

                    v_mean = ctx.vis_hidden_by_layer.get(i)
                    v_attn, vis_mass = (
                        self.adapter.last_token_vis_attention(i, h_in_last, h, ctx)
                        if cos_type == "attn_layer"
                        else (None, 0.0)
                    )

                    # Lazy lm_head fast path during token-level decode!
                    if use_lazy_gate and head is not None and getattr(head, "use_halt_gate", False):
                        total_gate_checks += 1
                        step_head_bytes += self.head_bytes.get(i, 0)
                        u_last = head(h[:, -1:, :], vis_kv=vis_kv)
                        halt_prob = head.predict_halt_prob(u_last)
                        cos_attn, cos_same, cos_proj = compute_cos_signals(h[0, -1], ctx.v_global, v_mean, v_attn)
                        cos_val = get_cos_by_type(cos_attn, cos_same, cos_proj, cos_type=cos_type)

                        if should_exit_from_gate(
                            halt_prob,
                            cos_val,
                            layer_idx=i,
                            mode=crit_mode,
                            tau_g=criteria_kwargs.get("tau_g", 0.70),
                            tau_s=criteria_kwargs.get("tau_s", 0.25),
                            layer_thresholds=criteria_kwargs.get("layer_thresholds"),
                        ):
                            step_probes += 1
                            logits_last = self.adapter.project_from_normed(u_last)[0, 0]
                            next_token_id = int(logits_last.argmax(dim=-1).item())
                            step_exit = i
                            break

                        step_next_probe = router.next_probe_layer_from_gate(
                            i,
                            halt_prob,
                            self._effective_thresh(i, "tau_g", 0.70, criteria_kwargs),
                            mode=router_mode,
                            min_layer=self.adapter.kv_free_exit_from,
                        )
                        continue

                    # Standard entropy-based decode probing
                    step_probes += 1
                    step_head_bytes += self.head_bytes.get(i, 0)
                    if head is not None:
                        u_last = head(h[:, -1:, :], vis_kv=vis_kv)
                        halt_prob = head.predict_halt_prob(u_last) if hasattr(head, "predict_halt_prob") else -1.0
                        logits_last = self.adapter.project_from_normed(u_last)[0, 0]
                    else:
                        halt_prob = -1.0
                        logits_last = self.adapter.project_logits(h[:, -1:, :])[0, 0]

                    sig = compute_exit_signals(
                        logits_last,
                        h[0, -1],
                        ctx.v_global,
                        v_mean,
                        v_attn,
                        vis_attn_mass=vis_mass,
                        halt_prob=halt_prob,
                    )
                    if should_exit(sig, layer_idx=i, **criteria_kwargs):
                        next_token_id = sig.top1_id
                        step_exit = i
                        break
                    h_val, _ = get_entropy_and_cos(sig, entropy_type=entropy_type, cos_type=cos_type)
                    step_next_probe = router.next_probe_layer(
                        i,
                        h_val,
                        self._effective_thresh(i, "tau_h", 0.15, criteria_kwargs),
                        mode=router_mode,
                        min_layer=self.adapter.kv_free_exit_from,
                    )

            generated.append(next_token_id)
            exit_layers.append(step_exit)
            total_probes += step_probes
            step_bytes_list.append(self._step_bytes_ratio(step_exit, step_probes, step_head_bytes))

        decode_llm_ms = self._timer_end(t_dec)
        total_ms = vit_ms + prefill_llm_ms + decode_llm_ms

        clean_ids = [t for t in generated if t not in self.adapter.eos_token_ids]
        text = self.adapter.decode_ids(clean_ids)
        avg_exit = sum(exit_layers) / len(exit_layers)
        avg_flops = sum(cumulative_fraction(l, self.layer_weights) for l in exit_layers) / len(exit_layers)
        avg_bytes = sum(step_bytes_list) / len(step_bytes_list)

        return GenerationResult(
            text=text,
            token_ids=generated,
            exit_layers=exit_layers,
            avg_exit_layer=avg_exit,
            flops_ratio=avg_flops,
            bytes_ratio=avg_bytes,
            num_probes=total_probes,
            num_gate_checks=total_gate_checks,
            vit_ms=vit_ms,
            prefill_llm_ms=prefill_llm_ms,
            decode_llm_ms=decode_llm_ms,
            latency_ms=total_ms,
            prefill_signals=prefill_sig,
            complexity=complexity,
        )
