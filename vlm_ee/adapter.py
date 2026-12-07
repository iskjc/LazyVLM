from dataclasses import dataclass, field
from typing import Any
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4.modeling_gemma4 import (
    apply_rotary_pos_emb as gemma4_apply_rotary_pos_emb,
    create_masks_for_generate,
)
from transformers.models.llama.modeling_llama import (
    apply_rotary_pos_emb as llama_apply_rotary_pos_emb,
)
from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb


@dataclass
class StepContext:
    inputs_embeds: torch.Tensor
    vis_mask: torch.Tensor | None          # (B, S) bool on prefill, None on decode
    prefill_vis_mask: torch.Tensor | None  # (S_prefill,) bool retained across decode steps
    v_global: torch.Tensor | None          # (D,) projected visual global mean
    past_key_values: DynamicCache
    position_ids: torch.Tensor
    position_embeddings: Any
    attention_mask: Any
    seq_len: int
    num_vis_tokens: int = 0
    num_text_tokens: int = 0
    vis_hidden_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    vis_tokens_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    vis_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    # Model-specific fields
    per_layer_inputs: torch.Tensor | None = None
    shared_kv_states: dict = field(default_factory=dict)
    rope_deltas: torch.Tensor | None = None


def _compute_vis_attn_pool(
    q_last: torch.Tensor,
    k_all: torch.Tensor,
    vis_bool_1d: torch.Tensor,
    vis_tokens: torch.Tensor,
    seq_len: int,
    scaling: float,
    sliding_window: int | None = None,
) -> tuple[torch.Tensor, float]:
    """Compute last-query attention over cached sequence keys without materializing full SxS attention."""
    n_rep = q_last.shape[1] // k_all.shape[1]
    k_exp = k_all.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_all

    # scores: (n_q, S_cache)
    scores = torch.matmul(q_last.float(), k_exp.float().transpose(-2, -1)).squeeze(0).squeeze(1) * scaling
    s_cache = scores.shape[-1]
    if sliding_window is not None and s_cache > sliding_window:
        scores[:, :-sliding_window] = float("-inf")

    probs = torch.softmax(scores, dim=-1).mean(dim=0)  # (S_cache,)
    s_prefill = vis_bool_1d.shape[0]

    if s_cache >= seq_len:
        vis_probs = probs[:s_prefill][vis_bool_1d]
        vis_toks = vis_tokens
    else:
        # Sliding cache dropped earliest `drop` tokens
        drop = seq_len - s_cache
        if drop >= s_prefill:
            return vis_tokens.mean(dim=0), 0.0
        vis_tail = vis_bool_1d[drop:]
        n_keep = int(vis_tail.sum().item())
        if n_keep == 0:
            return vis_tokens.mean(dim=0), 0.0
        vis_probs = probs[: vis_tail.shape[0]][vis_tail]
        vis_toks = vis_tokens[-n_keep:]

    vis_mass = float(vis_probs.sum().item())
    if vis_mass <= 1e-8:
        return vis_toks.mean(dim=0), 0.0
    weights = (vis_probs / vis_mass).to(vis_toks.dtype)
    v_attn = (weights.unsqueeze(-1) * vis_toks).sum(dim=0)
    return v_attn, vis_mass


class BaseVLMAdapter:
    model_key: str
    num_layers: int
    hidden_size: int
    kv_free_exit_from: int

    def __init__(self, model_path: str, device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
        self.model_path = model_path
        self.device = torch.device(device)
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=dtype,
            device_map={"": self.device},
        )
        self.model.eval()
        self.tokenizer = self.processor.tokenizer
        self.eos_token_ids = set()
        for eos in (
            getattr(self.model.config, "eos_token_id", None),
            getattr(getattr(self.model.config, "text_config", None), "eos_token_id", None),
            getattr(getattr(self.model, "generation_config", None), "eos_token_id", None),
            self.tokenizer.eos_token_id,
        ):
            if isinstance(eos, list):
                self.eos_token_ids.update(eos)
            elif eos is not None:
                self.eos_token_ids.add(eos)

    def format_inputs(self, image: Image.Image, prompt: str) -> dict[str, torch.Tensor]:
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        ]
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self.processor(text=text, images=image, return_tensors="pt")
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    def format_batch_inputs(self, images: list[Image.Image], prompts: list[str]) -> dict[str, torch.Tensor]:
        texts = []
        img_lists = []
        for img, prompt in zip(images, prompts):
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
            ]
            texts.append(
                self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            )
            img_lists.append([img])
        inputs = self.processor(
            text=texts, images=img_lists, padding=True, padding_side="right", return_tensors="pt"
        )
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    def format_distill_batch(
        self,
        batch: list[tuple[Image.Image, list[tuple[str, str]]]],
        max_seq_len: int = 1024,
        first_tok_weight: float = 5.0,
        early_tok_weight: float = 2.5,
        eos_tok_weight: float = 0.5,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Tokenize a batch of multi-turn image-text dialogues with right-padding.
        Returns (inputs, batch_indices, pred_positions, token_weights) indexing assistant positions."""
        full_texts = []
        img_lists = []
        raw_spans_per_sample = []
        raw_full_lens = []

        for image, turns in batch:
            messages = []
            for idx, (u, a) in enumerate(turns):
                content = ([{"type": "image"}] if idx == 0 else []) + [{"type": "text", "text": u}]
                messages.append({"role": "user", "content": content})
                messages.append({"role": "assistant", "content": [{"type": "text", "text": a}]})

            full_text = self.processor.apply_chat_template(
                messages, add_generation_prompt=False, tokenize=False
            )
            full_texts.append(full_text)
            img_lists.append([image])
            raw_full_lens.append(len(self.tokenizer(full_text, add_special_tokens=False).input_ids))

            spans = []
            for t in range(len(turns)):
                prefix_txt = self.processor.apply_chat_template(
                    messages[: 2 * t + 1], add_generation_prompt=True, tokenize=False
                )
                upto_txt = self.processor.apply_chat_template(
                    messages[: 2 * t + 2], add_generation_prompt=False, tokenize=False
                ).rstrip(" ")
                spans.append((
                    len(self.tokenizer(prefix_txt, add_special_tokens=False).input_ids),
                    len(self.tokenizer(upto_txt, add_special_tokens=False).input_ids),
                ))
            raw_spans_per_sample.append(spans)

        inputs = self.processor(
            text=full_texts, images=img_lists, padding=True, padding_side="right", return_tensors="pt"
        )
        attn_mask = inputs["attention_mask"]
        b_indices = []
        p_indices = []
        w_values = []

        for b, (raw_len, spans) in enumerate(zip(raw_full_lens, raw_spans_per_sample)):
            real_len = int(attn_mask[b].sum().item())
            img_offset = real_len - raw_len
            for raw_s, raw_e in spans:
                s_idx = max(1, raw_s + img_offset)
                e_idx = min(real_len, raw_e + img_offset, max_seq_len)
                span_len = max(0, (e_idx - 1) - (s_idx - 1))
                for offset, p in enumerate(range(s_idx - 1, e_idx - 1)):
                    b_indices.append(b)
                    p_indices.append(p)
                    if offset == 0:
                        w_values.append(first_tok_weight)
                    elif span_len > 1 and offset == span_len - 1:
                        w_values.append(eos_tok_weight)
                    elif offset <= 2:
                        w_values.append(early_tok_weight)
                    else:
                        w_values.append(1.0)

        if not p_indices:
            return None

        if inputs["input_ids"].shape[1] > max_seq_len:
            inputs["input_ids"] = inputs["input_ids"][:, :max_seq_len]
            inputs["attention_mask"] = inputs["attention_mask"][:, :max_seq_len]
            if "mm_token_type_ids" in inputs:
                inputs["mm_token_type_ids"] = inputs["mm_token_type_ids"][:, :max_seq_len]

        dev_inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        return (
            dev_inputs,
            torch.tensor(b_indices, device=self.device, dtype=torch.long),
            torch.tensor(p_indices, device=self.device, dtype=torch.long),
            torch.tensor(w_values, device=self.device, dtype=torch.float32),
        )

    def format_distill_sample(
        self,
        image: Image.Image,
        turns: list[tuple[str, str]],
        max_seq_len: int = 1024,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor] | None:
        """Tokenize multi-turn image-text dialogue and return (inputs, pred_positions)
        where logits[:, pred_positions, :] predict assistant response tokens."""
        messages = []
        for idx, (u, a) in enumerate(turns):
            content = ([{"type": "image"}] if idx == 0 else []) + [{"type": "text", "text": u}]
            messages.append({"role": "user", "content": content})
            messages.append({"role": "assistant", "content": [{"type": "text", "text": a}]})

        full_text = self.processor.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=False
        )
        inputs = self.processor(text=full_text, images=image, return_tensors="pt")
        full_ids = inputs["input_ids"][0]
        raw_full_ids = self.tokenizer(full_text, add_special_tokens=False).input_ids
        img_offset = int(full_ids.shape[0]) - len(raw_full_ids)

        pred_pos = []
        for t in range(len(turns)):
            prefix_txt = self.processor.apply_chat_template(
                messages[: 2 * t + 1], add_generation_prompt=True, tokenize=False
            )
            upto_txt = self.processor.apply_chat_template(
                messages[: 2 * t + 2], add_generation_prompt=False, tokenize=False
            ).rstrip(" ")
            s_idx = len(self.tokenizer(prefix_txt, add_special_tokens=False).input_ids) + img_offset
            e_idx = len(self.tokenizer(upto_txt, add_special_tokens=False).input_ids) + img_offset
            s_idx = max(1, s_idx)
            e_idx = min(int(full_ids.shape[0]), e_idx, max_seq_len)
            if e_idx > s_idx:
                # Causal shift: hidden state at index k-1 predicts token at index k
                pred_pos.extend(range(s_idx - 1, e_idx - 1))

        if not pred_pos:
            return None

        if full_ids.shape[0] > max_seq_len:
            inputs["input_ids"] = inputs["input_ids"][:, :max_seq_len]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, :max_seq_len]
            if "mm_token_type_ids" in inputs:
                inputs["mm_token_type_ids"] = inputs["mm_token_type_ids"][:, :max_seq_len]

        dev_inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        return dev_inputs, torch.tensor(pred_pos, device=self.device, dtype=torch.long)

    def prepare_prefill(self, inputs: dict[str, torch.Tensor]) -> StepContext:
        raise NotImplementedError

    def prepare_decode_step(self, next_token_id: int, ctx: StepContext) -> StepContext:
        raise NotImplementedError

    def run_layer(self, layer_idx: int, hidden_states: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        raise NotImplementedError

    def last_token_vis_attention(
        self,
        layer_idx: int,
        h_in_last: torch.Tensor,
        h_out: torch.Tensor,
        ctx: StepContext,
    ) -> tuple[torch.Tensor | None, float]:
        raise NotImplementedError

    def final_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm.norm(hidden_states)

    def project_from_normed(self, normed_hidden: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(normed_hidden)

    def project_logits(
        self,
        hidden_states: torch.Tensor,
        exit_head=None,
        vis_tokens: torch.Tensor | None = None,
        vis_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = (
            exit_head(hidden_states, vis_tokens=vis_tokens, vis_kv=vis_kv)
            if exit_head is not None
            else self.final_norm(hidden_states)
        )
        return self.project_from_normed(h)

    def layer_flops_weights(self) -> list[float]:
        """Exact per-layer linear MAC weights computed directly from instantiated nn.Linear modules."""
        costs = []
        for layer in self.lm.layers[: self.num_layers]:
            macs = sum(m.weight.numel() for m in layer.modules() if isinstance(m, torch.nn.Linear))
            costs.append(float(macs))
        total = sum(costs)
        return [c / total for c in costs]

    def layer_weight_bytes(self) -> list[int]:
        """Exact DRAM parameter bytes per decoder layer (captures memory-bandwidth cost on edge)."""
        out = []
        for layer in self.lm.layers[: self.num_layers]:
            b = sum(p.numel() * p.element_size() for p in layer.parameters())
            out.append(int(b))
        return out

    def lm_head_weight_bytes(self) -> int:
        w = self.model.lm_head.weight
        return int(w.numel() * w.element_size())

    def decode_ids(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()


class Gemma4Adapter(BaseVLMAdapter):
    model_key = "gemma4"

    def __init__(self, model_path: str, device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
        super().__init__(model_path, device=device, dtype=dtype)
        self.text_cfg = self.model.config.get_text_config()
        self.lm = self.model.model.language_model
        self.num_layers = self.text_cfg.num_hidden_layers
        self.hidden_size = self.text_cfg.hidden_size
        first_shared = self.num_layers - getattr(self.text_cfg, "num_kv_shared_layers", 0)
        self.kv_free_exit_from = max(0, first_shared - 1)

    @torch.no_grad()
    def prepare_prefill(self, inputs: dict[str, torch.Tensor]) -> StepContext:
        m = self.model.model
        lm = self.lm
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        pixel_values = inputs.get("pixel_values")
        image_position_ids = inputs.get("image_position_ids")

        image_mask, video_mask, audio_mask = m.get_placeholder_mask(input_ids, None)
        multimodal_mask = image_mask | video_mask | audio_mask

        llm_input_ids = input_ids.clone()
        llm_input_ids[multimodal_mask] = self.text_cfg.pad_token_id
        inputs_embeds = m.get_input_embeddings()(llm_input_ids)

        per_layer_inputs = None
        if self.text_cfg.hidden_size_per_layer_input:
            pad_emb = lm.embed_tokens.weight[self.text_cfg.pad_token_id, :]
            llm_inputs_embeds = torch.where(
                multimodal_mask[..., None], pad_emb.view(1, 1, -1), inputs_embeds
            )
            per_layer_inputs = lm.get_per_layer_inputs(llm_input_ids, llm_inputs_embeds)

        v_global = None
        if pixel_values is not None:
            img_out = m.get_image_features(pixel_values, image_position_ids, return_dict=True).pooler_output
            if isinstance(img_out, (list, tuple)):
                img_out = torch.cat(img_out, dim=0)
            img_out = img_out.to(inputs_embeds.device, inputs_embeds.dtype)
            img_mask_exp = image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(img_mask_exp, img_out)
            v_global = inputs_embeds[image_mask].mean(dim=0).detach()

        if per_layer_inputs is not None:
            per_layer_inputs = lm.project_per_layer_inputs(inputs_embeds, per_layer_inputs)

        bsz, seq_len = inputs_embeds.shape[:2]
        past_key_values = DynamicCache(config=self.text_cfg)
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0).expand(bsz, -1)

        causal_mask_mapping = create_masks_for_generate(
            config=self.text_cfg,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        position_embeddings = {
            lt: lm.rotary_emb(inputs_embeds, position_ids, lt) for lt in lm.unique_layer_types
        }

        num_vis = int(image_mask.sum().item())
        return StepContext(
            inputs_embeds=inputs_embeds,
            vis_mask=image_mask,
            prefill_vis_mask=image_mask[0] if num_vis > 0 else None,
            v_global=v_global,
            past_key_values=past_key_values,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask_mapping,
            seq_len=seq_len,
            num_vis_tokens=num_vis,
            num_text_tokens=seq_len - num_vis,
            per_layer_inputs=per_layer_inputs,
            shared_kv_states={},
        )

    @torch.no_grad()
    def prepare_decode_step(self, next_token_id: int, ctx: StepContext) -> StepContext:
        lm = self.lm
        tok = torch.tensor([[next_token_id]], device=self.device, dtype=torch.long)
        inputs_embeds = lm.embed_tokens(tok)
        per_layer_inputs = None
        if self.text_cfg.hidden_size_per_layer_input:
            per_layer_inputs = lm.get_per_layer_inputs(tok, inputs_embeds)
            per_layer_inputs = lm.project_per_layer_inputs(inputs_embeds, per_layer_inputs)

        position_ids = torch.tensor([[ctx.seq_len]], device=self.device, dtype=torch.long)
        causal_mask_mapping = create_masks_for_generate(
            config=self.text_cfg,
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            past_key_values=ctx.past_key_values,
            position_ids=position_ids,
        )
        position_embeddings = {
            lt: lm.rotary_emb(inputs_embeds, position_ids, lt) for lt in lm.unique_layer_types
        }
        return StepContext(
            inputs_embeds=inputs_embeds,
            vis_mask=None,
            prefill_vis_mask=ctx.prefill_vis_mask,
            v_global=ctx.v_global,
            past_key_values=ctx.past_key_values,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask_mapping,
            seq_len=ctx.seq_len + 1,
            num_vis_tokens=ctx.num_vis_tokens,
            num_text_tokens=ctx.num_text_tokens,
            vis_hidden_by_layer=ctx.vis_hidden_by_layer,
            vis_tokens_by_layer=ctx.vis_tokens_by_layer,
            vis_kv_by_layer=ctx.vis_kv_by_layer,
            per_layer_inputs=per_layer_inputs,
            shared_kv_states={},
        )

    def run_layer(self, layer_idx: int, hidden_states: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        lt = self.text_cfg.layer_types[layer_idx]
        pli = ctx.per_layer_inputs[:, :, layer_idx, :] if ctx.per_layer_inputs is not None else None
        return self.lm.layers[layer_idx](
            hidden_states,
            pli,
            shared_kv_states=ctx.shared_kv_states,
            position_embeddings=ctx.position_embeddings[lt],
            attention_mask=ctx.attention_mask[lt],
            position_ids=ctx.position_ids,
            past_key_values=ctx.past_key_values,
        )

    @torch.no_grad()
    def last_token_vis_attention(
        self,
        layer_idx: int,
        h_in_last: torch.Tensor,
        h_out: torch.Tensor,
        ctx: StepContext,
    ) -> tuple[torch.Tensor | None, float]:
        if ctx.vis_mask is not None and ctx.num_vis_tokens > 0:
            ctx.vis_tokens_by_layer[layer_idx] = h_out[ctx.vis_mask].detach()

        vis_toks = ctx.vis_tokens_by_layer.get(layer_idx)
        if vis_toks is None or ctx.prefill_vis_mask is None:
            return ctx.vis_hidden_by_layer.get(layer_idx), 0.0

        layer = self.lm.layers[layer_idx]
        attn = layer.self_attn
        lt = self.text_cfg.layer_types[layer_idx]
        cos, sin = ctx.position_embeddings[lt]

        normed = layer.input_layernorm(h_in_last)
        q = attn.q_proj(normed).view(1, 1, -1, attn.head_dim)
        q = attn.q_norm(q)
        q = gemma4_apply_rotary_pos_emb(q, cos[:, -1:, :], sin[:, -1:, :], unsqueeze_dim=2).transpose(1, 2)
        shared_key = getattr(attn, "kv_shared_layer_index", lt)
        k_all = (
            ctx.shared_kv_states[shared_key][0]
            if attn.is_kv_shared_layer
            else ctx.past_key_values.layers[layer_idx].keys
        )
        return _compute_vis_attn_pool(
            q, k_all, ctx.prefill_vis_mask, vis_toks, ctx.seq_len, attn.scaling, attn.sliding_window
        )

    def project_from_normed(self, normed_hidden: torch.Tensor) -> torch.Tensor:
        logits = self.model.lm_head(normed_hidden)
        softcap = self.text_cfg.final_logit_softcapping
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return logits


class LlavaAdapter(BaseVLMAdapter):
    model_key = "llava15"

    def __init__(self, model_path: str, device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
        super().__init__(model_path, device=device, dtype=dtype)
        self.text_cfg = self.model.config.text_config
        self.lm = self.model.model.language_model
        self.num_layers = self.text_cfg.num_hidden_layers
        self.hidden_size = self.text_cfg.hidden_size
        self.kv_free_exit_from = self.num_layers - 1

    @torch.no_grad()
    def prepare_prefill(self, inputs: dict[str, torch.Tensor]) -> StepContext:
        m = self.model.model
        lm = self.lm
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        pixel_values = inputs.get("pixel_values")

        inputs_embeds = m.get_input_embeddings()(input_ids)
        vis_mask = None
        v_global = None
        if pixel_values is not None:
            image_features = m.get_image_features(
                pixel_values=pixel_values, return_dict=True
            ).pooler_output
            if isinstance(image_features, (list, tuple)):
                image_features = torch.cat(image_features, dim=0)
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            special_mask = m.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(special_mask, image_features)
            vis_mask = special_mask[..., 0]
            v_global = inputs_embeds[vis_mask].mean(dim=0).detach()

        bsz, seq_len = inputs_embeds.shape[:2]
        past_key_values = DynamicCache(config=self.text_cfg)
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0).expand(bsz, -1)
        causal_mask = create_causal_mask(
            config=self.text_cfg,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        position_embeddings = lm.rotary_emb(inputs_embeds, position_ids)
        num_vis = int(vis_mask.sum().item()) if vis_mask is not None else 0
        return StepContext(
            inputs_embeds=inputs_embeds,
            vis_mask=vis_mask,
            prefill_vis_mask=vis_mask[0] if (vis_mask is not None and num_vis > 0) else None,
            v_global=v_global,
            past_key_values=past_key_values,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            seq_len=seq_len,
            num_vis_tokens=num_vis,
            num_text_tokens=seq_len - num_vis,
        )

    @torch.no_grad()
    def prepare_decode_step(self, next_token_id: int, ctx: StepContext) -> StepContext:
        lm = self.lm
        tok = torch.tensor([[next_token_id]], device=self.device, dtype=torch.long)
        inputs_embeds = lm.embed_tokens(tok)
        position_ids = torch.tensor([[ctx.seq_len]], device=self.device, dtype=torch.long)
        causal_mask = create_causal_mask(
            config=self.text_cfg,
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            past_key_values=ctx.past_key_values,
            position_ids=position_ids,
        )
        position_embeddings = lm.rotary_emb(inputs_embeds, position_ids)
        return StepContext(
            inputs_embeds=inputs_embeds,
            vis_mask=None,
            prefill_vis_mask=ctx.prefill_vis_mask,
            v_global=ctx.v_global,
            past_key_values=ctx.past_key_values,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask,
            seq_len=ctx.seq_len + 1,
            num_vis_tokens=ctx.num_vis_tokens,
            num_text_tokens=ctx.num_text_tokens,
            vis_hidden_by_layer=ctx.vis_hidden_by_layer,
            vis_tokens_by_layer=ctx.vis_tokens_by_layer,
            vis_kv_by_layer=ctx.vis_kv_by_layer,
        )

    def run_layer(self, layer_idx: int, hidden_states: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        out = self.lm.layers[layer_idx](
            hidden_states,
            attention_mask=ctx.attention_mask,
            position_ids=ctx.position_ids,
            past_key_values=ctx.past_key_values,
            position_embeddings=ctx.position_embeddings,
        )
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def last_token_vis_attention(
        self,
        layer_idx: int,
        h_in_last: torch.Tensor,
        h_out: torch.Tensor,
        ctx: StepContext,
    ) -> tuple[torch.Tensor | None, float]:
        if ctx.vis_mask is not None and ctx.num_vis_tokens > 0:
            ctx.vis_tokens_by_layer[layer_idx] = h_out[ctx.vis_mask].detach()

        vis_toks = ctx.vis_tokens_by_layer.get(layer_idx)
        if vis_toks is None or ctx.prefill_vis_mask is None:
            return ctx.vis_hidden_by_layer.get(layer_idx), 0.0

        layer = self.lm.layers[layer_idx]
        attn = layer.self_attn
        cos, sin = ctx.position_embeddings
        normed = layer.input_layernorm(h_in_last)
        q = attn.q_proj(normed).view(1, 1, -1, attn.head_dim).transpose(1, 2)
        q, _ = llama_apply_rotary_pos_emb(q, q, cos[:, -1:, :], sin[:, -1:, :])
        k_all = ctx.past_key_values.layers[layer_idx].keys
        return _compute_vis_attn_pool(q, k_all, ctx.prefill_vis_mask, vis_toks, ctx.seq_len, attn.scaling)


class Qwen2VLAdapter(BaseVLMAdapter):
    model_key = "qwen2vl"

    def __init__(self, model_path: str, device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
        super().__init__(model_path, device=device, dtype=dtype)
        self.text_cfg = self.model.config.get_text_config()
        self.lm = self.model.model.language_model
        self.num_layers = self.text_cfg.num_hidden_layers
        self.hidden_size = self.text_cfg.hidden_size
        self.kv_free_exit_from = self.num_layers - 1

    @torch.no_grad()
    def prepare_prefill(self, inputs: dict[str, torch.Tensor]) -> StepContext:
        m = self.model.model
        lm = self.lm
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")

        inputs_embeds = m.get_input_embeddings()(input_ids)
        vis_mask = None
        v_global = None
        if pixel_values is not None:
            image_embeds = m.get_image_features(pixel_values, image_grid_thw).pooler_output
            if isinstance(image_embeds, (list, tuple)):
                image_embeds = torch.cat(image_embeds, dim=0)
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = m.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            vis_mask = image_mask[..., 0]
            v_global = inputs_embeds[vis_mask].mean(dim=0).detach()

        past_key_values = DynamicCache(config=self.text_cfg)
        position_ids = m.compute_3d_position_ids(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
        )
        rope_deltas = m.rope_deltas

        text_pos = position_ids[0] if (position_ids.ndim == 3 and position_ids.shape[0] == 4) else None
        rotary_pos = position_ids[1:] if text_pos is not None else position_ids
        mask_kwargs = {
            "config": self.text_cfg,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": text_pos,
        }
        causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(lm, "has_sliding_layers", False):
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        position_embeddings = lm.rotary_emb(inputs_embeds, rotary_pos)
        seq_len = inputs_embeds.shape[1]
        num_vis = int(vis_mask.sum().item()) if vis_mask is not None else 0
        return StepContext(
            inputs_embeds=inputs_embeds,
            vis_mask=vis_mask,
            prefill_vis_mask=vis_mask[0] if (vis_mask is not None and num_vis > 0) else None,
            v_global=v_global,
            past_key_values=past_key_values,
            position_ids=rotary_pos,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask_mapping,
            seq_len=seq_len,
            num_vis_tokens=num_vis,
            num_text_tokens=seq_len - num_vis,
            rope_deltas=rope_deltas,
        )

    @torch.no_grad()
    def prepare_decode_step(self, next_token_id: int, ctx: StepContext) -> StepContext:
        lm = self.lm
        tok = torch.tensor([[next_token_id]], device=self.device, dtype=torch.long)
        inputs_embeds = lm.embed_tokens(tok)
        pos_val = ctx.seq_len + (ctx.rope_deltas.to(self.device) if ctx.rope_deltas is not None else 0)
        rotary_pos = pos_val.view(1, 1, 1).expand(3, 1, 1)
        mask_kwargs = {
            "config": self.text_cfg,
            "inputs_embeds": inputs_embeds,
            "attention_mask": None,
            "past_key_values": ctx.past_key_values,
            "position_ids": None,
        }
        causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(lm, "has_sliding_layers", False):
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        position_embeddings = lm.rotary_emb(inputs_embeds, rotary_pos)
        return StepContext(
            inputs_embeds=inputs_embeds,
            vis_mask=None,
            prefill_vis_mask=ctx.prefill_vis_mask,
            v_global=ctx.v_global,
            past_key_values=ctx.past_key_values,
            position_ids=rotary_pos,
            position_embeddings=position_embeddings,
            attention_mask=causal_mask_mapping,
            seq_len=ctx.seq_len + 1,
            num_vis_tokens=ctx.num_vis_tokens,
            num_text_tokens=ctx.num_text_tokens,
            vis_hidden_by_layer=ctx.vis_hidden_by_layer,
            vis_tokens_by_layer=ctx.vis_tokens_by_layer,
            vis_kv_by_layer=ctx.vis_kv_by_layer,
            rope_deltas=ctx.rope_deltas,
        )

    def run_layer(self, layer_idx: int, hidden_states: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        layer = self.lm.layers[layer_idx]
        attn_type = getattr(layer, "attention_type", "full_attention")
        out = layer(
            hidden_states,
            attention_mask=ctx.attention_mask[attn_type],
            position_ids=ctx.position_ids,
            past_key_values=ctx.past_key_values,
            position_embeddings=ctx.position_embeddings,
        )
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def last_token_vis_attention(
        self,
        layer_idx: int,
        h_in_last: torch.Tensor,
        h_out: torch.Tensor,
        ctx: StepContext,
    ) -> tuple[torch.Tensor | None, float]:
        if ctx.vis_mask is not None and ctx.num_vis_tokens > 0:
            ctx.vis_tokens_by_layer[layer_idx] = h_out[ctx.vis_mask].detach()

        vis_toks = ctx.vis_tokens_by_layer.get(layer_idx)
        if vis_toks is None or ctx.prefill_vis_mask is None:
            return ctx.vis_hidden_by_layer.get(layer_idx), 0.0

        layer = self.lm.layers[layer_idx]
        attn = layer.self_attn
        cos, sin = ctx.position_embeddings
        normed = layer.input_layernorm(h_in_last)
        q = attn.q_proj(normed).view(1, 1, -1, attn.head_dim).transpose(1, 2)
        q, _ = apply_multimodal_rotary_pos_emb(
            q, q, cos[:, :, -1:, :], sin[:, :, -1:, :], attn.config.rope_parameters["mrope_section"]
        )
        k_all = ctx.past_key_values.layers[layer_idx].keys
        return _compute_vis_attn_pool(
            q, k_all, ctx.prefill_vis_mask, vis_toks, ctx.seq_len, attn.scaling, getattr(attn, "sliding_window", None)
        )


def load_adapter(model_key: str, model_path: str, device: str = "cuda:0") -> BaseVLMAdapter:
    registry = {
        "gemma4": Gemma4Adapter,
        "llava15": LlavaAdapter,
        "qwen2vl": Qwen2VLAdapter,
    }
    if model_key not in registry:
        raise ValueError(f"Unknown model_key={model_key}. Expected one of {list(registry)}")
    return registry[model_key](model_path=model_path, device=device)
