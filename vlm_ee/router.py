import math
from dataclasses import dataclass
from PIL import Image


@dataclass
class RouteDecision:
    img_entropy: float
    text_complexity: float
    complexity: float
    probe_layers: list[int]


def image_shannon_entropy(image: Image.Image) -> float:
    """Fast grayscale Shannon entropy normalized to [0, 1] (used by static baseline router)."""
    hist = image.convert("L").histogram()
    total = sum(hist)
    if total == 0:
        return 0.0
    ent = 0.0
    for count in hist:
        if count > 0:
            p = count / total
            ent -= p * math.log2(p)
    return ent / 8.0


class ComplexityRouter:
    """Supports three probing strategies:
    1. 'none' (default for lightweight lazy halt_gate): probe every candidate exit layer sequentially.
    2. 'static': pre-LLM grayscale entropy + word length -> select start layer.
    3. 'anchor_jump' (conservative single-step skip): probe at anchor layer first; when gap > near,
       skip at most 1 intermediate candidate, and NEVER skip directly over the last trained exit head
       onto self.last_layer.
    """

    def __init__(
        self,
        candidate_layers: list[int],
        num_layers: int,
        anchor_layer: int | None = None,
        delta_near: float = 0.08,
        delta_far: float = 0.22,
        gate_near: float = 0.30,
        gate_far: float = 0.60,
        alpha_img: float = 0.5,
        max_text_words: int = 64,
        low_thresh: float = 0.35,
        high_thresh: float = 0.65,
    ):
        self.candidate_layers = sorted(set(candidate_layers))
        self.last_layer = num_layers - 1
        if self.last_layer not in self.candidate_layers:
            self.candidate_layers.append(self.last_layer)
        self.anchor_layer = anchor_layer if anchor_layer in self.candidate_layers else self.candidate_layers[0]
        self.delta_near = delta_near
        self.delta_far = delta_far
        self.gate_near = gate_near
        self.gate_far = gate_far
        self.alpha_img = alpha_img
        self.max_text_words = max_text_words
        self.low_thresh = low_thresh
        self.high_thresh = high_thresh

    def score(self, image: Image.Image, prompt: str) -> tuple[float, float, float]:
        img_ent = image_shannon_entropy(image)
        words = len(prompt.strip().split())
        txt_comp = min(words / self.max_text_words, 1.0)
        comp = self.alpha_img * img_ent + (1.0 - self.alpha_img) * txt_comp
        return img_ent, txt_comp, comp

    def initial_probe_layer(self, image: Image.Image, prompt: str, mode: str = "none") -> tuple[int, float]:
        img_ent, txt_comp, comp = self.score(image, prompt)
        cands = self.candidate_layers
        if mode == "none" or len(cands) <= 1:
            return cands[0], comp
        if mode == "anchor_jump":
            return self.anchor_layer, comp
        if mode == "static":
            n = len(cands)
            if comp < self.low_thresh:
                return cands[0], comp
            if comp < self.high_thresh:
                return cands[max(1, n // 3)], comp
            return cands[max(1, (2 * n) // 3)], comp
        raise ValueError(f"Unknown router mode: {mode}")

    def _jump_by_gap(
        self,
        current_layer: int,
        gap: float,
        near: float,
        far: float,
        mode: str,
        min_layer: int = 0,
    ) -> int:
        valid = [c for c in self.candidate_layers if c > current_layer and c >= min_layer]
        if not valid:
            return self.last_layer
        if mode in ("none", "static") or gap <= near:
            return valid[0]
        # Conservative single-step skip: skip at most 1 intermediate candidate,
        # and never skip over the final early-exit head straight onto last_layer.
        if len(valid) >= 2 and valid[1] < self.last_layer:
            return valid[1]
        return valid[0]

    def next_probe_layer(
        self,
        current_layer: int,
        h_val: float,
        tau_h: float,
        mode: str = "none",
        min_layer: int = 0,
    ) -> int:
        return self._jump_by_gap(
            current_layer, h_val - tau_h, self.delta_near, self.delta_far, mode=mode, min_layer=min_layer
        )

    def next_probe_layer_from_gate(
        self,
        current_layer: int,
        halt_prob: float,
        tau_g: float,
        mode: str = "none",
        min_layer: int = 0,
    ) -> int:
        return self._jump_by_gap(
            current_layer, tau_g - halt_prob, self.gate_near, self.gate_far, mode=mode, min_layer=min_layer
        )
