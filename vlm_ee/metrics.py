import re
import string


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    if "<|thought|>" in text:
        text = text.split("<|thought|>")[-1].strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def extract_yes_no(pred: str) -> str:
    norm = normalize_text(pred)
    words = norm.split()
    if not words:
        return ""
    if words[0] in ("yes", "no"):
        return words[0]
    for w in words[:8]:
        if w in ("yes", "no"):
            return w
    return words[0]


def extract_mcq_letter(pred: str, valid_choices: tuple[str, ...] = ("A", "B", "C", "D", "E")) -> str:
    text = pred.strip()
    if "<|thought|>" in text:
        text = text.split("<|thought|>")[-1].strip()
    m = re.match(r"^\s*\(?([A-E])\)?(?:\b|[.\):])", text, flags=re.IGNORECASE)
    if m and m.group(1).upper() in valid_choices:
        return m.group(1).upper()
    m = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-E])\)?\b", text, flags=re.IGNORECASE)
    if m and m.group(1).upper() in valid_choices:
        return m.group(1).upper()
    for ch in text:
        if ch.upper() in valid_choices:
            return ch.upper()
    return ""


def score_sample(dataset: str, pred: str, gold: str) -> float:
    ds = dataset.lower()
    if ds in ("pope", "mme"):
        return 1.0 if extract_yes_no(pred) == normalize_text(gold) else 0.0
    if ds in ("mmbench", "scienceqa"):
        return 1.0 if extract_mcq_letter(pred) == gold.strip().upper() else 0.0
    if ds == "gqa":
        p = normalize_text(pred)
        g = normalize_text(gold)
        if not p:
            return 0.0
        if p == g or p.startswith(g + " ") or (len(g) > 2 and g in p.split()[:5]):
            return 1.0
        return 0.0
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def compute_auroc(scores: list[float], labels: list[float]) -> float:
    """Exact Mann-Whitney AUROC without external dependencies; returns 0.5 if single-class."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y > 0.5)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] > 0.5:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def cumulative_fraction(exit_layer_0idx: int, layer_weights: list[float]) -> float:
    return sum(layer_weights[: exit_layer_0idx + 1])


# Backwards-compatible alias
flops_fraction = cumulative_fraction
