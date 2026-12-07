import base64
import glob
import io
import json
import os
import random
from dataclasses import dataclass
from PIL import Image
import pandas as pd
import pyarrow.parquet as pq


@dataclass
class Sample:
    sample_id: str
    dataset: str
    image: Image.Image
    prompt: str
    answer: str
    category: str = ""


@dataclass
class DistillItem:
    sample_id: str
    image_path: str
    turns: list[tuple[str, str]]  # list of (user_text, assistant_text)


def _open_parquet_image(img_field) -> Image.Image:
    if isinstance(img_field, dict) and img_field.get("bytes") is not None:
        return Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
    if isinstance(img_field, bytes):
        return Image.open(io.BytesIO(img_field)).convert("RGB")
    if isinstance(img_field, str) and os.path.exists(img_field):
        return Image.open(img_field).convert("RGB")
    raise ValueError(f"Unsupported image field type: {type(img_field)}")


def load_pope(pope_dir: str, split: str = "random", limit: int | None = None, offset: int = 0) -> list[Sample]:
    files = {
        "random": "random-00000-of-00001.parquet",
        "popular": "popular-00000-of-00001.parquet",
        "adversarial": "adversarial-00000-of-00001.parquet",
    }
    splits = list(files.keys()) if split == "all" else [split]
    samples = []
    for sp in splits:
        table = pq.read_table(os.path.join(pope_dir, files[sp]))
        if offset > 0:
            table = table.slice(offset)
        if limit is not None:
            table = table.slice(0, max(0, limit - len(samples)))
        for r in table.to_pylist():
            prompt = f"{r['question'].strip()}\nAnswer the question with a single word: Yes or No."
            samples.append(
                Sample(
                    sample_id=f"pope_{sp}_{r['question_id']}",
                    dataset="pope",
                    image=_open_parquet_image(r["image"]),
                    prompt=prompt,
                    answer=str(r["answer"]).strip().lower(),
                    category=sp,
                )
            )
        if limit is not None and len(samples) >= limit:
            break
    return samples


def load_mmbench(tsv_path: str, limit: int | None = None, offset: int = 0) -> list[Sample]:
    nrows = (offset + limit) if limit is not None else None
    df = pd.read_csv(tsv_path, sep="\t", nrows=nrows)
    if offset > 0:
        df = df.iloc[offset:]
    samples = []
    for _, r in df.iterrows():
        img = Image.open(io.BytesIO(base64.b64decode(r["image"]))).convert("RGB")
        lines = []
        if pd.notna(r.get("hint")) and str(r["hint"]).strip():
            lines.append(f"Hint: {str(r['hint']).strip()}")
        lines.append(str(r["question"]).strip())
        for opt in ("A", "B", "C", "D"):
            if opt in r and pd.notna(r[opt]) and str(r[opt]).strip():
                lines.append(f"{opt}. {str(r[opt]).strip()}")
        lines.append("Answer with the option letter from the given choices directly.")
        samples.append(
            Sample(
                sample_id=f"mmbench_{r['index']}",
                dataset="mmbench",
                image=img,
                prompt="\n".join(lines),
                answer=str(r["answer"]).strip().upper(),
                category=str(r.get("category", "")),
            )
        )
    return samples


def load_gqa(parquet_path: str, images_dir: str, limit: int | None = None, offset: int = 0) -> list[Sample]:
    table = pq.read_table(parquet_path)
    if offset > 0:
        table = table.slice(offset)
    if limit is not None:
        table = table.slice(0, limit)
    samples = []
    for r in table.to_pylist():
        img_path = os.path.join(images_dir, f"{r['imageId']}.jpg")
        img = Image.open(img_path).convert("RGB")
        prompt = f"{r['question'].strip()}\nAnswer the question using a single word or short phrase."
        cat = r["types"].get("structural", "") if isinstance(r.get("types"), dict) else ""
        samples.append(
            Sample(
                sample_id=f"gqa_{r['id']}",
                dataset="gqa",
                image=img,
                prompt=prompt,
                answer=str(r["answer"]).strip().lower(),
                category=cat,
            )
        )
    return samples


def load_scienceqa(
    sqa_dir: str,
    split: str = "validation",
    limit: int | None = None,
    offset: int = 0,
) -> list[Sample]:
    """Load ScienceQA-IMG split (validation / test / train)."""
    fname = {
        "validation": "validation-00000-of-00001.parquet",
        "val": "validation-00000-of-00001.parquet",
        "test": "test-00000-of-00001.parquet",
        "train": "train-00000-of-00001.parquet",
    }.get(split.lower(), "validation-00000-of-00001.parquet")
    table = pq.read_table(os.path.join(sqa_dir, fname))
    rows = table.to_pylist()
    if offset > 0:
        rows = rows[offset:]
    samples = []
    for idx, r in enumerate(rows):
        if r.get("image") is None:
            continue
        lines = []
        hint = str(r.get("hint") or "").strip()
        if hint:
            lines.append(f"Context: {hint}")
        lines.append(str(r["question"]).strip())
        choices = r.get("choices") or []
        for ci, ch in enumerate(choices):
            letter = chr(ord("A") + ci)
            lines.append(f"{letter}. {str(ch).strip()}")
        lines.append("Answer with the option letter from the given choices directly.")
        ans_letter = chr(ord("A") + int(r["answer"]))
        samples.append(
            Sample(
                sample_id=f"sqa_{split}_{offset + idx}",
                dataset="scienceqa",
                image=_open_parquet_image(r["image"]),
                prompt="\n".join(lines),
                answer=ans_letter,
                category=str(r.get("subject", "")),
            )
        )
        if limit is not None and len(samples) >= limit:
            break
    return samples


def load_mme(mme_dir: str, limit: int | None = None, offset: int = 0, seed: int = 42) -> list[Sample]:
    """Load MME with deterministic category-interleaved order so subsets cover all 14 MME subtasks."""
    files = sorted(glob.glob(os.path.join(mme_dir, "*.parquet")))
    rows = []
    for fp in files:
        rows.extend(pq.read_table(fp).to_pylist())
    rng = random.Random(seed)
    rng.shuffle(rows)
    if offset > 0:
        rows = rows[offset:]
    if limit is not None:
        rows = rows[:limit]
    samples = []
    for idx, r in enumerate(rows):
        q = str(r["question"]).strip()
        if "yes or no" not in q.lower():
            q = f"{q}\nAnswer the question with a single word: Yes or No."
        samples.append(
            Sample(
                sample_id=f"mme_{r.get('question_id', offset + idx)}",
                dataset="mme",
                image=_open_parquet_image(r["image"]),
                prompt=q,
                answer=str(r["answer"]).strip().lower(),
                category=str(r.get("category", "")),
            )
        )
    return samples


def load_dataset_samples(
    name: str,
    cfg_datasets: dict,
    split: str = "random",
    limit: int | None = None,
    offset: int = 0,
) -> list[Sample]:
    key = name.lower()
    if key == "pope":
        return load_pope(cfg_datasets["pope"], split=split, limit=limit, offset=offset)
    if key == "mmbench":
        return load_mmbench(cfg_datasets["mmbench"], limit=limit, offset=offset)
    if key == "gqa":
        return load_gqa(cfg_datasets["gqa_parquet"], cfg_datasets["gqa_images"], limit=limit, offset=offset)
    if key == "scienceqa":
        sqa_split = "validation" if split in ("random", "val", "validation") else split
        return load_scienceqa(cfg_datasets["scienceqa"], split=sqa_split, limit=limit, offset=offset)
    if key == "mme":
        return load_mme(cfg_datasets["mme"], limit=limit, offset=offset)
    raise ValueError(f"Unsupported dataset={name}. Supported: pope, mmbench, gqa, scienceqa, mme")


def _resolve_llava_image_path(rel_path: str, coco_train2017: str, data_root: str) -> str | None:
    if "/" not in rel_path:
        cand = os.path.join(coco_train2017, rel_path)
        return cand if os.path.exists(cand) else None
    prefix_map = {
        "coco/train2017/": coco_train2017 + "/",
        "gqa/images/": os.path.join(data_root, "GQA/images/"),
        "textvqa/train_images/": os.path.join(data_root, "TextVQA/train_images/"),
        "ocr_vqa/images/": os.path.join(data_root, "OCR-VQA/images/"),
        "vg/VG_100K/": os.path.join(data_root, "VisualGenome/VG_100K/"),
        "vg/VG_100K_2/": os.path.join(data_root, "VisualGenome/VG_100K_2/"),
    }
    for pref, target in prefix_map.items():
        if rel_path.startswith(pref):
            cand = target + rel_path[len(pref):]
            return cand if os.path.exists(cand) else None
    cand = os.path.join(data_root, rel_path)
    return cand if os.path.exists(cand) else None


def _classify_turns(turns: list[tuple[str, str]], short_max_words: int = 8) -> str:
    for u, a in turns:
        a_clean = a.strip().rstrip(".")
        if len(a_clean) == 1 and a_clean.upper() in ("A", "B", "C", "D", "E"):
            if "A." in u or "B." in u or "(A)" in u or "A:" in u:
                return "mcq"
    for _, a in turns:
        if a.strip().rstrip(".").lower() in ("yes", "no"):
            return "yn"
    if len(turns[0][1].split()) <= short_max_words:
        return "short"
    return "long"


def load_llava_instruct(
    json_path: str,
    coco_train2017: str,
    data_root: str = "/s/datasets",
    num_samples: int = 160000,
    skip_samples: int = 0,
    max_turns: int = 3,
    short_ratio: float = 0.70,
    yn_ratio: float = 0.20,
    mcq_ratio: float = 0.20,
    short_max_words: int = 8,
    seed: int = 42,
) -> list[DistillItem]:
    """Load format-stratified (MCQ / Yes-No / Short VQA / Open-ended) dialogues from mix665k.
    Per-bucket prefix slicing guarantees strictly disjoint train (skip=0) vs. unseen gate-cal (skip=N) splits.
    """
    with open(json_path) as f:
        raw = json.load(f)
    rng = random.Random(seed)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    other_short_ratio = max(0.0, short_ratio - yn_ratio - mcq_ratio)
    ratios = {
        "mcq": mcq_ratio,
        "yn": yn_ratio,
        "short": other_short_ratio,
        "long": max(0.0, 1.0 - mcq_ratio - yn_ratio - other_short_ratio),
    }

    def _alloc(n: int) -> dict[str, int]:
        out = {k: int(n * r) for k, r in ratios.items()}
        out["short"] += n - sum(out.values())
        return out

    skip_alloc = _alloc(skip_samples)
    num_alloc = _alloc(num_samples)
    need_alloc = {k: skip_alloc[k] + num_alloc[k] for k in ratios}
    buckets: dict[str, list[DistillItem]] = {k: [] for k in ratios}
    overflow: list[DistillItem] = []
    total_need = skip_samples + num_samples

    for idx in indices:
        if all(len(buckets[k]) >= need_alloc[k] for k in ratios):
            break
        entry = raw[idx]
        img_rel = entry.get("image")
        if not img_rel:
            continue
        img_path = _resolve_llava_image_path(img_rel, coco_train2017, data_root)
        if img_path is None:
            continue
        convs = entry.get("conversations", [])
        turns = []
        for j in range(0, len(convs) - 1, 2):
            if convs[j].get("from") == "human" and convs[j + 1].get("from") == "gpt":
                u = convs[j]["value"].replace("<image>\n", "").replace("\n<image>", "").replace("<image>", "").strip()
                a = convs[j + 1]["value"].strip()
                if u and a:
                    turns.append((u, a))
            if len(turns) >= max_turns:
                break
        if not turns:
            continue

        item = DistillItem(sample_id=str(entry.get("id", idx)), image_path=img_path, turns=turns)
        cat = _classify_turns(turns, short_max_words=short_max_words)
        if len(buckets[cat]) < need_alloc[cat]:
            buckets[cat].append(item)
        elif len(overflow) < total_need:
            overflow.append(item)

    selected: list[DistillItem] = []
    counts = {}
    for k in ("mcq", "yn", "short", "long"):
        part = buckets[k][skip_alloc[k] : need_alloc[k]]
        selected.extend(part)
        counts[k] = len(part)
    if len(selected) < num_samples and overflow:
        extra = overflow[: num_samples - len(selected)]
        selected.extend(extra)
        counts["overflow"] = len(extra)

    rng_out = random.Random(seed + 1 + skip_samples)
    rng_out.shuffle(selected)
    print(
        f"[load_llava_instruct] skip={skip_samples}, total={len(selected)} "
        f"(mcq={counts['mcq']}, yn={counts['yn']}, short={counts['short']}, long={counts['long']})"
    )
    return selected
