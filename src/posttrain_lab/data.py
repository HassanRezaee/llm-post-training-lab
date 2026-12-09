"""Real documentation snapshots, grouped splits, and controlled training defects."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

LABELS = ("fft", "integrate", "interpolate", "linalg", "ndimage", "optimize", "signal", "stats")


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def description(doc: str, symbol: str) -> str:
    """Extract prose before the first NumPy-style section, redact the target API name."""
    doc = re.split(r"\n(?:Parameters|Returns|Yields|Attributes|Methods|See Also|Notes|Examples|References|Raises|Warns|Other Parameters)\s*\n[-=]+", doc, maxsplit=1)[0]
    doc = re.sub(r"\n\s*\.\. [^\n]+(?:\n +[^\n]+)*", " ", doc)
    doc = re.sub(r"(?m)^\s*\w+\([^\n]*\)\s*$", " ", doc)
    doc = re.sub(r":[\w:]+:`([^`]+)`", r"\1", doc)
    doc = re.sub(r"\b(?:scipy|sklearn)\.[\w.]+", "[API]", doc)
    doc = re.sub(r"(?<!\w)" + re.escape(symbol) + r"(?!\w)", "[API]", doc, flags=re.I)
    doc = re.sub(r"[`*]", "", doc)
    words = doc.split()
    return " ".join(words[:85]).strip()


def shingles(text: str) -> set[tuple[str, ...]]:
    words = normalized(text).split()
    return set(zip(words, words[1:], words[2:])) or {(w,) for w in words}


def group_records(records: list[dict], threshold: float = .62) -> list[dict]:
    """Group related near-duplicate descriptions globally, without using model predictions."""
    records = sorted(records, key=lambda r: r["id"])
    parent = list(range(len(records)))
    sets = [shingles(r["text"]) for r in records]
    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, a in enumerate(sets):
        for j in range(i):
            b = sets[j]
            if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < threshold:
                continue
            if len(a & b) / len(a | b) >= threshold:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[find(i)].append(record)
    # Conflicting groups are excluded instead of assigning ambiguous labels.
    out = []
    for group in groups.values():
        if len({r["label"] for r in group}) > 1:
            continue
        group_id = min(r["id"] for r in group)
        out.extend(dict(r, group=group_id) for r in group)
    return out


def split_groups(records: list[dict], seed: int = 2026) -> dict[str, list[dict]]:
    """Stratified group split. Assignment is fixed before any training/corruption."""
    rng = np.random.default_rng(seed)
    output = {"train": [], "validation": [], "test": []}
    for label in LABELS:
        groups = defaultdict(list)
        for record in records:
            if record["label"] == label:
                groups[record["group"]].append(record)
        keys = sorted(groups)
        if len(keys) < 5:
            raise ValueError(f"Too few independent groups for {label}")
        rng.shuffle(keys)
        n_test = max(1, round(.20 * len(keys)))
        n_val = max(1, round(.15 * len(keys)))
        for key in keys[:n_test]:
            output["test"].extend(groups[key])
        for key in keys[n_test:n_test+n_val]:
            output["validation"].extend(groups[key])
        for key in keys[n_test+n_val:]:
            output["train"].extend(groups[key])
    return {k: sorted(v, key=lambda r: r["id"]) for k, v in output.items()}


def load_data(root: Path) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    split = {k: read_jsonl(root / f"routing_{k}.jsonl") for k in ("train", "validation", "test")}
    corpus = {k: read_jsonl(root / f"pretrain_{k}.jsonl") for k in ("train", "validation")}
    verify_splits(split, corpus)
    return split, corpus


def verify_splits(split: dict, corpus: dict) -> None:
    for field in ("id", "group"):
        seen = set()
        for name in ("train", "validation", "test"):
            current = {r[field] for r in split[name]}
            if seen & current:
                raise ValueError(f"Cross-split {field} leakage")
            seen |= current
    texts = set()
    for name in ("train", "validation", "test"):
        rows = split[name]
        if not rows or set(r["label"] for r in rows) != set(LABELS):
            raise ValueError(f"Missing class in {name}")
        current = {normalized(r["text"]) for r in rows}
        if texts & current:
            raise ValueError("Cross-split exact description leakage")
        texts |= current
    ids = {r["id"] for r in corpus["train"]}
    if ids & {r["id"] for r in corpus["validation"]}:
        raise ValueError("Pretraining document leakage")
    if texts & {normalized(r["text"]) for part in corpus.values() for r in part}:
        raise ValueError("Exact document overlap between pretraining and task")


def corrupt(rows: list[dict], kind: str, seed: int, fraction: float = .25) -> tuple[list[dict], dict]:
    """Preserve row count and class-stratified exposure; change quality, not steps.

    duplicate: retain ~60% of unique examples per class, fill with repeated draws.
    noise: flip ~25% of row labels to different classes.
    combined: both, applied in that order. Only training rows are accepted by caller.
    """
    if kind not in {"clean", "noise", "duplicate", "combined"}:
        raise ValueError(kind)
    rng = np.random.default_rng(seed)
    result = [dict(r, original_label=r["label"]) for r in rows]
    if kind in {"duplicate", "combined"}:
        reduced = []
        for label in LABELS:
            group = [r for r in result if r["label"] == label]
            order = rng.permutation(len(group))
            keep = max(1, round(.60 * len(group)))
            retained = [group[i] for i in order[:keep]]
            reduced.extend(retained + [dict(retained[i]) for i in rng.integers(0, keep, size=len(group)-keep)])
        result = reduced
    if kind in {"noise", "combined"}:
        for i in rng.choice(len(result), size=round(fraction*len(result)), replace=False):
            old = result[i]["label"]
            result[i] = dict(result[i], label=str(rng.choice([x for x in LABELS if x != old])))
    result = [result[i] for i in rng.permutation(len(result))]
    return result, {"rows": len(result), "unique": len({r["id"] for r in result}),
                    "flipped": sum(r["label"] != r["original_label"] for r in result),
                    "label_counts": dict(Counter(r["label"] for r in result))}
