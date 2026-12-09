#!/usr/bin/env python3
"""Extract a versioned, license-attributed snapshot from installed public API docs.

Requires the pinned preparation environment; the checked-in snapshots are used for
normal training, so no downloads or exact package version are required to run it.
"""
import argparse
import importlib
import importlib.metadata as metadata
import inspect
import json
from pathlib import Path
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from posttrain_lab.data import (LABELS, description, group_records, split_groups,
                                normalized, sha256, write_jsonl, verify_splits)


def collect(module_name, limit=None, clean=False):
    mod = importlib.import_module(module_name)
    seen = set()
    rows = []
    for name in sorted(getattr(mod, "__all__", [])):
        if name.startswith("_"):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                obj = getattr(mod, name)
                doc = inspect.getdoc(obj)
        except Exception:
            continue
        if not doc or not callable(obj) or inspect.ismodule(obj):
            continue
        if inspect.isclass(obj) and issubclass(obj, (Exception, Warning)):
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        text = description(doc, name) if clean else doc[:6000]
        if len(text.split()) < (9 if clean else 30):
            continue
        rows.append({"id": module_name + "." + name, "text": text,
                     "source": module_name, "label": module_name.rsplit(".", 1)[1]})
    if limit and len(rows) > limit:
        indexes = np.random.default_rng(2026).choice(len(rows), size=limit, replace=False)
        rows = [rows[i] for i in sorted(indexes)]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    from pydoc_data.topics import topics
    corpus = [{"id": "python."+k, "source": "python-documentation", "text": v}
              for k, v in sorted(topics.items()) if len(v.split()) >= 40]
    for name in ("cluster", "decomposition", "preprocessing", "metrics", "model_selection", "ensemble", "linear_model", "neighbors", "svm", "tree", "impute", "feature_selection", "manifold"):
        corpus += [{k:v for k,v in row.items() if k != "label"} for row in collect("sklearn."+name)]
    rng = np.random.default_rng(2026)
    # Deduplicate whole documents before splitting. Group docs by source (exact doc duplicates removed).
    unique = {}
    for row in corpus:
        unique.setdefault(normalized(row["text"]), row)
    corpus = sorted(unique.values(), key=lambda r:r["id"])
    idx = rng.permutation(len(corpus)); nval = round(.15*len(corpus))
    corp = {"train": [corpus[i] for i in idx[nval:]], "validation": [corpus[i] for i in idx[:nval]]}
    rows = []
    for label in LABELS:
        rows += collect("scipy."+label, limit=85, clean=True)
    # Drop conflicting exact duplicates, collapse repeated descriptions.
    by_text = {}
    for row in rows:
        by_text.setdefault(normalized(row["text"]), []).append(row)
    rows = [sorted(g, key=lambda r:r["id"])[0] for g in by_text.values() if len({r["label"] for r in g}) == 1]
    split = split_groups(group_records(rows))
    verify_splits(split, corp)
    for name, part in corp.items():
        write_jsonl(root / f"pretrain_{name}.jsonl", part)
    for name, part in split.items():
        write_jsonl(root / f"routing_{name}.jsonl", part)
    provenance = {"python": sys.version.split()[0], "scipy": metadata.version("scipy"), "scikit-learn": metadata.version("scikit-learn"),
                  "pretraining": {k:len(v) for k,v in corp.items()}, "routing": {k:len(v) for k,v in split.items()},
                  "pretraining_chars": {k:sum(len(r["text"]) for r in v) for k,v in corp.items()},
                  "sha256": {p.name:sha256(p) for p in sorted(root.glob("*.jsonl"))}}
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(json.dumps(provenance, indent=2))

if __name__ == "__main__":
    main()
