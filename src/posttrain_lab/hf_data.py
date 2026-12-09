"""Tokenizer-independent response masking for the optional PEFT experiment."""
from __future__ import annotations

from .data import LABELS


def make_example(tokenizer, text: str, label: str, context: int):
    """Separate prompt/response tokenization defines an explicit token boundary."""
    if label not in LABELS:
        raise ValueError(label)
    prefix = "Route this technical API description to one of: " + ", ".join(LABELS) + ".\nDescription: "
    suffix = "\nModule:"
    head = tokenizer.encode(prefix, add_special_tokens=False)
    tail = tokenizer.encode(suffix, add_special_tokens=False)
    target = tokenizer.encode(" " + label, add_special_tokens=False) + [tokenizer.eos_token_id]
    available = context - len(head) - len(tail) - len(target)
    if available < 1:
        raise ValueError("Context too short for prompt and response")
    prompt = head + tokenizer.encode(text, add_special_tokens=False)[:available] + tail
    return {"input_ids": prompt + target, "labels": [-100]*len(prompt) + target, "prompt": prompt}


def collate(examples, pad):
    import torch
    size = max(len(x["input_ids"]) for x in examples)
    ids = torch.full((len(examples),size),pad,dtype=torch.long)
    labels = torch.full_like(ids,-100)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(examples):
        n = len(row["input_ids"])
        ids[i,:n] = torch.tensor(row["input_ids"])
        labels[i,:n] = torch.tensor(row["labels"])
        mask[i,:n] = 1
    return {"input_ids":ids, "labels":labels, "attention_mask":mask}
