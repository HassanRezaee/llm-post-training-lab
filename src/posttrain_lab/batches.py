"""Document-local causal windows and response-only supervised batches."""
from __future__ import annotations

import numpy as np
import torch


class CausalCorpus:
    def __init__(self, rows, tokenizer, context):
        self.context = context
        self.docs = [[tokenizer.bos]+tokenizer.encode(r["text"])+[tokenizer.eos] for r in rows]
        self.docs = [np.asarray(x, dtype=np.int64) for x in self.docs if len(x) > context]
        if not self.docs:
            raise ValueError("No sufficiently long pretraining documents")
        self.weights = np.array([len(d)-context for d in self.docs], dtype=float)
        self.weights /= self.weights.sum()

    def batch(self, rng, count, device="cpu"):
        items = []
        for i in rng.choice(len(self.docs), size=count, p=self.weights):
            d = self.docs[i]
            start = rng.integers(0, len(d)-self.context)
            items.append(d[start:start+self.context+1])
        full = torch.tensor(np.stack(items), device=device)
        return full[:, :-1], full[:, 1:]


class RoutingData:
    def __init__(self, rows, tokenizer, context):
        self.rows = rows
        self.tok = tokenizer
        self.prompts = [tokenizer.prompt(r["text"],context) for r in rows]
        self.labels = [tokenizer.label_ids[r["label"]] for r in rows]
        self.context = context

    def batch(self, indices, device="cpu"):
        prompts = [self.prompts[i] for i in indices]
        labels = [self.labels[i] for i in indices]
        length = max(map(len,prompts))+1
        tokens = torch.full((len(prompts),length), self.tok.pad, dtype=torch.long)
        positions = torch.empty((len(prompts),2), dtype=torch.long)
        for j,(prompt,label) in enumerate(zip(prompts,labels)):
            tokens[j,:len(prompt)+1] = torch.tensor(prompt+[label])
            positions[j] = torch.tensor([len(prompt)-1,len(prompt)])
        targets = torch.tensor([[label,self.tok.eos] for label in labels], dtype=torch.long)
        return tokens.to(device), positions.to(device), targets.to(device)
