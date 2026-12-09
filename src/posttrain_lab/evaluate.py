"""Answer correctness, format validity and probability calibration."""
from __future__ import annotations
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss
from torch.nn import functional as F
from .data import LABELS


def ece(probs, y, bins=10):
    """Top-label expected calibration error, equally spaced confidence bins."""
    probs, y = np.asarray(probs), np.asarray(y)
    confidence = probs.max(axis=1); correct = probs.argmax(axis=1) == y
    index = np.minimum((confidence*bins).astype(int), bins-1)
    return float(sum((index == b).mean()*abs(confidence[index==b].mean()-correct[index==b].mean())
                     for b in range(bins) if (index==b).any()))


def scores(rows):
    y = np.array([LABELS.index(r["true"]) for r in rows]); p = np.array([r["probabilities"] for r in rows], dtype=np.float64); p /= p.sum(axis=1, keepdims=True); pred = p.argmax(axis=1)
    out = {"accuracy": float(accuracy_score(y,pred)), "macro_f1":float(f1_score(y,pred,labels=range(len(LABELS)),average="macro",zero_division=0)),
           "nll":float(log_loss(y,p,labels=range(len(LABELS)))),"ece":ece(p,y),"n_test":len(y)}
    if rows[0].get("format_valid") is not None:
        out["format_valid"] = float(np.mean([r["format_valid"] for r in rows]))
        out["exact_generation"] = float(np.mean([r["exact_generation"] for r in rows]))
    return out


@torch.inference_mode()
def evaluate_routing(model, dataset, batch_size, device, predictions=False):
    model.eval()
    loss_sum = 0.; n = 0; rows = []
    ids = torch.tensor([dataset.tok.label_ids[k] for k in LABELS], device=device)
    for start in range(0,len(dataset.rows),batch_size):
        indexes = list(range(start,min(start+batch_size,len(dataset.rows))))
        tokens, positions, targets = dataset.batch(indexes,device)
        logits = model(tokens,positions)
        loss_sum += F.cross_entropy(logits.flatten(0,1),targets.flatten(),reduction="sum").item()
        n += targets.numel()
        if not predictions:
            continue
        probs = logits[:,0,ids].softmax(-1)
        generated = logits[:,0].argmax(-1)
        # Unrestricted generation: EOS must follow the model's own predicted token.
        generated_input = tokens.clone()
        generated_input[torch.arange(len(indexes),device=device),positions[:,1]] = generated
        next_token = model(generated_input,positions[:,1:2])[:,0].argmax(-1)
        for j,i in enumerate(indexes):
            row = dataset.rows[i]; g = int(generated[j]); eos = int(next_token[j]) == dataset.tok.eos
            valid = g in dataset.tok.label_ids.values() and eos
            rows.append({"id":row["id"],"group":row["group"],"true":row["label"],
                         "prediction":LABELS[int(probs[j].argmax())],"probabilities":probs[j].cpu().tolist(),
                         "generated_token":g,"format_valid":bool(valid),
                         "exact_generation":bool(valid and g==int(targets[j,0]))})
    return loss_sum/n,rows
