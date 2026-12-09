#!/usr/bin/env python3
"""Optional PEFT/QLoRA run on an open-weight causal LM. Not reference-tested.

No paid service or upload is used. Downloads public weights unless a local model
path is supplied. Records a fixed-budget experiment; no claims of GPU results.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from posttrain_lab.data import LABELS, corrupt, load_data, write_jsonl
from posttrain_lab.hf_data import make_example, collate
from posttrain_lab.train import seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--revision", default=None, help="Pin a model revision for reproducibility")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--quantize", action="store_true", help="4-bit NF4 base on CUDA only")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--context", type=int, default=192)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--quality", choices=["clean", "noise", "duplicate", "combined"], default="clean")
    args = parser.parse_args()
    if args.quantize and (args.device != "cuda" or not torch.cuda.is_available()):
        parser.error("4-bit NF4 mode requires available CUDA hardware")
    if args.steps < 1 or args.batch_size < 1 or args.rank < 1:
        parser.error("Steps, batch size and rank must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output directory must be empty")
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    seed_all(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    split, _ = load_data(args.data)
    train_rows, quality = corrupt(split["train"], args.quality, args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=False)
    if tok.eos_token_id is None:
        raise ValueError("Model must define an EOS token")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    options = {"revision":args.revision,"trust_remote_code":False}
    if args.quantize:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        options.update(device_map={"":torch.cuda.current_device()},torch_dtype=dtype,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype))
    base = AutoModelForCausalLM.from_pretrained(args.model, **options)
    resolved_revision = getattr(base.config,"_commit_hash",None)
    if args.quantize:
        base = prepare_model_for_kbit_training(base)
    else:
        base = base.to(args.device)
    base.config.use_cache=False
    model = get_peft_model(base,LoraConfig(r=args.rank,lora_alpha=2*args.rank,target_modules="all-linear",
        bias="none",task_type="CAUSAL_LM"))
    train = [make_example(tok,r["text"],r["label"],args.context) for r in train_rows]
    val = [make_example(tok,r["text"],r["label"],args.context) for r in split["validation"]]
    def batch(rows):
        return {k:v.to(args.device) for k,v in collate(rows,pad).items()}
    @torch.no_grad()
    def validation():
        model.eval();total=0.;count=0
        for i in range(0,len(val),args.batch_size):
            x=batch(val[i:i+args.batch_size]); n=int((x["labels"][:,1:]!=-100).sum())
            total += float(model(**x).loss)*n;count+=n
        return total/count
    rng=np.random.default_rng(args.seed+734)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr)
    history=[];best=float("inf");best_state=None;pending=[];started=time.perf_counter()
    for step in range(args.steps+1):
        if step:
            model.train();rows=[train[i] for i in rng.integers(0,len(train),size=args.batch_size)]
            opt.zero_grad(set_to_none=True);loss=model(**batch(rows)).loss;loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();pending.append(float(loss.detach()))
        if step%20==0 or step==args.steps:
            loss=validation();history.append({"step":step,"training_loss":float(np.mean(pending)) if pending else None,"validation_loss":loss});pending=[]
            if loss<best:
                best=loss;best_state={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
            print(step,loss,flush=True)
    set_peft_model_state_dict(model,best_state)
    model.eval(); predictions=[]
    with torch.no_grad():
        for row in split["test"]:
            # Rank all legal responses by conditional log likelihood, including EOS.
            # This is not the single-token benchmark's exact metric: labels have different lengths.
            examples=[make_example(tok,row["text"],label,args.context) for label in LABELS]
            # Force the same description truncation for every candidate by using the shortest prompt.
            prompt=min((e["prompt"] for e in examples),key=len)
            # make_example truncates description before the suffix, so shortest prompt contains full suffix.
            candidates=[]
            for e in examples:
                target=[v for v in e["labels"] if v!=-100]
                candidates.append({"input_ids":prompt+target,"labels":[-100]*len(prompt)+target})
            x=batch(candidates); logits=model(input_ids=x["input_ids"],attention_mask=x["attention_mask"]).logits[:,:-1].float()
            y=x["labels"][:,1:];valid=y!=-100
            lp=logits.log_softmax(-1).gather(-1,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            # Length-normalized candidate score, explicitly different from likelihood sum.
            scores=(lp*valid).sum(-1)/valid.sum(-1)
            predictions.append({"id":row["id"],"group":row["group"],"true":row["label"],"prediction":LABELS[int(scores.argmax())],"candidate_mean_logp":scores.cpu().tolist()})
    model.save_pretrained(args.out/"adapter",safe_serialization=True)
    tok.save_pretrained(args.out/"tokenizer")
    write_jsonl(args.out/"predictions.jsonl",predictions)
    from sklearn.metrics import f1_score
    summary={"model":args.model,"revision":resolved_revision or args.revision,"quantized":args.quantize,"rank":args.rank,"quality":quality,
        "seed":args.seed,"steps":args.steps,"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "accuracy":float(np.mean([r["true"]==r["prediction"] for r in predictions])),"macro_f1":float(f1_score([r["true"] for r in predictions],[r["prediction"] for r in predictions],labels=LABELS,average="macro",zero_division=0)),
        "best_validation_loss":best,"seconds":time.perf_counter()-started,"history":history,"evaluation":"length-normalized candidate log likelihood including EOS"}
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
