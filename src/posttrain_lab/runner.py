"""Run the experiment, persist predictions, checkpoints and provenance."""
from __future__ import annotations
from collections import defaultdict
import json
import platform
import time
import shutil
from pathlib import Path
import numpy as np
import torch
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .data import LABELS, corrupt, load_data, sha256, write_jsonl
from .evaluate import scores
from .model import save_checkpoint, load_checkpoint
from .tokenizer import fit_tokenizer, Tokenizer
from .train import pretrain, fine_tune


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def baseline(train,test):
    start=time.perf_counter()
    vectorizer=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=2,sublinear_tf=True)
    x=vectorizer.fit_transform([r["text"] for r in train]); y=[r["label"] for r in train]
    model=LogisticRegression(max_iter=500,C=4.,random_state=2026).fit(x,y)
    prob=model.predict_proba(vectorizer.transform([r["text"] for r in test]))[:,[list(model.classes_).index(k) for k in LABELS]]
    result=[{"id":r["id"],"group":r["group"],"true":r["label"],"prediction":LABELS[int(p.argmax())],
             "probabilities":p.tolist(),"format_valid":None,"exact_generation":None} for r,p in zip(test,prob)]
    return result,{"training_seconds":time.perf_counter()-start,"parameters":int(model.coef_.size+model.intercept_.size)}


def lexical_baselines(split,tok,context):
    """Full-description and context-matched classical baselines."""
    matched = {k:[dict(r,text=tok.sp.decode(tok.encode(r["text"])[:context-4])) for r in split[k]] for k in ("train","test")}
    for name,data in (("tfidf_logreg",split),("tfidf_matched",matched)):
        pred,meta=baseline(data["train"],data["test"])
        yield name,pred,meta


def bootstrap_delta(rows,clean="lora8_clean",other="lora8_noise",n_boot=1000,seed=117):
    """Paired group bootstrap on the fixed test set, averaging correctness over matched seeds."""
    selected=defaultdict(dict)
    for row in rows:
        if row["arm"] in (clean,other):
            selected[(row["seed"],row["id"])][row["arm"]]=row
    per_group=defaultdict(list)
    for pair in selected.values():
        if set(pair)!={clean,other}:
            raise ValueError("Unpaired predictions")
        a,b=pair[clean],pair[other]
        per_group[a["group"]].append(int(a["prediction"]==a["true"])-int(b["prediction"]==b["true"]))
    if not per_group:
        return None
    arrays=[np.array(v) for v in per_group.values()]
    sums=np.array([a.sum() for a in arrays]); sizes=np.array([len(a) for a in arrays]); rng=np.random.default_rng(seed)
    sampled=rng.integers(0,len(arrays),size=(n_boot,len(arrays)))
    draws=sums[sampled].sum(1)/sizes[sampled].sum(1)
    return {"comparison":f"{clean} minus {other}","accuracy_delta":float(sums.sum()/sizes.sum()),
            "interval_95":np.quantile(draws,[.025,.975]).tolist(),"test_groups":len(arrays),"replicates":n_boot}


def run(data:Path,cfg:dict,out:Path,device="cpu",base_run:Path|None=None):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory is not empty: {out}")
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(cfg["threads"])
    split,corpus=load_data(data)
    if base_run is None:
        tok=fit_tokenizer(corpus["train"],out/"tokenizer.model",cfg["vocab_size"])
        model,history,pre=pretrain(cfg,tok,corpus,device)
        save_checkpoint(out/"pretrained.pt",model)
        write_json(out/"pretraining.json",history)
    else:
        previous=json.loads((base_run/"summary.json").read_text())
        for key in ("vocab_size","context","width","layers","heads","base_seed","pretrain_steps"):
            if previous["config"][key]!=cfg[key]:
                raise ValueError(f"Base model configuration differs: {key}")
        hashes={p.name:sha256(p) for p in sorted(data.glob("*.jsonl"))}
        if hashes!=previous["dataset_sha256"]:
            raise ValueError("Base run used different data")
        model=load_checkpoint(base_run/"pretrained.pt",device)
        pre=previous["pretraining"]
        for name in ("tokenizer.model","pretrained.pt","pretraining.json"):
            shutil.copyfile(base_run/name,out/name)
        tok=Tokenizer(out/"tokenizer.model")
    all_pred=[]; histories=[]; runs=[]; selected_checkpoints=set()
    for name,pred,meta in lexical_baselines(split,tok,cfg["context"]):
        all_pred += [dict(r,arm=name,seed=2026) for r in pred]
        runs.append(dict(meta,arm=name,seed=2026,**scores(pred)))
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            train_rows,quality=corrupt(split["train"],arm["data"],seed,cfg["noise_fraction"])
            fitted,hist,pred,meta=fine_tune(model,cfg,tok,train_rows,split["validation"],split["test"],arm,seed,device)
            key=dict(arm=arm["name"],seed=seed)
            all_pred += [dict(r,**key) for r in pred]
            histories += [dict(h,**key) for h in hist]
            row=dict(meta,**key,**scores(pred),quality=quality)
            runs.append(row)
            if arm["name"] in {"full_clean","lora8_clean","lora8_tokens_clean"} and arm["name"] not in selected_checkpoints:
                save_checkpoint(out/(arm["name"]+".pt"),fitted,arm["rank"])
                selected_checkpoints.add(arm["name"])
            print(f"{arm['name']:17s} seed={seed} acc={row['accuracy']:.3f} macro_f1={row['macro_f1']:.3f} format={row['format_valid']:.3f}",flush=True)
    write_jsonl(out/"predictions.jsonl",all_pred)
    write_jsonl(out/"training_history.jsonl",histories)
    write_json(out/"runs.json",runs)
    groups=defaultdict(list)
    for r in runs:
        groups[r["arm"]].append(r)
    summary={}
    for arm,group in groups.items():
        summary[arm]={"runs":len(group)}
        for metric in ("accuracy","macro_f1","nll","ece","format_valid","exact_generation","training_seconds","trainable_parameters","trainable_fraction"):
            v=[r[metric] for r in group if metric in r]
            if v:
                summary[arm][metric]={"mean":float(np.mean(v)),"sd":float(np.std(v,ddof=1)) if len(v)>1 else None}
    comparisons=[]
    available=set(groups)
    for other in ("lora8_noise","lora8_duplicate","lora8_combined"):
        if {"lora8_clean",other}<=available:
            comparisons.append(bootstrap_delta(all_pred,other=other))
    result={"pretraining":pre,"summary":summary,"comparisons":comparisons,"data_counts":{k:len(v) for k,v in split.items()},
            "config":cfg,"base_run_reused":base_run is not None,"environment":{"python":platform.python_version(),"torch":torch.__version__,"sklearn":sklearn.__version__,"device":str(device),"platform":platform.platform()},
            "dataset_sha256":{p.name:sha256(p) for p in sorted(data.glob("*.jsonl"))}}
    write_json(out/"summary.json",result)
    return result
