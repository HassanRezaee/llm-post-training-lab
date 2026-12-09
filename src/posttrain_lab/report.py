"""Rebuild figures and a standalone HTML report from recorded experiments."""
from __future__ import annotations
import base64
from collections import defaultdict
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from .data import LABELS,read_jsonl

NAMES={"tfidf_logreg":"TF-IDF / full text", "tfidf_matched":"TF-IDF / matched context", "full_clean":"Pretrained / full", "scratch_full":"Scratch / full", "lora2_clean":"LoRA r=2", "lora8_clean":"LoRA r=8", "lora16_clean":"LoRA r=16", "lora8_noise":"LoRA r=8 / noise", "lora8_duplicate":"LoRA r=8 / duplicates", "lora8_combined":"LoRA r=8 / both", "full_noise":"Full / noise", "full_duplicate":"Full / duplicates", "full_combined":"Full / both", "lora8_tokens_clean":"LoRA + task tokens", "lora8_tokens_noise":"LoRA + task tokens / noise"}


def save(fig,out,name):
    path=out/(name+".png")
    fig.savefig(path,dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return path


def curve(ax, histories, arm, field):
    selected=[r for r in histories if r["arm"]==arm and r[field] is not None]
    groups=defaultdict(list)
    for row in selected: groups[row["step"]].append(row[field])
    if not groups: return
    steps=sorted(groups); mean=np.array([np.mean(groups[t]) for t in steps]); sd=np.array([np.std(groups[t],ddof=1) if len(groups[t])>1 else 0. for t in steps])
    line,=ax.plot(steps,mean,marker="o",markersize=3,label=NAMES.get(arm,arm))
    ax.fill_between(steps,mean-sd,mean+sd,color=line.get_color(),alpha=.12,linewidth=0)


def render(out:Path, extra:Path|None=None):
    reference=json.loads((out/"summary.json").read_text()); summary=dict(reference["summary"])
    runs=json.loads((out/"runs.json").read_text()); hist=read_jsonl(out/"training_history.jsonl"); pred=read_jsonl(out/"predictions.jsonl")
    comparisons=list(reference["comparisons"])
    if extra:
        from .runner import bootstrap_delta
        ext=json.loads((extra/"summary.json").read_text())
        summary.update({k:v for k,v in ext["summary"].items() if not k.startswith("tfidf_")})
        runs+= [r for r in json.loads((extra/"runs.json").read_text()) if not r["arm"].startswith("tfidf_")]
        hist+=read_jsonl(extra/"training_history.jsonl")
        pred+= [r for r in read_jsonl(extra/"predictions.jsonl") if not r["arm"].startswith("tfidf_")]
        for a,b in [("full_clean","full_noise"),("full_clean","full_duplicate"),("full_clean","full_combined"),("lora8_tokens_clean","lora8_tokens_noise"),("lora8_tokens_clean","lora8_clean")]:
            if a in summary and b in summary: comparisons.append(bootstrap_delta(pred,a,b))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.17,"axes.titleweight":"bold","figure.facecolor":"white"})
    plots=[]
    pre=json.loads((out/"pretraining.json").read_text())
    fig,ax=plt.subplots(figsize=(8.4,4.1),layout="constrained")
    ax.plot([r["step"] for r in pre if r["train_loss"] is not None],[r["train_loss"] for r in pre if r["train_loss"] is not None],label="Training (interval mean)",lw=2)
    ax.plot([r["step"] for r in pre],[r["validation_loss"] for r in pre],label="Fixed validation windows",lw=2,marker="o",ms=3)
    ax.set(xlabel="Optimizer step",ylabel="Next-token cross-entropy (nats)",title="Causal pretraining on real technical documentation")
    ax.legend(frameon=False);plots.append(save(fig,out,"pretraining_loss"))
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for arm in ("scratch_full","full_clean","lora8_clean","lora8_tokens_clean"):
        curve(axes[0],hist,arm,"train_loss");curve(axes[1],hist,arm,"validation_loss")
    for ax,title in zip(axes,("Training loss","Validation loss (clean labels)")):
        ax.set(xlabel="Optimizer step",ylabel="Response-token cross-entropy",title=title)
    axes[1].legend(frameon=False,fontsize=8);fig.suptitle("Supervised fine-tuning | mean ± seed standard deviation",fontsize=14,fontweight="bold")
    plots.append(save(fig,out,"finetuning_loss"))
    arms=sorted(summary,key=lambda k:summary[k]["macro_f1"]["mean"])
    fig,ax=plt.subplots(figsize=(10,max(4.6,.35*len(arms)+1.2)),layout="constrained")
    y=np.arange(len(arms));v=[summary[k]["macro_f1"]["mean"] for k in arms];err=[summary[k]["macro_f1"]["sd"] or 0 for k in arms]
    ax.barh(y,v,xerr=err,capsize=3,alpha=.8)
    for i,k in enumerate(arms):
        rr=[r["macro_f1"] for r in runs if r["arm"]==k];ax.scatter(rr,[i]*len(rr),s=13,facecolors="white",edgecolors="black",zorder=4)
    ax.set(yticks=y,yticklabels=[NAMES.get(k,k) for k in arms],xlim=(0,1),xlabel="Macro F1 (held-out API descriptions)",title="A strong lexical baseline is difficult to beat")
    plots.append(save(fig,out,"heldout_performance"))
    fig,axes=plt.subplots(1,2,figsize=(11.7,4.5),layout="constrained")
    for ax, prefix,title in [(axes[0],"lora8_","LoRA rank 8"),(axes[1],"full_","Full fine-tuning")]:
        keys=[prefix+x for x in ("clean","noise","duplicate","combined") if prefix+x in summary]
        if not keys: continue
        x=np.arange(len(keys)); vals=[summary[k]["accuracy"]["mean"] for k in keys]; errs=[summary[k]["accuracy"]["sd"] or 0 for k in keys]
        ax.bar(x,vals,yerr=errs,capsize=4,alpha=.8)
        for i,k in enumerate(keys):
            rr=[r["accuracy"] for r in runs if r["arm"]==k];ax.scatter([i]*len(rr),rr,s=18,facecolors="white",edgecolors="black",zorder=4)
        ax.set(xticks=x,xticklabels=[k.removeprefix(prefix) for k in keys],ylim=(0,1),ylabel="Accuracy",title=title)
    fig.suptitle("Matched row count and update budget: clean vs corrupted labels and duplicates",fontsize=13,fontweight="bold")
    plots.append(save(fig,out,"data_quality"))
    fig,ax=plt.subplots(figsize=(8.4,4.8),layout="constrained")
    for k in ("lora2_clean","lora8_clean","lora16_clean","lora8_tokens_clean","full_clean","scratch_full"):
        if k not in summary:continue
        r=summary[k];xx=r["trainable_parameters"]["mean"];yy=r["macro_f1"]["mean"]
        ax.errorbar(xx,yy,yerr=r["macro_f1"]["sd"] or 0,fmt="o",capsize=3,label=NAMES[k],ms=7)
    ax.set(xscale="log",xlabel="Trainable parameters (log scale)",ylabel="Macro F1",ylim=(0,1),title="Parameter efficiency and task quality")
    ax.legend(frameon=False,fontsize=8,loc="upper left");plots.append(save(fig,out,"parameter_efficiency"))
    selected=[k for k in ("tfidf_matched","scratch_full","lora8_clean") if k in summary]
    fig,axes=plt.subplots(1,len(selected),figsize=(max(5,4.6*len(selected)),4.2),layout="constrained",squeeze=False)
    axes=axes[0]
    for ax,k in zip(axes,selected):
        rows=[r for r in pred if r["arm"]==k and r["seed"]==(2026 if k.startswith("tfidf_") else reference["config"]["seeds"][0])]
        mat=confusion_matrix([r["true"] for r in rows],[r["prediction"] for r in rows],labels=LABELS,normalize="true")
        image=ax.imshow(mat,vmin=0,vmax=1,cmap="Blues");ax.grid(False);ax.set_xticks(range(len(LABELS)),LABELS,rotation=50,ha="right",fontsize=8);ax.set_yticks(range(len(LABELS)),LABELS,fontsize=8)
        ax.set_title(NAMES[k],fontsize=10);ax.set(xlabel="Predicted",ylabel="Actual")
    fig.colorbar(image,ax=axes,shrink=.8,label="Fraction of true class");fig.suptitle("Error structure | baseline and first training seed",fontsize=13,fontweight="bold")
    plots.append(save(fig,out,"confusion_matrices"))
    table=[]
    for k in reversed(arms):
        r=summary[k];fmt=r.get("format_valid",{}).get("mean");param=r.get("trainable_parameters",{}).get("mean")
        table.append(f"<tr><td>{html.escape(NAMES.get(k,k))}</td><td>{r['runs']}</td><td>{r['accuracy']['mean']:.3f}</td><td>{r['macro_f1']['mean']:.3f}</td><td>{r['nll']['mean']:.3f}</td><td>{r['ece']['mean']:.3f}</td><td>{fmt:.3f}</td><td>{param:,.0f}</td></tr>" if fmt is not None else f"<tr><td>{html.escape(NAMES.get(k,k))}</td><td>{r['runs']}</td><td>{r['accuracy']['mean']:.3f}</td><td>{r['macro_f1']['mean']:.3f}</td><td>{r['nll']['mean']:.3f}</td><td>{r['ece']['mean']:.3f}</td><td>—</td><td>—</td></tr>")
    intervals="".join(f"<tr><td>{html.escape(r['comparison'])}</td><td>{r['accuracy_delta']:+.3f}</td><td>[{r['interval_95'][0]:+.3f}, {r['interval_95'][1]:+.3f}]</td><td>{r['test_groups']}</td></tr>" for r in comparisons if r)
    imgs="".join(f'<figure><img alt="{p.stem.replace("_"," ")}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"></figure>' for p in plots)
    n_models=len([r for r in runs if not r["arm"].startswith("tfidf_")])
    info=f"{reference['pretraining']['parameters']:,} parameters · {reference['pretraining']['tokens_seen']:,} pretraining tokens · {n_models} neural fine-tuning runs · {reference['data_counts']['test']} test records"
    doc=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LLM Post-Training Lab | Reference report</title><style>body{{font:15px/1.6 system-ui,sans-serif;background:#f2f4f5;color:#20323b;margin:0}}main{{max-width:1100px;margin:30px auto;padding:30px;background:white}}h1{{font-size:32px;letter-spacing:-.7px}}h2{{margin-top:2rem;border-bottom:1px solid #dce3e8;padding-bottom:.4rem}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid #e2e6ea;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#eef2f5}}figure{{margin:24px 0}}img{{max-width:100%}}.meta{{color:#4c6771}}.note{{padding:12px 15px;background:#edf4f5;border-left:4px solid #357d88}}</style><main><h1>LLM Post-Training Lab</h1><p class="meta">{info}</p><p class="note">Real API documentation; compact causal decoder; controlled data corruption. This is a CPU-scale experiment, not a large pretrained model benchmark. The follow-up, if included, was added after inspecting the first run and is exploratory.</p><h2>Held-out evaluation</h2><div style="overflow-x:auto"><table><thead><tr><th>Method</th><th>Runs</th><th>Accuracy</th><th>Macro F1</th><th>NLL</th><th>ECE</th><th>Valid format</th><th>Trainable params</th></tr></thead><tbody>{''.join(table)}</tbody></table></div><h2>Measured training and evaluation figures</h2>{imgs}<h2>Paired accuracy differences</h2><table><thead><tr><th>Comparison</th><th>Δ accuracy</th><th>95% group-bootstrap interval</th><th>Groups</th></tr></thead><tbody>{intervals}</tbody></table><p>Intervals condition on the fixed dataset and trained runs. They are descriptive, not population guarantees; neural runs share a base checkpoint. Accuracy is candidate-label argmax; format validity is independently measured using unrestricted greedy generation. NLL and ECE use probabilities normalized over candidate labels. The dataset contains imbalanced groups and is not representative of customer support messages.</p><h2>Reproducibility</h2><p>Every plotted value is derived from the stored JSON/JSONL records. See configs, data provenance, and the README for reproduction commands. No network is required for the reference run.</p></main></html>'''
    (out/"report.html").write_text(doc,encoding="utf-8")
    (out/"combined_summary.json").write_text(json.dumps({"summary":summary,"comparisons":comparisons,"neural_runs":n_models,"followup_included":bool(extra)},indent=2)+"\n")
