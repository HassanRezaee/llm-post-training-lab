"""Fixed-budget causal pretraining and response-only supervised fine-tuning."""
from __future__ import annotations
import copy
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from .batches import CausalCorpus, RoutingData
from .evaluate import evaluate_routing
from .model import Decoder, ModelConfig, apply_lora, count_parameters


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device).startswith("mps"):
        torch.mps.synchronize()


def optimize_step(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()


@torch.inference_mode()
def pretrain_validation(model, data, cfg, device):
    model.eval()
    rng = np.random.default_rng(cfg["base_seed"]+999)
    values = []
    for _ in range(cfg["validation_batches"]):
        x,y=data.batch(rng,cfg["batch_size"],device)
        values.append(F.cross_entropy(model(x).flatten(0,1),y.flatten()).item())
    return float(np.mean(values))


def pretrain(cfg,tok,corpus,device):
    seed_all(cfg["base_seed"])
    model_cfg=ModelConfig(tok.size,cfg["context"],cfg["width"],cfg["layers"],cfg["heads"])
    model=Decoder(model_cfg).to(device)
    train=CausalCorpus(corpus["train"],tok,model_cfg.context)
    val=CausalCorpus(corpus["validation"],tok,model_cfg.context)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["pretrain_lr"],weight_decay=.01)
    rng=np.random.default_rng(cfg["base_seed"])
    history=[]; best=float("inf"); best_state=None; pending=[]
    sync(device); started=time.perf_counter()
    for step in range(cfg["pretrain_steps"]+1):
        if step:
            model.train(); x,y=train.batch(rng,cfg["batch_size"],device)
            loss=F.cross_entropy(model(x).flatten(0,1),y.flatten())
            optimize_step(model,opt,loss); pending.append(float(loss.detach()))
        if step%cfg["pretrain_eval_every"]==0 or step==cfg["pretrain_steps"]:
            valid=pretrain_validation(model,val,cfg,device)
            history.append({"step":step,"train_loss":float(np.mean(pending)) if pending else None,"validation_loss":valid})
            pending=[]
            if valid<best:
                best=valid; best_state=copy.deepcopy(model.state_dict())
            print(f"pretrain {step:4d} validation={valid:.4f}",flush=True)
    sync(device); elapsed=time.perf_counter()-started
    model.load_state_dict(best_state)
    return model,history,{"tokens_seen":cfg["pretrain_steps"]*cfg["batch_size"]*cfg["context"],"best_validation_loss":best,
                         "initial_validation_loss":history[0]["validation_loss"],"seconds":elapsed,"parameters":count_parameters(model)[0],
                         "train_documents":len(train.docs),"validation_documents":len(val.docs)}


def fine_tune(base,cfg,tok,train_rows,validation,test,arm,seed,device):
    seed_all(seed)
    model=Decoder(base.config).to(device)
    if arm["pretrained"]:
        model.load_state_dict(base.state_dict())
    if arm["rank"]:
        apply_lora(model,arm["rank"], [tok.task,tok.answer,tok.eos,*tok.label_ids.values()] if arm.get("task_tokens") else None)
    total,trainable=count_parameters(model)
    train=RoutingData(train_rows,tok,cfg["context"])
    val=RoutingData(validation,tok,cfg["context"])
    test_data=RoutingData(test,tok,cfg["context"])
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg["sft_lr"],weight_decay=.01)
    rng=np.random.default_rng(seed+734)
    history=[]; pending=[]; best=float("inf"); best_state=None; best_step=0
    sync(device); started=time.perf_counter()
    for step in range(cfg["sft_steps"]+1):
        if step:
            model.train()
            indices=rng.integers(0,len(train_rows),size=cfg["batch_size"])
            x,positions,y=train.batch(indices,device)
            loss=F.cross_entropy(model(x,positions).flatten(0,1),y.flatten())
            optimize_step(model,opt,loss); pending.append(float(loss.detach()))
        if step%cfg["sft_eval_every"]==0 or step==cfg["sft_steps"]:
            valid,_=evaluate_routing(model,val,cfg["batch_size"],device)
            history.append({"step":step,"train_loss":float(np.mean(pending)) if pending else None,"validation_loss":valid})
            pending=[]
            if valid<best:
                best=valid; best_state=copy.deepcopy(model.state_dict()); best_step=step
    sync(device); elapsed=time.perf_counter()-started
    model.load_state_dict(best_state)
    test_loss,rows=evaluate_routing(model,test_data,cfg["batch_size"],device,predictions=True)
    return model,history,rows,{"parameters":total,"trainable_parameters":trainable,"trainable_fraction":trainable/total,
            "training_seconds":elapsed,"best_step":best_step,"best_validation_loss":best,"test_response_loss":test_loss,
            "training_draws":cfg["sft_steps"]*cfg["batch_size"]}
