from pathlib import Path
import pytest
import torch
from torch import nn
from posttrain_lab.model import Decoder, ModelConfig, LoRALinear, apply_lora, count_parameters, save_checkpoint, load_checkpoint

@pytest.fixture
def model():
    torch.manual_seed(1); return Decoder(ModelConfig(48,16,24,1,4))


def test_causal_prefix(model):
    x=torch.randint(0,48,(2,12)); y=x.clone();y[:,8:]=(y[:,8:]+1)%48
    with torch.no_grad():
        torch.testing.assert_close(model(x)[:,:8], model(y)[:,:8],rtol=0,atol=1e-6)


def test_position_gather(model):
    x=torch.randint(0,48,(2,12));positions=torch.tensor([[3,6],[4,9]])
    with torch.no_grad():
        full=model(x);small=model(x,positions)
        torch.testing.assert_close(small,full[torch.arange(2)[:,None],positions])


def test_context_limit(model):
    with pytest.raises(ValueError):model(torch.zeros((1,17),dtype=torch.long))


def test_invalid_dimensions():
    with pytest.raises(ValueError):ModelConfig(48,width=23,heads=4)

@pytest.mark.parametrize('rank',[2,4,8])
def test_lora_zero_delta(model,rank):
    x=torch.randint(0,48,(2,10));before=model(x).detach();apply_lora(model,rank)
    torch.testing.assert_close(before,model(x),atol=0,rtol=0)
    total,trainable=count_parameters(model)
    assert 0<trainable<total
    assert all((p.requires_grad==('.A' in n or '.B' in n)) for n,p in model.named_parameters())


def test_lora_merge():
    base=nn.Linear(12,8,bias=True); layer=LoRALinear(base,3)
    with torch.no_grad():layer.B.normal_()
    x=torch.randn(4,12)
    torch.testing.assert_close(layer(x),layer.merged()(x),rtol=1e-5,atol=1e-5)


def test_frozen_parameters_unchanged(model):
    apply_lora(model,4); frozen={n:p.clone() for n,p in model.named_parameters() if not p.requires_grad}
    optimizer=torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    model(torch.randint(0,48,(2,10))).square().mean().backward();optimizer.step()
    for n,p in model.named_parameters():
        if n in frozen:torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)


def test_reject_double_adaptation(model):
    apply_lora(model,4)
    with pytest.raises(ValueError):apply_lora(model,4)


def test_task_token_offsets(model):
    x=torch.tensor([[2,4,5,9]]); before=model(x).detach()
    apply_lora(model,4,[4,5,9]);torch.testing.assert_close(before,model(x),rtol=0,atol=0)
    with torch.no_grad():model.token.delta.normal_();model.head.delta.normal_()
    orig=model.token.base(torch.tensor([[1,2,3,6]]))
    torch.testing.assert_close(model.token(torch.tensor([[1,2,3,6]])),orig,rtol=0,atol=0)
    assert model.token.delta.requires_grad and model.head.delta.requires_grad

@pytest.mark.parametrize('rank,tokens',[(0,None),(4,None),(4,[4,5,9])])
def test_checkpoint_round_trip(model,tmp_path,rank,tokens):
    if rank:apply_lora(model,rank,tokens)
    path=tmp_path/'model.pt';save_checkpoint(path,model,rank)
    other=load_checkpoint(path);x=torch.randint(0,48,(2,10))
    torch.testing.assert_close(model(x),other(x),rtol=0,atol=0)
