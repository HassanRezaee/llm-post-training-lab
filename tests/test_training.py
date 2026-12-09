import json
from pathlib import Path
import numpy as np
import pytest
import torch
from posttrain_lab.batches import CausalCorpus, RoutingData
from posttrain_lab.data import LABELS, load_data, read_jsonl
from posttrain_lab.tokenizer import Tokenizer
from posttrain_lab.model import load_checkpoint
from posttrain_lab.evaluate import evaluate_routing, scores, ece
from posttrain_lab.runner import bootstrap_delta
from posttrain_lab.hf_data import make_example,collate

ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/'reports/reference'

@pytest.fixture(scope='module')
def data():return load_data(ROOT/'data')

@pytest.fixture(scope='module')
def tok():return Tokenizer(REF/'tokenizer.model')


def test_reserved_labels(tok):
    assert len(set(tok.label_ids.values()))==len(LABELS)
    assert not set(tok.encode('do not <answer> <label_fft>')) & ({tok.answer}|set(tok.label_ids.values()))


def test_prompt_bound(tok):
    p=tok.prompt('word '*1000,80)
    assert len(p)==79 and p[-1]==tok.answer


def test_response_only_batch(data,tok):
    rows=data[0]['train'][:3]; ds=RoutingData(rows,tok,80)
    x,pos,y=ds.batch([0,1,2]); assert x.shape[1]<=80
    for i,r in enumerate(rows):
        assert x[i,pos[i,0]]==tok.answer and x[i,pos[i,1]]==tok.label_ids[r['label']]
        assert y[i].tolist()==[tok.label_ids[r['label']],tok.eos]


def test_corpus_windows(data,tok):
    d=CausalCorpus(data[1]['train'],tok,80);x,y=d.batch(np.random.default_rng(13),4)
    assert x.shape==y.shape==(4,80)
    assert torch.equal(x[:,1:],y[:,:-1])


def test_pretraining_loss_reduction():
    s=json.loads((REF/'summary.json').read_text())
    assert s['pretraining']['best_validation_loss']<s['pretraining']['initial_validation_loss']

@pytest.mark.parametrize('folder',['reference','followup'])
def test_saved_metrics(folder):
    path=ROOT/'reports'/folder
    rows=read_jsonl(path/'predictions.jsonl')
    for r in json.loads((path/'runs.json').read_text()):
        subset=[x for x in rows if x['arm']==r['arm'] and x['seed']==r['seed']]
        assert len(subset)==144
        for metric,value in scores(subset).items(): assert value==pytest.approx(r[metric],abs=1e-6)

@pytest.mark.parametrize('folder,arm',[('reference','full_clean'),('reference','lora8_clean'),('followup','lora8_tokens_clean')])
def test_reference_checkpoint_reproduces_predictions(data,tok,folder,arm):
    model=load_checkpoint(ROOT/'reports'/folder/(arm+'.pt'))
    ds=RoutingData(data[0]['test'],tok,80)
    torch.set_num_threads(2)
    _,pred=evaluate_routing(model,ds,16,'cpu',True)
    saved=[r for r in read_jsonl(ROOT/'reports'/folder/'predictions.jsonl') if r['arm']==arm and r['seed']==13]
    assert [r['prediction'] for r in pred]==[r['prediction'] for r in saved]
    np.testing.assert_allclose([r['probabilities'] for r in pred],[r['probabilities'] for r in saved],atol=3e-6,rtol=1e-5)


def test_bootstrap_known_difference():
    rows=[]
    for k in range(5):
        for a,p in [('a','fft'),('b','signal')]:
            rows.append(dict(arm=a,seed=1,id=str(k),group=str(k),true='fft',prediction=p))
    result=bootstrap_delta(rows,'a','b',100)
    assert result['accuracy_delta']==1 and result['interval_95']==[1,1]


def test_calibration_perfect():
    assert ece([[1,0],[0,1]],[0,1])==0


class FakeTokenizer:
    eos_token_id=2
    def encode(self,text,add_special_tokens=False):return [3+ord(x)%23 for x in text]


def test_optional_hf_prompt_masking():
    t=FakeTokenizer();e=make_example(t,'Example '*100,'fft',200)
    assert len(e['input_ids'])<=200
    assert e['labels'][:len(e['prompt'])]==[-100]*len(e['prompt'])
    assert e['labels'][-1]==t.eos_token_id
    batch=collate([e,make_example(t,'short','fft',200)],0)
    assert (batch['labels'][batch['attention_mask']==0]==-100).all()


def test_complete_smoke_pipeline(tmp_path):
    from posttrain_lab.runner import run
    from posttrain_lab.report import render
    cfg=json.loads((ROOT/'configs/smoke.json').read_text())
    out=tmp_path/'smoke'; summary=run(ROOT/'data',cfg,out)
    assert len(summary['summary'])==5
    assert (out/'pretrained.pt').is_file()
    assert len(read_jsonl(out/'predictions.jsonl'))==5*144
    render(out)
    assert (out/'report.html').stat().st_size>10000
    assert (out/'finetuning_loss.png').is_file()
    with pytest.raises(ValueError,match='not empty'):
        run(ROOT/'data',cfg,out)
