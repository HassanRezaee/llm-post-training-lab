from collections import Counter
import json
from pathlib import Path
import pytest
from posttrain_lab.data import (LABELS, corrupt, description, group_records, load_data,
    normalized, sha256, verify_splits)

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def snapshot():
    return load_data(ROOT/'data')


def test_hashes(snapshot):
    provenance=json.loads((ROOT/'data/provenance.json').read_text())
    for name,digest in provenance['sha256'].items():
        assert sha256(ROOT/'data'/name)==digest


def test_record_counts(snapshot):
    split, corpus=snapshot
    assert {k:len(v) for k,v in split.items()}=={'train':264,'validation':61,'test':144}
    assert sum(map(len,corpus.values()))==395


def test_group_disjoint(snapshot):
    split,_=snapshot
    parts=[{x['group'] for x in v} for v in split.values()]
    assert all(not a&b for i,a in enumerate(parts) for b in parts[i+1:])


def test_exact_descriptions_disjoint(snapshot):
    split,_=snapshot
    parts=[{normalized(x['text']) for x in v} for v in split.values()]
    assert all(not a&b for i,a in enumerate(parts) for b in parts[i+1:])


def test_injected_cross_split_rejected(snapshot):
    s,c=snapshot
    with pytest.raises(ValueError,match='Cross-split'):
        verify_splits(dict(s,test=s['test']+[s['train'][0]]),c)


def test_conflicting_near_duplicates_removed():
    data=[{'id':'a','label':'fft','text':'Compute a discrete Fourier transform of the sequence'},
          {'id':'b','label':'signal','text':'Compute a discrete Fourier transform of the sequence'}]
    assert group_records(data)==[]


def test_near_duplicates_grouped():
    data=[{'id':'a','label':'fft','text':'Compute a discrete Fourier transform of the sequence'},
          {'id':'b','label':'fft','text':'Compute a discrete Fourier transform of the sequence x'}]
    a,b=group_records(data)
    assert a['group']==b['group']


def test_description_redaction():
    s=description('fancy_api(x)\n\nCompute a matrix using scipy.linalg.fancy_api.\n\nParameters\n----------\nx : array', 'fancy_api')
    assert 'fancy_api' not in s and 'scipy.linalg' not in s and 'Parameters' not in s

@pytest.mark.parametrize('kind',['clean','noise','duplicate','combined'])
def test_corruption_fixed_count(snapshot,kind):
    split,_=snapshot; orig=split['train']; before=[dict(x) for x in orig]
    rows,meta=corrupt(orig,kind,13)
    assert len(rows)==len(orig)==meta['rows']
    assert orig==before
    assert {x['id'] for x in rows}<={x['id'] for x in orig}
    assert meta['flipped']==(66 if kind in ('noise','combined') else 0)
    assert meta['unique'] < len(orig) if kind in ('duplicate','combined') else meta['unique']==len(orig)
    if kind=='duplicate':
        assert Counter(x['label'] for x in rows)==Counter(x['label'] for x in orig)


def test_corruption_reproducible(snapshot):
    split,_=snapshot
    assert corrupt(split['train'],'combined',13)==corrupt(split['train'],'combined',13)
    assert corrupt(split['train'],'combined',13)!=corrupt(split['train'],'combined',37)


def test_bad_corruption(snapshot):
    with pytest.raises(ValueError):corrupt(snapshot[0]['train'],'unknown',13)
