"""Offline tests with synthetic text; no real metrics are represented as findings."""
import csv
from pathlib import Path
import re
import numpy as np
import pytest

from src.data import LABELS, SPLITS, load_split, prepare, atomic_json, read_json, fingerprints, digest
from src.preprocess import mention_pattern, select_text, prepare_row, cached_rows
from src.plan import core_configs, followups
from src.models import subset
from src.metrics import scores, save_predictions


class FakeTokenizer:
    """Whitespace-offset stand-in for testing control flow only, not a model tokenizer."""
    def num_special_tokens_to_add(self,pair=False): return 3 if pair else 2
    def __call__(self, text, second=None, **kw):
        if second is not None:
            n=min(kw['max_length'],len(text.split())+len(second.split())+3)
            return {'input_ids':list(range(n)), 'attention_mask':[1]*n}
        offsets=[m.span() for m in re.finditer(r'\S+',text)][:kw.get('max_length',10**9)]
        out={'input_ids':list(range(len(offsets)))}
        if kw.get('return_offsets_mapping'): out['offset_mapping']=offsets
        return out


@pytest.fixture
def dataset(tmp_path):
    d=tmp_path/'data'; d.mkdir()
    for j,split in enumerate(SPLITS):
        with (d/f'{split}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['DOCUMENT_INDEX','TITLE','TARGET_ENTITY','DOCUMENT','MASKED_DOCUMENT','TRUE_SENTIMENT','Paragraph0'])
            w.writeheader()
            for i in range(36):
                label=i%3; word=['bad terrible','plain factual','excellent great'][label]
                w.writerow(dict(DOCUMENT_INDEX=j*1000+i,TITLE='Synthetic example',TARGET_ENTITY=f'Alex Person{i}',DOCUMENT=f'Unrelated information.\nAlex Person{i} {word} {word}.\nOther facts.',MASKED_DOCUMENT=f'Unrelated information.\n[TGT] {word} {word}.\nOther facts.',TRUE_SENTIMENT=LABELS[label],Paragraph0='DO NOT USE'))
    return d


def test_data_and_selection(dataset):
    prepare(dataset); rows=load_split(dataset,'train')
    assert len(rows)==36 and rows[0]['label']==0
    assert 'DO NOT USE' not in rows[0]['text']
    assert select_text(rows[0],'entity')[0].startswith('Alex Person0')
    assert mention_pattern('John Doe III').search('Doe said')
    assert not mention_pattern('John Doe').search('Does')
    assert select_text(dict(target='Unknown',text='No mentions'), 'entity')[1]
    cfg=core_configs()[2]
    for variant in ('plain','masked','markers'):
        p=prepare_row(rows[0],FakeTokenizer(),dict(cfg,variant=variant))
        assert p['token_count']<=512
        if variant=='masked': assert p['input_target']=='[TGT]' and 'Person0' not in p['excerpt']
        if variant=='markers': assert '[/TGT]' in p['excerpt']


def test_cache_and_nested_subsets(dataset,tmp_path):
    cfg=core_configs()[0]; rows=load_split(dataset,'train')
    c=tmp_path/'cache'; tok=FakeTokenizer(); h=fingerprints(dataset)['train']
    a=cached_rows(rows,tok,cfg,'train',h,'v1',c)
    def fail(): raise AssertionError('Cache should bypass CSV reload')
    b=cached_rows(fail,tok,dict(cfg,seed=123,train_fraction=.25),'train',h,'v1',c)
    assert a==b and len(list(c.iterdir()))==1
    small={r['id'] for r in subset(a,.25,42)}; medium={r['id'] for r in subset(a,.5,42)}
    assert small<medium and {r['label'] for r in subset(a,.25,42)}=={0,1,2}


def test_followups_and_scores():
    core=core_configs(); assert len(core)==12
    vals={c['id']:i/100 for i,c in enumerate(core)}
    plan=followups(core,vals); assert plan['best_core_transformer']=='D3'; assert plan['second_architecture']=='C3'
    assert len(plan['configs'])==10 and len({c['id'] for c in plan['configs']})==10
    assert {c['max_length'] for c in plan['configs'] if c['group']=='context'}=={64,256}
    assert scores([0,1,2],[0,1,2])['macro_f1']==1
    assert scores([0,1,2],[0,0,0])['accuracy']==pytest.approx(1/3)


def test_real_sklearn_training_and_reuse(dataset,tmp_path,monkeypatch):
    import run
    monkeypatch.setattr(run,'DATA',dataset); monkeypatch.setattr(run,'RESULTS',tmp_path/'results')
    monkeypatch.setattr(run,'ARTIFACTS',tmp_path/'artifacts'); monkeypatch.setattr(run,'CACHE',tmp_path/'cache')
    monkeypatch.setattr(run,'load_tokenizer',lambda cfg: FakeTokenizer())
    cfg=core_configs()[0]; run.fit_one(cfg)
    assert run.complete(cfg)
    assert read_json(run.run_dir('A1')/'metrics.json')['dev']['macro_f1']>.8
    run.evaluate_one(cfg)
    assert (run.run_dir('A1')/'predictions_fixed_test.csv').exists()
    # Same config/data skips training even without a tokenizer or weights on second worker.
    run.execute([cfg]); assert not run.complete(dict(cfg,seed=99))
    archive=tmp_path/'exchange.zip'; run.export_results(archive)
    monkeypatch.setattr(run,'RESULTS',tmp_path/'other_results'); monkeypatch.setattr(run,'ARTIFACTS',tmp_path/'other_artifacts')
    run.import_results(archive); assert run.complete(cfg)
    run.evaluate_one(cfg)  # imported test outputs already complete; no weights needed


def test_analysis_end_to_end(dataset,tmp_path,monkeypatch):
    import run
    from src.analysis import analyze, manual_summary
    root=tmp_path/'results'; monkeypatch.setattr(run,'DATA',dataset); monkeypatch.setattr(run,'RESULTS',root)
    monkeypatch.setattr(run,'PLAN',root/'followups.json'); monkeypatch.setattr(run,'FROZEN',root/'selection.json')
    tok=FakeTokenizer(); hashes=fingerprints(dataset)
    def fake_result(c,with_test=False):
        d=run.run_dir(c['id']); d.mkdir(parents=True,exist_ok=True)
        atomic_json(d/'config.json',c); atomic_json(d/'status.json',dict(status='completed',signature=run.signature(c,hashes)))
        metrics={}
        for s in ('dev',)+SPLITS[2:]:
            r=[prepare_row(x,tok,c) for x in load_split(dataset,s)]; p=np.full((len(r),3),.05)
            for i,x in enumerate(r): p[i,(x['label']+(i%5==0))%3]=.9
            m=save_predictions(d/f'predictions_{s}.csv',r,p); m.update(examples=len(r),ms_per_example=1)
            metrics[s]=m
        atomic_json(d/'metrics.json',dict(dev=metrics['dev'],training=dict(train_seconds=1,train_examples=36),hardware=dict(device='synthetic')))
        atomic_json(d/'test_metrics.json',dict(**{s:metrics[s] for s in SPLITS[2:]},dev_hash=digest(d/'predictions_dev.csv'),hardware=dict(device='synthetic')))
    for c in core_configs(): fake_result(c)
    run.select()
    for c in read_json(run.PLAN)['configs']: fake_result(c)
    run.freeze(); f=run.check_freeze()
    analyze(dataset,root,run.all_configs(),f)
    out=root/'analysis'; assert (out/'figures'/'core_dev.png').exists()
    import pandas as pd
    assert len(pd.read_csv(out/'metrics.csv'))==66
    assert len(pd.read_csv(out/'manual_cases.csv'))==60
    for reviewer in ('a','b'):
        p=out/f'annotator_{reviewer}.csv'; a=pd.read_csv(p,keep_default_na=False); a['primary_category']='uncertain'; a.to_csv(p,index=False)
    summary=manual_summary(out); assert summary['unique_annotated']==60 and summary['double_coded']==10
    analyze(dataset,root,run.all_configs(),f)
    assert manual_summary(out)['unique_annotated']==60

    run.select(core_only=True)
    run.freeze()
    assert len(run.all_configs())==12
    analyze(dataset,root,run.all_configs(),run.check_freeze())
    assert len(pd.read_csv(out/'metrics.csv'))==36
    assert 'Core-only mode' in (out/'results_appendix.md').read_text()
