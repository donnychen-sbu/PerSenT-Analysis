"""Run from repository root. Separate exploratory D3 inference, no training."""
import argparse, csv, json, os
from pathlib import Path
from collections import defaultdict
from src.data import load_split, read_json, digest, LABELS
from src.preprocess import prepare_row
from src.models import predict
from transformers import AutoTokenizer

p=argparse.ArgumentParser(); p.add_argument('action',choices=['prepare','run']); args=p.parse_args()
results=Path(os.getenv('PERSENT_RESULTS','results')); data=Path(os.getenv('PERSENT_DATA','data')); artifact=Path(os.getenv('PERSENT_ARTIFACTS','artifacts'))/'D3'
run=results/'runs'/'D3'; out=results/'perturbation'; out.mkdir(parents=True,exist_ok=True)
cfg=read_json(run/'config.json'); assert (cfg['model'],cfg['input'],cfg['max_length'],cfg['variant'])==('roberta','entity',512,'plain')
identity=read_json(artifact/'identity.json'); assert identity==dict(signature=read_json(run/'status.json')['signature'],dev_hash=digest(run/'predictions_dev.csv')), 'Wrong checkpoint identity'
tok=AutoTokenizer.from_pretrained(str(artifact/'best'),use_fast=True)
cases=read_json(Path(__file__).with_name('perturbation_cases.json')); originals={}; archived={}
for split in {c['case_id'].split(':')[0] for c in cases}:
    originals.update({f'{split}:{r["id"]}':r for r in load_split(data,split)})
    with (run/f'predictions_{split}.csv').open() as f:
        archived.update({f'{split}:{r["document_id"]}':r for r in csv.DictReader(f)})
prepared={c['case_id']:prepare_row(originals[c['case_id']],tok,cfg) for c in cases}
editfile=out/'edits.json'
if args.action=='prepare':
    if editfile.exists(): raise SystemExit(f'{editfile} already exists; refusing to overwrite edits')
    records=[]
    for c in cases:
        k=c['case_id']; r=prepared[k]; a=archived[k]
        assert LABELS[r['label']]==c['gold']==a['true_label'] and a['prediction']==c['original_prediction']
        records.append(dict(c,original_excerpt=r['excerpt'],edited_excerpt=r['excerpt'],edit_reason='',gold_preserved=False))
    editfile.write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Edit',editfile,'then run.'); raise SystemExit
edits=read_json(editfile); expected={c['case_id']:c for c in cases}; assert len(edits)==len(expected) and {e['case_id'] for e in edits}==set(expected)
inputs=[]
for e in edits:
    k=e['case_id']; r=prepared[k]; c=expected[k]
    assert all(e[x]==v for x,v in c.items()), f'{k}: case metadata changed'
    assert e['original_excerpt']==r['excerpt'], f'{k}: original changed'
    assert e['gold_preserved'] is True and e['edit_reason'].strip(), f'{k}: review edit and confirm gold preserved'
    assert e['edited_excerpt'].strip() and e['edited_excerpt']!=r['excerpt'], f'{k}: missing edit'
    enc=dict(tok(r['input_target'],e['edited_excerpt'],truncation=False,verbose=False))
    assert len(enc['input_ids'])<=cfg['max_length'], f'{k}: edit exceeds token budget'
    assert enc['input_ids']!=r['encoding']['input_ids'], f'{k}: edit did not change model input'
    inputs.extend([r,dict(r,encoding=enc)])
probs,_=predict(inputs,cfg,artifact,tok)
records=[]
for i,e in enumerate(edits):
    k=e['case_id']; a=archived[k]; before,after=probs[2*i:2*i+2]; gold=LABELS.index(e['gold']); b=int(before.argmax()); t=int(after.argmax())
    assert LABELS[b]==a['prediction'] and b!=gold, f'{k}: baseline mismatch; investigate before interpreting'
    row=dict(case_id=k,category=e['category'],gold=e['gold'],before=LABELS[b],after=LABELS[t],corrected=int(t==gold),changed=int(b!=t),gold_probability_delta=float(after[gold]-before[gold]),edit_reason=e['edit_reason'])
    for j,label in enumerate(LABELS):
        row['before_'+label]=float(before[j]); row['after_'+label]=float(after[j]); row['archived_'+label]=float(a['p_'+label.lower()])
    records.append(row)
with (out/'outcomes.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
groups=defaultdict(list)
for r in records: groups[r['category']].append(r)
summary={k:dict(n=len(v),corrected=sum(r['corrected'] for r in v),changed=sum(r['changed'] for r in v),mean_gold_probability_delta=sum(r['gold_probability_delta'] for r in v)/len(v)) for k,v in groups.items()}
(out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
