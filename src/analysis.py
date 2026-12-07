"""Report-ready analysis from stored predictions; never retrains a model."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score
from src.data import LABELS, SPLITS, load_split, read_json, atomic_json, fingerprints, digest
from src.metrics import scores, write_csv

NAMES={'lr':'TF-IDF + LR','distilbert':'DistilBERT','bert':'BERT-base','roberta':'RoBERTa-base'}
CATEGORIES=('entity_confusion','quoted_sentiment','mixed_sentiment','missing_context','implicit_sentiment',
            'neutrality_confusion','ambiguous_label','other','no_error','uncertain')


def save_figure(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)


def table(df):
    # Markdown without tabulate dependency.
    df=df.copy()
    for c in df.select_dtypes(include='number'): df[c]=df[c].map(lambda x: '' if pd.isna(x) else f'{x:.4f}')
    return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in df.itertuples(index=False,name=None))


def dataset_stats(data, out):
    records=[]
    for split in SPLITS:
        rows=load_split(data,split); lengths=[len(r['text'].split()) for r in rows]
        records.append(dict(split=split,documents=len(rows),unique_targets=len({r['target'].casefold() for r in rows}),
            median_words=float(np.median(lengths)),mean_words=float(np.mean(lengths)),
            **{label:sum(r['label']==i for r in rows) for i,label in enumerate(LABELS)}))
    df=pd.DataFrame(records); df.to_csv(out/'dataset_stats.csv',index=False); return df


def manual_samples(data, results, selection, out):
    models=selection['best_by_model']; rng=np.random.default_rng(42); cases=[]
    for split in SPLITS[2:]:
        originals={r['id']:r for r in load_split(data,split)}
        pred={m:pd.read_csv(results/'runs'/id/f'predictions_{split}.csv',dtype={'document_id':str}).set_index('document_id') for m,id in models.items()}
        groups={k:[] for k in ('all_correct','all_wrong','lr_only','one_transformer_only','other_disagreement')}
        for id,r in originals.items():
            correct=[m for m in models if pred[m].loc[id,'prediction']==LABELS[r['label']]]
            group=('all_correct' if len(correct)==4 else 'all_wrong' if not correct else
                   'lr_only' if correct==['lr'] else 'one_transformer_only' if len(correct)==1 else 'other_disagreement')
            groups[group].append(id)
        chosen=[]
        for group, ids in groups.items():
            rng.shuffle(ids); chosen.extend((i,group) for i in ids[:6])
        remaining=[(i,g) for g,ids in groups.items() for i in ids[6:]]; rng.shuffle(remaining)
        chosen+=remaining[:max(0,30-len(chosen))]
        for id,group in chosen:
            r=originals[id]; row=dict(case_id=f'{split}:{id}',split=split,document_id=id,group=group,
                target=r['target'],true_label=LABELS[r['label']],title=r['title'],article=r['text'])
            for m in models:
                p=pred[m].loc[id]; row.update({m+'_run':models[m],m+'_prediction':p['prediction'],m+'_confidence':p['confidence']})
            cases.append(row)
    rng.shuffle(cases)
    # 60 unique examples, ten independently double-coded. Others split evenly.
    for i,row in enumerate(cases):
        row['primary_reviewer']='a' if i%2==0 else 'b'; row['double_code']=int(i<10)
    df=pd.DataFrame(cases); df.to_csv(out/'manual_cases.csv',index=False)
    metadata={'selection':selection['best_by_model'],'sample_ids':list(df.case_id),
              'prediction_hashes':{f'{m}:{s}':digest(results/'runs'/id/f'predictions_{s}.csv') for m,id in models.items() for s in SPLITS[2:]}}
    manifest=out/'manual_manifest.json'
    if manifest.exists() and read_json(manifest)!=metadata:
        # Never erase completed human annotations; archive them on a changed sample.
        import time
        archive=out/f'manual_archive_{time.time_ns()}'; archive.mkdir()
        for p in [manifest,out/'annotator_a.csv',out/'annotator_b.csv']:
            if p.exists(): p.rename(archive/p.name)
        print('Manual sample changed; previous annotations archived in',archive)
    atomic_json(manifest,metadata)
    for reviewer in ('a','b'):
        path=out/f'annotator_{reviewer}.csv'
        if path.exists(): continue
        sub=df[(df.primary_reviewer==reviewer)|(df.double_code==1)].copy()
        sub['primary_category']=''; sub['secondary_category']=''; sub['evidence']=''; sub['notes']=''
        sub.to_csv(path,index=False)
    return df


def manual_summary(out):
    out=Path(out); cases=pd.read_csv(out/'manual_cases.csv',dtype={'case_id':str}); annotations={}
    for reviewer in ('a','b'):
        df=pd.read_csv(out/f'annotator_{reviewer}.csv',keep_default_na=False)
        if df.case_id.duplicated().any(): raise ValueError(f'Duplicate annotations by {reviewer}')
        allowed=set(cases[(cases.primary_reviewer==reviewer)|(cases.double_code==1)].case_id)
        if set(df.case_id)!=allowed: raise ValueError(f'Annotation case IDs changed for {reviewer}')
        invalid=set(df.primary_category)-set(CATEGORIES)-{''}
        invalid|=set(df.secondary_category)-set(CATEGORIES)-{''}
        if invalid: raise ValueError(f'Unknown annotation categories: {invalid}')
        annotations[reviewer]=df.set_index('case_id')
    primary=[]; pairs=[]
    for r in cases.itertuples():
        category=annotations[r.primary_reviewer].loc[r.case_id,'primary_category']
        if category: primary.append(dict(case_id=r.case_id,group=r.group,category=category,split=r.split))
        if r.double_code:
            a,b=(annotations[x].loc[r.case_id,'primary_category'] for x in ('a','b'))
            if a and b: pairs.append((a,b))
    counts=pd.DataFrame(primary,columns=['case_id','group','category','split'])
    counts.to_csv(out/'manual_completed.csv',index=False)
    freq=counts.groupby('category').size().rename('count').reset_index(); freq.to_csv(out/'manual_category_counts.csv',index=False)
    agreement=None; kappa=None
    if pairs:
        a,b=zip(*pairs); agreement=float(np.mean(np.array(a)==np.array(b)))
        if len(set(a+b))>1: kappa=float(cohen_kappa_score(a,b))
        if kappa is not None and not np.isfinite(kappa): kappa=None
    summary=dict(unique_annotated=len(primary),unique_total=len(cases),double_coded=len(pairs),raw_agreement=agreement,cohen_kappa=kappa)
    atomic_json(out/'manual_summary.json',summary)
    if len(freq):
        fig,ax=plt.subplots(figsize=(8,4)); ax.barh(freq.category,freq['count']); ax.set_xlabel('Primary-coded cases (stratified sample)'); save_figure(fig,out/'figures'/'manual_errors.png')
    print('Manual analysis:',summary)
    return summary


def analyze(data,results,configs,selection,require_tests=True):
    data,results=Path(data),Path(results); out=results/'analysis'; figures=out/'figures'; figures.mkdir(parents=True,exist_ok=True)
    stats=dataset_stats(data,out); rows=[]; class_rows=[]; matrices={}
    for c in configs:
        d=results/'runs'/c['id']; m=read_json(d/'metrics.json'); test=read_json(d/'test_metrics.json') if (d/'test_metrics.json').exists() else {}
        if require_tests and (not test or test.get('dev_hash')!=digest(d/'predictions_dev.csv')): raise ValueError(f'Missing or stale test output for {c["id"]}')
        for split,metric in [('dev',m['dev'])]+[(s,test[s]) for s in SPLITS[2:] if s in test]:
            rows.append(dict(id=c['id'],model=c['model'],group=c['group'],parent=c.get('parent',''),input=c['input'],max_length=c['max_length'],variant=c['variant'],seed=c['seed'],train_fraction=c['train_fraction'],split=split,
                accuracy=metric['accuracy'],macro_f1=metric['macro_f1'],weighted_f1=metric['weighted_f1'],examples=metric['examples'],train_seconds=m['training']['train_seconds'],train_examples=m['training']['train_examples'],inference_ms=metric['ms_per_example'],train_device=m['hardware']['device'],eval_device=(m if split=='dev' else test)['hardware']['device'],parameters=m['training'].get('parameters'),peak_gpu_mib=m['training'].get('peak_gpu_mib')))
            matrices[(c['id'],split)]=metric['confusion_matrix']
            for label in LABELS:
                r=metric['per_class'][label]; class_rows.append(dict(id=c['id'],split=split,label=label,precision=r['precision'],recall=r['recall'],f1=r['f1-score'],support=r['support']))
    df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False); pd.DataFrame(class_rows).to_csv(out/'per_class.csv',index=False)
    core=df[df.group=='core'].copy(); core['representation']=np.where(core.input=='entity','Entity 512','Head '+core.max_length.astype(str))
    for split in ('dev',)+SPLITS[2:]:
        p=core[core.split==split].pivot(index='model',columns='representation',values='macro_f1').reindex(NAMES.keys()).reindex(columns=['Head 128','Head 512','Entity 512'])
        p.index=[NAMES[x] for x in p.index]; ax=p.plot.bar(figsize=(8,4),rot=0); ax.set_ylim(0,1); ax.set_ylabel('Macro F1'); ax.set_title(split.replace('_',' ').title()); save_figure(ax.figure,figures/f'core_{split}.png')
    plan=read_json(results/'followups.json'); best_id=plan['best_core_transformer']; best=next(c for c in configs if c['id']==best_id)
    dev=df[df.split=='dev']
    context=dev[(dev.model==best['model'])&(dev.input=='head')&(dev.variant=='plain')&(dev.train_fraction==1)&(dev.seed==42)&(dev.group.isin(['core','context']))].sort_values('max_length')
    data_curve=dev[(dev.id==best_id)|(dev.group=='data_fraction')].sort_values('train_fraction')
    entity=dev[(dev.id==best_id)|(dev.group=='entity_variant')].copy()
    for name, frame, x, label in [('context',context,'max_length','Input token budget'),('data_efficiency',data_curve,'train_fraction','Training fraction')]:
        frame.to_csv(out/f'{name}.csv',index=False); fig,ax=plt.subplots(figsize=(6,4)); ax.plot(frame[x],frame.macro_f1,marker='o'); ax.set_ylim(0,1); ax.set_xlabel(label); ax.set_ylabel('Development macro F1'); save_figure(fig,figures/f'{name}.png')
    entity.to_csv(out/'entity_ablation.csv',index=False); fig,ax=plt.subplots(figsize=(6,4)); ax.bar(entity.variant,entity.macro_f1); ax.set_ylim(0,1); ax.set_ylabel('Development macro F1'); save_figure(fig,figures/'entity_ablation.png')
    seeds=[]
    for parent in (best_id,plan['second_architecture']):
        for split in ('dev',)+SPLITS[2:]:
            f=df[(df.split==split)&((df.id==parent)|((df.group=='seed')&(df.parent==parent)))]; seeds.append(dict(parent=parent,split=split,n=len(f),mean_macro_f1=f.macro_f1.mean(),std_macro_f1=f.macro_f1.std(ddof=1)))
    seed_df=pd.DataFrame(seeds); seed_df.to_csv(out/'seed_summary.csv',index=False)
    winners=df[df.id.isin(selection['best_by_model'].values())].copy(); winners.to_csv(out/'selected_models.csv',index=False)
    for split in SPLITS[2:]:
        fig,axes=plt.subplots(1,4,figsize=(13,3.4));
        for ax,(model,id) in zip(axes,selection['best_by_model'].items()):
            mat=np.array(matrices[(id,split)]); ax.imshow(mat,cmap='Blues'); ax.set_title(f'{NAMES[model]} ({id})'); ax.set_xticks(range(3),LABELS,rotation=45,ha='right'); ax.set_yticks(range(3),LABELS); ax.set_xlabel('Predicted'); ax.set_ylabel('Gold')
            for i in range(3):
                for j in range(3): ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()/2 else 'black')
        save_figure(fig,figures/f'confusion_{split}.png')
    # Test-only diagnostic slices. No model selection uses them.
    slices=[]; majority=[]; train=load_split(data,'train'); maj=int(np.bincount([r['label'] for r in train],minlength=3).argmax())
    for split in ('dev',)+SPLITS[2:]:
        raw=load_split(data,split); y=[r['label'] for r in raw]; ms=scores(y,[maj]*len(y)); majority.append(dict(split=split,majority_label=LABELS[maj],accuracy=ms['accuracy'],macro_f1=ms['macro_f1']))
        for model,id in selection['best_by_model'].items():
            p=pd.read_csv(results/'runs'/id/f'predictions_{split}.csv',dtype={'document_id':str}).set_index('document_id'); buckets={}
            for r in raw:
                n=len(r['text'].split()); k='<=128 words' if n<=128 else '129–512 words' if n<=512 else '>512 words'; buckets.setdefault(k,[]).append(r)
            for bucket,part in buckets.items():
                yy=[r['label'] for r in part]; pp=[LABELS.index(p.loc[r['id'],'prediction']) for r in part]; ss=scores(yy,pp); slices.append(dict(split=split,model=model,id=id,article_length=bucket,n=len(yy),accuracy=ss['accuracy'],macro_f1=ss['macro_f1']))
    pd.DataFrame(slices).to_csv(out/'length_slices.csv',index=False); pd.DataFrame(majority).to_csv(out/'majority_baseline.csv',index=False)
    cases=manual_samples(data,results,selection,out)
    manual_summary(out)
    report='# Generated results appendix\n\nThese are measured results, not interpretation. Selection is by development macro F1; official test splits are reported separately. Timing on different devices is not a fair speed comparison.\n\n'
    if plan.get('core_only'): report+='**Core-only mode:** follow-up runs were deliberately omitted. Context and seed summaries contain only available core configurations; no ablation or variance conclusion is supported.\n\n'
    report+='## Dataset\n\n'+table(stats)+'\n\n## Core results\n\n'+table(core[['id','model','representation','split','accuracy','macro_f1']])+'\n\n'
    report+=f'## Frozen development winner: {selection["winner"]}\n\n'+table(winners[['id','model','split','accuracy','macro_f1']])+'\n\n## Context sweep (dev)\n\n'+table(context[['id','max_length','macro_f1']])+'\n\n## Data efficiency (dev)\n\n'+table(data_curve[['id','train_fraction','macro_f1']])+'\n\n## Entity ablation (dev)\n\n'+table(entity[['id','variant','macro_f1']])+'\n\n## Seed sensitivity\n\n'+table(seed_df)+'\n\n## Manual analysis\n\nRead and annotate the sampled articles in annotator_a.csv and annotator_b.csv; then run make manual. This sample is stratified by disagreement and cannot estimate population error prevalence.\n'
    (out/'results_appendix.md').write_text(report,encoding='utf-8'); print('Analysis written to',out)


def benchmark(data,results,artifacts,configs,selection,load_tokenizer,prepared):
    from src.models import predict,hardware
    out=Path(results)/'analysis'; out.mkdir(parents=True,exist_ok=True); hashes=fingerprints(data); rows=[]
    for model,id in selection['best_by_model'].items():
        cfg=next(c for c in configs if c['id']==id); artifact=Path(artifacts)/id
        if not ((artifact/'lr.joblib').exists() or (artifact/'best'/'config.json').exists()): raise RuntimeError(f'Copy original artifacts/{id} to this machine first')
        tok=load_tokenizer(cfg); dev=prepared(cfg,'dev',tok,hashes); times=[predict(dev,cfg,artifact,tok)[1] for _ in range(3)]
        rows.append(dict(model=model,id=id,device=hardware(model)['device'],host=hardware(model)['host'],batch=int(os.environ.get('EVAL_BATCH','4')),examples=len(dev),median_ms_per_example=float(np.median(times)*1000/len(dev)),repeats=3))
    write_csv(out/'same_machine_benchmark.csv',rows); print('Same-machine benchmark written.')
