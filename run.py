#!/usr/bin/env python3
"""CLI orchestrator. Each training/evaluation job is isolated in a subprocess."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

from src.data import atomic_json, read_json, fingerprints, load_split, prepare, SPLITS, digest
from src.plan import core_configs, followups

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
DATA = Path(os.environ.get('PERSENT_DATA','data'))
RESULTS = Path(os.environ.get('PERSENT_RESULTS','results'))
ARTIFACTS = Path(os.environ.get('PERSENT_ARTIFACTS','artifacts'))
CACHE = Path(os.environ.get('PERSENT_CACHE','cache'))
PLAN = RESULTS/'followups.json'
FROZEN = RESULTS/'selection.json'


def hash_obj(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',',':')).encode()).hexdigest()


def code_hash():
    # Analysis-only edits do not invalidate training or input caches.
    paths = [Path('run.py'), Path('requirements.txt')] + [Path('src')/f'{name}.py' for name in ('data','preprocess','models','metrics')]
    return hash_obj({str(p):digest(p) for p in paths})


def signature(cfg, hashes=None):
    return hash_obj(dict(config=cfg, data=hashes or fingerprints(DATA), code=code_hash()))


def run_dir(id):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', id): raise ValueError('Invalid experiment ID')
    return RESULTS/'runs'/id


def model_dir(id):
    return ARTIFACTS/id


def status(id):
    p=run_dir(id)/'status.json'
    return read_json(p) if p.exists() else {'status':'pending'}


def complete(cfg, hashes=None):
    d=run_dir(cfg['id']); s=status(cfg['id'])
    return (s.get('status')=='completed' and s.get('signature')==signature(cfg,hashes)
            and (d/'metrics.json').is_file() and (d/'predictions_dev.csv').is_file())


def all_configs():
    core=core_configs()
    return core + (read_json(PLAN)['configs'] if PLAN.exists() else [])


def get_config(id):
    return next((c for c in all_configs() if c['id']==id), None)


def dev_summary(configs, require=True):
    hashes=fingerprints(DATA); result={}; missing=[]
    for c in configs:
        if complete(c,hashes):
            d=run_dir(c['id']); m=read_json(d/'metrics.json')
            result[c['id']]=dict(macro_f1=m['dev']['macro_f1'], signature=signature(c,hashes),
                                 dev_predictions=digest(d/'predictions_dev.csv'))
        else: missing.append(c['id'])
    if require and missing: raise RuntimeError('Missing/stale experiments: '+', '.join(missing))
    return result


def select(core_only=False):
    core=core_configs(); summary=dev_summary(core)
    plan=followups(core,{k:v['macro_f1'] for k,v in summary.items()})
    plan['core_summary']=summary
    plan['core_only']=bool(core_only)
    if core_only: plan['configs']=[]
    if PLAN.exists() and read_json(PLAN)==plan:
        print('Follow-up plan unchanged.'); return
    atomic_json(PLAN,plan)
    print('Selected',plan['best_core_transformer'],'and',plan['second_architecture'], f'for {len(plan["configs"])} follow-up runs.')


def check_plan():
    if not PLAN.exists(): raise RuntimeError('Run make select after synchronizing all core results.')
    plan=read_json(PLAN)
    if plan['core_summary']!=dev_summary(core_configs()):
        raise RuntimeError('Core results changed. Run make select again before follow-ups.')
    return plan


def freeze():
    check_plan(); configs=all_configs(); summary=dev_summary(configs)
    # Seed repeats measure stability; not eligible as lucky-seed model selection.
    eligible=[c for c in configs if c['group']!='seed']
    ranked=sorted(eligible,key=lambda c:(-summary[c['id']]['macro_f1'],c['id']))
    best_by_model={m:next(c['id'] for c in ranked if c['model']==m) for m in ('lr','distilbert','bert','roberta')}
    obj=dict(winner=ranked[0]['id'],best_by_model=best_by_model,dev_summary=summary)
    atomic_json(FROZEN,obj)
    print('Frozen dev winner:',obj['winner'],'; best per model:',best_by_model)


def check_freeze():
    check_plan()
    if not FROZEN.exists(): raise RuntimeError('Run make freeze after synchronizing all follow-up dev results.')
    f=read_json(FROZEN)
    if f['dev_summary']!=dev_summary(all_configs()): raise RuntimeError('Dev results changed. Run make freeze again.')
    return f


def prepared(cfg, split, tokenizer, hashes):
    from src.preprocess import cached_rows
    return cached_rows(lambda: load_split(DATA,split),tokenizer,cfg,split,hashes[split],code_hash(),CACHE)


def load_tokenizer(cfg):
    from transformers import AutoTokenizer
    from src.preprocess import MODELS
    return AutoTokenizer.from_pretrained(MODELS[cfg['model']],use_fast=True)


def fit_one(cfg, smoke=False):
    from src.models import subset, train_lr, train_transformer, predict, hardware
    from src.metrics import save_predictions
    id=cfg['id']; d=run_dir(id); out=model_dir(id); hashes=fingerprints(DATA); sig=signature(cfg,hashes)
    d.mkdir(parents=True,exist_ok=True); out.mkdir(parents=True,exist_ok=True)
    previous=status(id)
    if previous.get('signature')!=sig:
        # Old results/checkpoints cannot be mixed with changed data/config/code.
        if out.exists(): shutil.rmtree(out)
        out.mkdir(parents=True,exist_ok=True)
        for p in d.glob('*.csv'): p.unlink()
        for name in ('metrics.json','test_metrics.json'): (d/name).unlink(missing_ok=True)
    atomic_json(d/'config.json',cfg)
    atomic_json(d/'status.json',dict(status='running',signature=sig))
    try:
        tokenizer=load_tokenizer(cfg)
        prep_start=time.perf_counter()
        train=prepared(cfg,'train',tokenizer,hashes); dev=prepared(cfg,'dev',tokenizer,hashes)
        train=subset(train,cfg['train_fraction'],cfg['seed'])
        if smoke: train=subset(train,.02,cfg['seed']); dev=subset(dev,.05,cfg['seed'])
        prep_seconds=time.perf_counter()-prep_start
        details=train_lr(train,cfg,out) if cfg['model']=='lr' else train_transformer(train,dev,tokenizer,cfg,out,smoke)
        probabilities,elapsed=predict(dev,cfg,out,tokenizer)
        metrics=save_predictions(d/'predictions_dev.csv',dev,probabilities)
        metrics.update(inference_seconds=elapsed,ms_per_example=elapsed*1000/len(dev), examples=len(dev))
        atomic_json(d/'metrics.json',dict(dev=metrics,training=details,preprocess_seconds=prep_seconds,hardware=hardware(cfg['model'])))
        if (out/'training_history.json').exists(): shutil.copy2(out/'training_history.json',d/'training_history.json')
        # Completion marker is written last, after all mandatory outputs.
        atomic_json(out/'identity.json',dict(signature=sig,dev_hash=digest(d/'predictions_dev.csv')))
        atomic_json(d/'status.json',dict(status='completed',signature=sig))
        if not os.environ.get('KEEP_CHECKPOINTS')=='1':
            shutil.rmtree(out/'checkpoints',ignore_errors=True)
        print(id,'dev macro F1:',round(metrics['macro_f1'],4),flush=True)
    except BaseException as exc:
        atomic_json(d/'status.json',dict(status='failed',signature=sig,error=str(exc)))
        raise


def evaluate_one(cfg):
    from src.models import predict,hardware
    from src.metrics import save_predictions
    id=cfg['id']; d=run_dir(id); out=model_dir(id); hashes=fingerprints(DATA)
    if not complete(cfg,hashes): raise RuntimeError(f'{id}: training result missing/stale')
    sig=signature(cfg,hashes)
    test_path=d/'test_metrics.json'
    dev_hash=digest(d/'predictions_dev.csv')
    if test_path.exists():
        old=read_json(test_path)
        if old.get('signature')==sig and old.get('dev_hash')==dev_hash and all((d/f'predictions_{s}.csv').exists() for s in SPLITS[2:]):
            print(id,'test already evaluated'); return
    if not ((out/'lr.joblib').exists() or (out/'best'/'config.json').exists()):
        raise RuntimeError(f'{id}: local trained model missing; evaluate on original training machine or transfer artifacts/{id}')
    identity=out/'identity.json'
    if not identity.exists() or read_json(identity)!=dict(signature=sig,dev_hash=dev_hash):
        raise RuntimeError(f'{id}: local model identity does not match dev predictions; transfer the original artifact directory')
    tokenizer=load_tokenizer(cfg)
    result=dict(signature=sig,dev_hash=dev_hash,hardware=hardware(cfg['model']),eval_batch=int(os.environ.get('EVAL_BATCH','4')))
    for split in SPLITS[2:]:
        rows=prepared(cfg,split,tokenizer,hashes); probs,elapsed=predict(rows,cfg,out,tokenizer)
        m=save_predictions(d/f'predictions_{split}.csv',rows,probs)
        m.update(inference_seconds=elapsed,ms_per_example=elapsed*1000/len(rows),examples=len(rows))
        result[split]=m
    atomic_json(test_path,result)


def execute(configs, action='fit', force=False):
    hashes=fingerprints(DATA); failed=[]
    for c in configs:
        id=c['id']; d=run_dir(id); d.mkdir(parents=True,exist_ok=True)
        if action=='fit' and not force and complete(c,hashes):
            print(id,'already completed; skipping',flush=True); continue
        if force:
            if action=='fit':
                # Archive previous run metadata/logs, without retaining bulky weights.
                archive=RESULTS/'archive'/f'{id}-{time.time_ns()}'
                archive.parent.mkdir(parents=True,exist_ok=True)
                shutil.move(str(d),str(archive))
                d.mkdir(parents=True,exist_ok=True)
                shutil.rmtree(model_dir(id),ignore_errors=True)
            else: (d/'test_metrics.json').unlink(missing_ok=True)
        print(f'[{action}] {id} {c["model"]} {c["input"]} {c["max_length"]}',flush=True)
        command=[sys.executable,'-u','run.py','_job','--id',id,'--action',action]
        if id.startswith('SMOKE'): command+=['--smoke']
        with (d/f'{action}.log').open('a',encoding='utf-8') as log:
            log.write(f'\n--- {time.ctime()} ---\n'); log.flush()
            p=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,errors='replace')
            try:
                for line in p.stdout:
                    log.write(line); log.flush(); print(line,end='',flush=True)
                rc=p.wait()
            except KeyboardInterrupt:
                p.terminate(); p.wait(); raise
        if rc:
            failed.append(id)
            if action=='fit': atomic_json(d/'status.json',dict(status='failed',signature=signature(c,hashes),error=f'exit {rc}; see fit.log'))
            print(id,'FAILED; continuing independent jobs.',flush=True)
    if failed: raise RuntimeError('Failed jobs: '+', '.join(failed)+'; see logs; rerun to retry.')


def smoke_configs():
    base=core_configs()
    return [dict(base[0],id='SMOKE_LR'),dict(base[3],id='SMOKE_TRANSFORMER')]


def export_results(file):
    file=Path(file); file.parent.mkdir(parents=True,exist_ok=True)
    allowed={'config.json','status.json','metrics.json','training_history.json','test_metrics.json',
             'predictions_dev.csv','predictions_random_test.csv','predictions_fixed_test.csv'}
    with zipfile.ZipFile(file,'w',zipfile.ZIP_DEFLATED) as z:
        for c in all_configs():
            d=run_dir(c['id'])
            if status(c['id']).get('status')!='completed': continue
            for p in d.iterdir():
                if p.name in allowed: z.write(p,p.relative_to(RESULTS).as_posix())
        for p in (PLAN,FROZEN):
            if p.exists(): z.write(p,p.name)
    print('Exported',file,'(no model weights or article text)')


def import_results(file, replace=False):
    allowed={'config.json','status.json','metrics.json','training_history.json','test_metrics.json',
             'predictions_dev.csv','predictions_random_test.csv','predictions_fixed_test.csv'}
    with zipfile.ZipFile(file) as z:
        names=z.namelist()
        if len(names)!=len(set(names)): raise ValueError('Duplicate archive paths')
        groups={}
        for n in names:
            p=Path(n)
            if n in ('followups.json','selection.json'): continue
            if len(p.parts)!=3 or p.parts[0]!='runs' or p.parts[2] not in allowed or not re.fullmatch(r'[A-Za-z0-9_-]+',p.parts[1]):
                raise ValueError(f'Unexpected archive path: {n}')
            groups.setdefault(p.parts[1],[]).append(n)
        hashes=fingerprints(DATA)
        incoming_plan=json.loads(z.read('followups.json')) if 'followups.json' in names else None
        configs={c['id']:c for c in core_configs()+(incoming_plan['configs'] if incoming_plan else (read_json(PLAN)['configs'] if PLAN.exists() else []))}
        for id,paths in groups.items():
            prefix=f'runs/{id}/'; required={prefix+x for x in ('config.json','status.json','metrics.json','predictions_dev.csv')}
            if not required.issubset(paths): raise ValueError(f'Incomplete archive run {id}')
            c=json.loads(z.read(prefix+'config.json')); s=json.loads(z.read(prefix+'status.json'))
            if c!=configs.get(id) or s.get('status')!='completed' or s.get('signature')!=signature(c,hashes):
                raise ValueError(f'{id}: incompatible code/config/data; sync repo and data first')
            if complete(c,hashes) and (run_dir(id)/'predictions_dev.csv').read_bytes()!=z.read(prefix+'predictions_dev.csv') and not replace:
                raise ValueError(f'{id}: conflicting completed result; use REPLACE=1 only deliberately')
        for id,paths in groups.items():
            d=run_dir(id); d.mkdir(parents=True,exist_ok=True)
            if complete(configs[id],hashes) and (d/'predictions_dev.csv').read_bytes()!=z.read(f'runs/{id}/predictions_dev.csv'):
                # Imported weights aren't included; don't accidentally evaluate local weights from a different run.
                shutil.rmtree(model_dir(id),ignore_errors=True)
                for p in d.glob('predictions_*.csv'): p.unlink()
                (d/'test_metrics.json').unlink(missing_ok=True)
            for n in paths:
                path=RESULTS/n; tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_bytes(z.read(n)); os.replace(tmp,path)
        for name in ('followups.json','selection.json'):
            if name in names: atomic_json(RESULTS/name,json.loads(z.read(name)))
    print('Imported',len(groups),'runs from',file)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['data','doctor','smoke','core','select','ablations','freeze','evaluate','analyze','status','run','redo','all','resume','export','import','_job','benchmark','manual','inspect'])
    parser.add_argument('--core-only',action='store_true',help='Skip optional follow-up training; retain core report.')
    parser.add_argument('--worker',choices=['all','a','b'],default='all')
    parser.add_argument('--doc'); parser.add_argument('--split',choices=SPLITS,default='random_test')
    parser.add_argument('--id'); parser.add_argument('--file'); parser.add_argument('--replace',action='store_true')
    parser.add_argument('--action',choices=['fit','evaluate'],default='fit'); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--force',action='store_true')
    args=parser.parse_args(); cmd=args.command
    def assigned(cs): return [c for c in cs if args.worker=='all' or c['worker']==args.worker]
    if cmd=='data': prepare(DATA); return
    if cmd=='doctor':
        import torch, transformers
        print('Python',sys.version.split()[0],'torch',torch.__version__,'transformers',transformers.__version__,'CUDA',torch.version.cuda)
        if torch.cuda.is_available():
            print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0)); print((torch.ones(8,device='cuda')*2).sum().item())
        elif os.environ.get('ALLOW_CPU')!='1': raise RuntimeError('CUDA unavailable; check NVIDIA driver and CUDA wheel.')
        return
    if cmd=='status':
        try: hashes=fingerprints(DATA)
        except FileNotFoundError: hashes=None
        for c in all_configs():
            s=status(c['id']); state=s['status']; d=run_dir(c['id'])
            if state=='completed' and hashes and not complete(c,hashes): state='stale'
            print(f'{c["id"]:4} {c["worker"]} {c["model"]:10} {c["input"]:6} {c["max_length"]:3} {state:10} test={"yes" if (d/"test_metrics.json").exists() else "no"}')
        return
    if cmd=='_job':
        c=next((x for x in smoke_configs() if x['id']==args.id),None) if args.smoke else get_config(args.id)
        if c is None: raise ValueError('Unknown ID')
        fit_one(c,args.smoke) if args.action=='fit' else evaluate_one(c); return
    if cmd=='smoke': execute(smoke_configs(),force=args.force); return
    if cmd=='core': execute(assigned(core_configs())); return
    if cmd=='select': select(args.core_only); return
    if cmd=='ablations': execute(assigned(check_plan()['configs'])); return
    if cmd=='freeze': freeze(); return
    if cmd=='evaluate': check_freeze(); execute(assigned(all_configs()),'evaluate',args.force); return
    if cmd=='analyze':
        from src.analysis import analyze
        analyze(DATA,RESULTS,all_configs(),check_freeze(),require_tests=True); return
    if cmd in ('run','redo'):
        c=get_config(args.id)
        if not c: raise ValueError('Specify valid --id')
        if c['group']!='core': check_plan()
        if args.action=='evaluate': check_freeze()
        execute([c],args.action,cmd=='redo'); return
    if cmd=='export': export_results(args.file or 'exchange/results.zip'); return
    if cmd=='import': import_results(args.file or 'exchange/results.zip',args.replace); return
    if cmd=='manual':
        from src.analysis import manual_summary
        manual_summary(RESULTS/'analysis'); return
    if cmd=='inspect':
        from src.preprocess import prepare_row
        cfg=get_config(args.id)
        if not cfg or not args.doc: raise ValueError('Specify --id and --doc')
        row=next((r for r in load_split(DATA,args.split) if r['id']==args.doc),None)
        if not row: raise ValueError('Document not found in split')
        tok=load_tokenizer(cfg); r=prepare_row(row,tok,cfg)
        print('Target:',r['input_target'],'| input tokens:',r['token_count'],'| fallback:',r['fallback'])
        print(tok.decode(r['encoding']['input_ids'],skip_special_tokens=False)); return
    if cmd=='benchmark':
        from src.analysis import benchmark
        benchmark(DATA,RESULTS,ARTIFACTS,all_configs(),check_freeze(),load_tokenizer,prepared); return
    if cmd in ('all','resume'):
        if cmd=='all': execute(smoke_configs())
        execute(assigned(core_configs()))
        if args.worker=='all':
            core_only=args.core_only or (cmd=='resume' and PLAN.exists() and read_json(PLAN).get('core_only',False))
            select(core_only); execute(check_plan()['configs']); freeze(); execute(all_configs(),'evaluate')
            from src.analysis import analyze
            analyze(DATA,RESULTS,all_configs(),check_freeze(),require_tests=True)
        else:
            if PLAN.exists(): execute(assigned(check_plan()['configs']))
            if FROZEN.exists(): check_freeze(); execute(assigned(all_configs()),'evaluate')
            print('Worker done. Synchronize results before selecting/freezing next stage.')
        return


if __name__=='__main__':
    try: main()
    except (Exception,KeyboardInterrupt) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        if len(sys.argv)>1 and sys.argv[1]=='_job': traceback.print_exc()
        sys.exit(1)
