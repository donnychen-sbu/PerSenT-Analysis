"""One sklearn baseline and one shared Hugging Face transformer training path."""
import os
import platform
import time
from pathlib import Path
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.metrics import scores
from src.data import LABELS
from src.preprocess import MODELS


def subset(rows, fraction, seed):
    if fraction == 1:
        return rows
    # Nested, stratified subsets: same per-class random ranking at each fraction.
    rng = np.random.default_rng(seed)
    chosen = []
    for label in range(3):
        indices = np.array([i for i,r in enumerate(rows) if r['label'] == label])
        rng.shuffle(indices)
        chosen.extend(indices[:max(1, round(len(indices)*fraction))].tolist())
    return [rows[i] for i in sorted(chosen)]


def texts(rows):
    return ['Target: ' + r['input_target'] + ' Text: ' + r['excerpt'] for r in rows]


def hardware(model):
    import torch
    return dict(device=torch.cuda.get_device_name(0) if model != 'lr' and torch.cuda.is_available() else 'CPU',
                cpu=platform.processor() or platform.machine(), host=platform.node(),
                torch=torch.__version__, cuda=torch.version.cuda)


def train_lr(train, cfg, out):
    import joblib
    model = Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=100_000,
                                                sublinear_tf=True)),
                      ('classifier', LogisticRegression(max_iter=1000, random_state=cfg['seed']))])
    start = time.perf_counter()
    model.fit(texts(train), [r['label'] for r in train])
    elapsed = time.perf_counter()-start
    joblib.dump(model, out / 'lr.joblib')
    return dict(train_seconds=elapsed, train_examples=len(train), parameters=None, peak_gpu_mib=None)


class EncodedDataset:
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        return dict(r['encoding'], labels=r['label'])


def device_for_transformer():
    import torch
    if torch.cuda.is_available(): return torch.device('cuda')
    if os.environ.get('ALLOW_CPU') == '1': return torch.device('cpu')
    raise RuntimeError('CUDA unavailable. Run make doctor. ALLOW_CPU=1 permits intentional CPU training.')


def train_transformer(train, dev, tokenizer, cfg, out, smoke=False):
    import torch
    from transformers import (AutoModelForSequenceClassification, Trainer, TrainingArguments,
                              DataCollatorWithPadding, set_seed)
    from src.data import atomic_json, read_json
    device = device_for_transformer()
    set_seed(cfg['seed'])
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision('high')
    bf16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    physical = int(os.environ.get('BATCH', '4'))
    effective = cfg.get('effective_batch', 16)
    if physical < 1 or effective % physical:
        raise ValueError(f'BATCH must be a positive divisor of effective batch {effective}')
    model = AutoModelForSequenceClassification.from_pretrained(MODELS[cfg['model']], num_labels=3,
                  id2label=dict(enumerate(LABELS)), label2id={v:k for k,v in enumerate(LABELS)})
    args = TrainingArguments(output_dir=str(out / 'checkpoints'), num_train_epochs=cfg['epochs'],
        learning_rate=cfg['learning_rate'], per_device_train_batch_size=physical,
        per_device_eval_batch_size=physical, gradient_accumulation_steps=effective//physical,
        weight_decay=0.01, warmup_ratio=0.1, eval_strategy='epoch', save_strategy='epoch',
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model='macro_f1',
        greater_is_better=True, seed=cfg['seed'], data_seed=cfg['seed'], bf16=bf16,
        fp16=device.type=='cuda' and not bf16, use_cpu=device.type=='cpu',
        report_to='none', logging_steps=20, dataloader_num_workers=0,
        optim='adamw_torch', max_steps=2 if smoke else -1, save_safetensors=True)
    def compute(p):
        s = scores(p.label_ids, p.predictions.argmax(axis=1))
        return {k:s[k] for k in ('accuracy','macro_f1')}
    trainer = Trainer(model=model, args=args, train_dataset=EncodedDataset(train),
        eval_dataset=EncodedDataset(dev), processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute)
    checkpoint_dir = out / 'checkpoints'
    attempt_path = out/'attempt_settings.json'
    settings = dict(physical_batch=physical, effective_batch=effective, precision='bf16' if bf16 else ('fp16' if device.type=='cuda' else 'fp32'))
    checkpoint = None
    if checkpoint_dir.exists():
        candidates = sorted((p for p in checkpoint_dir.glob('checkpoint-*') if p.name.split('-')[-1].isdigit()),
                            key=lambda p:int(p.name.split('-')[-1]), reverse=True)
        for p in candidates:
            required=('trainer_state.json','optimizer.pt','scheduler.pt','rng_state.pth','model.safetensors')
            if all((p/name).is_file() for name in required):
                checkpoint=str(p); break
        if checkpoint:
            if not attempt_path.exists() or read_json(attempt_path)!=settings:
                raise RuntimeError('Training batch/precision changed; use make redo ID=... to restart this run.')
            print('Resuming', checkpoint, flush=True)
        elif candidates:
            import shutil
            print('No complete epoch checkpoint found; restarting this experiment.', flush=True)
            shutil.rmtree(checkpoint_dir)
    atomic_json(attempt_path, settings)
    if device.type=='cuda': torch.cuda.synchronize()
    start = time.perf_counter()
    trainer.train(resume_from_checkpoint=checkpoint)
    if device.type=='cuda': torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    trainer.save_model(str(out/'best'))
    tokenizer.save_pretrained(str(out/'best'))
    atomic_json(out/'training_history.json', trainer.state.log_history)
    return dict(train_seconds=elapsed, train_examples=len(train),
                parameters=sum(p.numel() for p in model.parameters()),
                peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None,
                physical_batch=physical, effective_batch=effective, precision='bf16' if bf16 else
                ('fp16' if device.type=='cuda' else 'fp32'), resumed=bool(checkpoint),
                best_checkpoint=trainer.state.best_model_checkpoint, pretrained_revision=getattr(model.config,'_commit_hash',None))


def predict(rows, cfg, out, tokenizer=None):
    # Warm up once; time model inference including batching/device transfer, not model load.
    if cfg['model']=='lr':
        import joblib
        model = joblib.load(out/'lr.joblib')
        inputs = texts(rows)
        model.predict_proba(inputs[:1])
        start = time.perf_counter(); probs = model.predict_proba(inputs)
        elapsed = time.perf_counter()-start
        return probs, elapsed
    import torch
    from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding
    device = device_for_transformer()
    model = AutoModelForSequenceClassification.from_pretrained(str(out/'best')).to(device).eval()
    collator = DataCollatorWithPadding(tokenizer)
    batch_size = int(os.environ.get('EVAL_BATCH','4'))
    if batch_size < 1: raise ValueError('EVAL_BATCH must be positive')
    def batch(part):
        inputs = collator([r['encoding'] for r in part])
        inputs = {k:v.to(device) for k,v in inputs.items()}
        return model(**inputs).logits.float().softmax(dim=-1).cpu().numpy()
    with torch.inference_mode():
        batch(rows[:min(batch_size,len(rows))])
        if device.type=='cuda': torch.cuda.synchronize()
        start = time.perf_counter()
        probs = np.concatenate([batch(rows[i:i+batch_size]) for i in range(0,len(rows),batch_size)])
        if device.type=='cuda': torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
    return probs, elapsed
