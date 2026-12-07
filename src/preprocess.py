"""Target-aware context selection and reusable tokenization cache."""
import gzip
import hashlib
import json
import os
import re
from pathlib import Path

MODELS = {'lr': 'google-bert/bert-base-uncased', 'distilbert': 'distilbert/distilbert-base-uncased',
          'bert': 'google-bert/bert-base-uncased', 'roberta': 'FacebookAI/roberta-base'}


def mention_pattern(target):
    # Conservative surface heuristic: full name and surname (not coreference).
    parts = target.split()
    suffixes = {'jr', 'sr', 'ii', 'iii', 'iv', 'v'}
    names = [target]
    if len(parts) > 1:
        surname = next((p for p in reversed(parts) if p.strip('.').lower() not in suffixes), parts[-1])
        if len(surname) >= 3:
            names.append(surname)
    variants = [r'\s+'.join(map(re.escape, n.split())) for n in sorted(set(names), key=len, reverse=True)]
    return re.compile(r'(?<!\w)(?:' + '|'.join(variants) + r')(?!\w)', re.I)


def paragraphs(text):
    return [p.strip() for p in text.splitlines() if p.strip()]


def select_text(row, style):
    if style == 'head':
        return row['text'], False
    if style != 'entity':
        raise ValueError(f'Unknown style {style}')
    ps = paragraphs(row['text'])
    pattern = mention_pattern(row['target'])
    # Use the publisher's masked document only as an additional mention locator
    # when paragraph alignment is preserved. No paragraph sentiment labels used.
    masked = paragraphs(row.get('masked', ''))
    matched = [i for i,p in enumerate(ps) if pattern.search(p) or
               (len(masked) == len(ps) and '[TGT]' in masked[i])]
    if not matched:
        return row['text'], True
    matched_set = set(matched)
    # Mention-containing paragraphs first (original order within each group),
    # then the nearest remaining paragraphs, with original position as tie break.
    rest = sorted((i for i in range(len(ps)) if i not in matched_set),
                  key=lambda i: (min(abs(i-j) for j in matched), i))
    return '\n'.join(ps[i] for i in matched + rest), False


def prefix_for_budget(tokenizer, text, n):
    if n <= 0:
        return ''
    enc = tokenizer(text, add_special_tokens=False, truncation=True,
                    max_length=n, return_offsets_mapping=True, verbose=False)
    offsets = enc['offset_mapping']
    return text[:offsets[-1][1]] if offsets else ''


def prepare_row(row, tokenizer, cfg):
    target = row['target']
    selected, fallback = select_text(row, cfg['input'])
    length = cfg['max_length']
    # Reserve space for target and special tokens, then select the source excerpt.
    target_ids = tokenizer(target, add_special_tokens=False, truncation=True,
                           max_length=max(1, length // 4), verbose=False)['input_ids']
    target = prefix_for_budget(tokenizer, target, max(1, length // 4))
    budget = length - len(target_ids) - tokenizer.num_special_tokens_to_add(pair=True)
    excerpt = prefix_for_budget(tokenizer, selected, budget)
    pattern = mention_pattern(row['target'])
    variant = cfg.get('variant', 'plain')
    if variant == 'markers':
        excerpt = pattern.sub(lambda m: '[TGT] ' + m.group(0) + ' [/TGT]', excerpt)
    elif variant == 'masked':
        excerpt = pattern.sub('[TGT]', excerpt)
        target = '[TGT]'
    # Same original excerpt for all variants; marker insertion can truncate its end.
    # Native tokenizer is used for each transformer; LR uses BERT as reference.
    enc = tokenizer(target, excerpt, truncation='only_second', max_length=length, verbose=False)
    return dict(id=row['id'], label=row['label'], target=row['target'],
                excerpt=excerpt, input_target=target, fallback=fallback,
                token_count=len(enc['input_ids']), encoding=dict(enc))


def cache_key(cfg, split, data_hash, code_hash):
    fields = [MODELS[cfg['model']], cfg['input'], cfg['max_length'], cfg.get('variant','plain'),
              split, data_hash, code_hash]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:24]


def cached_rows(rows, tokenizer, cfg, split, data_hash, code_hash, cache_dir):
    path = Path(cache_dir) / (cache_key(cfg, split, data_hash, code_hash) + '.json.gz')
    if path.exists():
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            return json.load(f)
    result = [prepare_row(r, tokenizer, cfg) for r in (rows() if callable(rows) else rows)]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with gzip.open(tmp, 'wt', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False)
    os.replace(tmp, path)
    return result
