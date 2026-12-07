"""Official CSV ingestion. One example per document; paragraph labels are never features."""
import csv
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen
import shutil

SPLITS = ('train', 'dev', 'random_test', 'fixed_test')
LABELS = ('Negative', 'Neutral', 'Positive')
BASE_URL = 'https://raw.githubusercontent.com/MHDBST/PerSenT/main/'
REQUIRED = {'DOCUMENT_INDEX', 'TARGET_ENTITY', 'DOCUMENT', 'TRUE_SENTIMENT'}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_split(directory, split):
    path = Path(directory) / (split + '.csv')
    rows, seen = [], set()
    csv.field_size_limit(10_000_000)
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: required columns {sorted(REQUIRED)}; got {reader.fieldnames}')
        for n, row in enumerate(reader, 2):
            doc_id = (row['DOCUMENT_INDEX'] or '').strip()
            target = (row['TARGET_ENTITY'] or '').strip()
            text = (row['DOCUMENT'] or '').strip()
            label = (row['TRUE_SENTIMENT'] or '').strip().capitalize()
            if not doc_id or not target or not text or label not in LABELS or doc_id in seen:
                raise ValueError(f'{path}, record {n}: invalid/duplicate ID, target, text or label ({doc_id!r}, {label!r})')
            seen.add(doc_id)
            rows.append(dict(id=doc_id, target=target, text=text, label=LABELS.index(label),
                             title=row.get('TITLE') or '', masked=row.get('MASKED_DOCUMENT') or ''))
    if not rows:
        raise ValueError(f'Empty split: {path}')
    return rows


def fingerprints(directory):
    return {s: digest(Path(directory) / (s + '.csv')) for s in SPLITS}


def prepare(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seen = set()
    for split in SPLITS:
        path = directory / (split + '.csv')
        if not path.exists():
            print(f'Downloading {split} from {BASE_URL}', flush=True)
            tmp = path.with_suffix('.download')
            try:
                with urlopen(BASE_URL + path.name, timeout=90) as response, tmp.open('wb') as out:
                    shutil.copyfileobj(response, out)
                os.replace(tmp, path)
                try:
                    load_split(directory, split)
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
            finally:
                tmp.unlink(missing_ok=True)
        rows = load_split(directory, split)
        ids = {r['id'] for r in rows}
        if ids & seen:
            raise ValueError(f'Document ID overlap across splits: {split}')
        seen |= ids
        counts = {name: sum(r['label'] == i for r in rows) for i, name in enumerate(LABELS)}
        if split in ('train', 'dev') and min(counts.values()) == 0:
            raise ValueError(f'{split}: all three classes required')
        print(f'{split}: {len(rows)} documents; {counts}', flush=True)
    atomic_json(directory / 'manifest.json', fingerprints(directory))
