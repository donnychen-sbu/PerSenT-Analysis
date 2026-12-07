"""Shared metrics and predictions; every score has the same label order."""
import csv
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from src.data import LABELS


def scores(y, pred):
    return dict(accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=[0,1,2], average='macro', zero_division=0)),
                weighted_f1=float(f1_score(y,pred,labels=[0,1,2],average='weighted',zero_division=0)),
                confusion_matrix=confusion_matrix(y,pred,labels=[0,1,2]).tolist(),
                per_class=classification_report(y,pred,labels=[0,1,2],target_names=LABELS,
                                                output_dict=True,zero_division=0))


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    fields = fields or list(rows[0])
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def save_predictions(path, rows, probabilities):
    probs = np.asarray(probabilities)
    pred = probs.argmax(axis=1)
    records = [dict(document_id=r['id'], true_label=LABELS[r['label']], prediction=LABELS[int(p)],
                    confidence=float(pr[int(p)]), p_negative=float(pr[0]), p_neutral=float(pr[1]),
                    p_positive=float(pr[2]), input_tokens=r['token_count'], entity_fallback=int(r['fallback']))
               for r,p,pr in zip(rows,pred,probs)]
    write_csv(path, records)
    return scores([r['label'] for r in rows], pred)
