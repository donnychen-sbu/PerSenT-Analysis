"""Deterministic 12-core + 10-follow-up experimental design."""
from src.data import read_json


def core_configs(path='configs/core.json'):
    return read_json(path)


def followups(core, dev_scores):
    # Select using dev only. Ties are resolved deterministically by ID.
    ordered = sorted((c for c in core if c['model'] != 'lr' and c['id'] in dev_scores),
                     key=lambda c: (-dev_scores[c['id']], c['id']))
    if not ordered:
        raise ValueError('At least one completed transformer needed')
    best = ordered[0]
    other = next((c for c in ordered if c['model'] != best['model']), None)
    if other is None:
        raise ValueError('Need two completed transformer architectures for seed study')
    head = next(c for c in core if c['model'] == best['model'] and c['input']=='head' and c['max_length']==512)
    out = []
    def add(id, parent, group, **overrides):
        # Allocate independent follow-ups alternately between the two GPUs.
        out.append(dict(parent, id=id, parent=parent['id'], group=group,
                        worker='a' if len(out)%2==0 else 'b', **overrides))
    # dict(parent, **kwargs) permits overrides, but not duplicate explicit keywords.
    add('E1', head, 'context', max_length=64)
    add('E2', head, 'context', max_length=256)
    add('F1', best, 'data_fraction', train_fraction=.25)
    add('F2', best, 'data_fraction', train_fraction=.50)
    add('G1', best, 'entity_variant', variant='markers')
    add('G2', best, 'entity_variant', variant='masked')
    add('H1', best, 'seed', seed=17)
    add('H2', best, 'seed', seed=123)
    add('H3', other, 'seed', seed=17)
    add('H4', other, 'seed', seed=123)
    return dict(best_core_transformer=best['id'], second_architecture=other['id'], configs=out)
