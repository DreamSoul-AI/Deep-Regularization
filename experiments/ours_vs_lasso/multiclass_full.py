"""Matched all-column comparator for the archived multiclass Flow runs."""
from pathlib import Path
import time

import numpy as np
import torch

import multiclass_neurips as mc

ROOT = mc.OUT.parent / 'paired'
ALL = ROOT / 'full'
ORDER = ('gesture', 'eye', 'otto', 'jannis', 'helena', 'aloi', 'covtype')


def data_for(name, case, modules):
    kind, frac = case
    tag = mc.case_name(*case)
    stem = mc.OUT / name / tag
    old = mc.read(stem.with_suffix('.json'))
    loader, _, _, model, hyp = modules
    x, y, info, k, norm, provenance = mc.load_split(name, kind, frac, loader)
    assert all(old[key] == value for key, value in provenance.items())
    assert (old['dataset'], old['kind'], old['fraction']) == (name, kind, frac)
    assert (old['mlp'], old['hyp'], old['mlp_seed']) == (model, hyp, mc.SEED)
    assert old['upstream'] == mc.REV and old['mlp_graph'] and old['normalization'] == norm
    assert old['k'] == k and old['classes'] == info['n_classes']
    with np.load(stem.with_suffix('.npz')) as f:
        cols = f['selected']
        assert len(cols) == k and len(set(cols)) == k
    return old, x, y, info, norm, cols


def run_all():
    torch.set_num_threads(1)
    modules = mc.upstream(mc.REPO, mc.DATA)
    loader, mlp, _, model, hyp = modules
    for name in ORDER:
        folder = ALL / name
        folder.mkdir(exist_ok=True, parents=True)
        for case in mc.CASES:
            tag = mc.case_name(*case)
            stem = folder / tag
            if stem.with_suffix('.json').exists():
                assert stem.with_suffix('.npz').exists()
                continue
            print(time.strftime('%H:%M:%S'), 'Start', name, tag, flush=True)
            start = time.monotonic()
            old, x, y, info, norm, cols = data_for(name, case, modules)
            full = mc.preprocess(loader, x, y, info, norm, np.arange(old['d']))
            assert full['train'].shape[1] == old['d']
            del x
            with torch.cuda.stream(torch.cuda.Stream()):
                metrics, preds = mc.evaluate(full, y, old['classes'], mlp, model, hyp, graph=True)
            del full
            meta = {k:old[k] for k in ('dataset','kind','fraction','d','classes','train','y','raw',
                                        'rows','mlp_seed','mlp','hyp','mlp_graph','normalization','upstream')}
            mc.save(stem.with_suffix('.npz'), **preds)
            mc.put_json(stem.with_suffix('.json'), dict(**meta, **metrics, elapsed=time.monotonic()-start))
            print(time.strftime('%H:%M:%S'), 'DONE', name, tag, 'full', round(metrics['accuracy'], 5),
                  'flow', round(old['accuracy'], 5), 'elapsed',round(time.monotonic()-start, 1),flush=True)


if __name__ == '__main__':
    run_all()
