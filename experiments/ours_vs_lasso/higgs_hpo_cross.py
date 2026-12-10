"""Cross two frozen rankings with two MLP recipes, without further tuning."""
import argparse
from hashlib import sha256
import time

import numpy as np
import torch

from higgs_claim_runs import CASES, case_name, put_json
from higgs_hpo import SEEDS, train
from higgs_hpo_data import RUN, ROOT, SEARCH_SEED, Higgs, read


def recipes(data):
    lock = read(data.folder / 'flow/winner.json')
    assert lock['ledger_sha256'] == sha256((data.folder / 'flow/trials.json').read_bytes()).hexdigest()
    winner = lock['config']
    pilot = read(ROOT / 'claims' / (data.name + '-flow.json'))
    default = dict(model={k: pilot['mlp'][k] for k in ('d_embedding', 'd_layers', 'dropout')},
                   train={k: float(pilot['hyp'][k]) for k in ('lr', 'weight_decay')})
    return [('base', 1.), ('chosen', winner['factor'])], [('default', default), ('chosen', winner)]


def run(data):
    ranks, mlps = recipes(data)
    out = data.folder / 'cross'
    out.mkdir(exist_ok=True)
    for label, factor in ranks:
        if label == 'chosen' and factor == 1.:
            continue
        cols = data.ranking(factor, SEARCH_SEED)
        features = data.inputs(cols, ('train', 'val', 'test'))
        for tag, cfg in mlps:
            for seed in SEEDS:
                path = out / f'{label}-{tag}-{seed}.json'
                archive = path.with_suffix('.npz')
                meta = dict(config=cfg, selected=cols, selector_seed=SEARCH_SEED, factor=factor)
                if path.exists():
                    prev = read(path)
                    assert prev['meta'] == meta and prev['result']['seed'] == seed
                    assert sha256(archive.read_bytes()).hexdigest() == prev['sha256']
                    continue
                scores, pred = train(data, features, cfg, seed, final=True)
                np.savez_compressed(archive, logits=pred)
                put_json(path, dict(meta=meta, result=scores, sha256=sha256(archive.read_bytes()).hexdigest()))
                print(time.strftime('%H:%M:%S'), data.name, label, tag, seed, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wait', action='store_true', help='Queue each cross after its validation winner is locked')
    ap.add_argument('--cases', type=int, nargs='+', choices=range(6), default=list(range(6)))
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    for i in args.cases:
        name = case_name(*CASES[i])
        print(time.strftime('%H:%M:%S'), 'Checking lock', name, flush=True)
        if args.wait:
            while not (RUN / name / 'flow/winner.json').exists():
                time.sleep(20)
        with torch.cuda.stream(torch.cuda.Stream()):
            run(Higgs(i))
