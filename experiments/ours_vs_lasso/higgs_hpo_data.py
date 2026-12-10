"""Pinned Higgs inputs and train-only Flow fits shared by the Optuna studies."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from higgs_claim_runs import CASES, case_name, put_json
from neurips23_higgs import K, REV, FLOW_REV, digest, split_ids, upstream
from real_benchmark import load_flow
from report_neurips23_higgs import ROOT


REPO = Path('.tmp/neurips23-upstream')
DATA = Path('.tmp/neurips23-data')
RUN = ROOT / 'tuned'
TMP = Path('.tmp/higgs-hpo')
FACTORS = (.25, .5, 1., 2., 4.)
BASE = 0.021935347467660904
SEARCH_SEED = 1


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Higgs:
    def __init__(self, index):
        kind, frac = CASES[index]
        self.name = case_name(kind, frac)
        self.folder = RUN / self.name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.loader, self.mlp, self.warmup, _, self.hyp = upstream(REPO, DATA)
        ref = read(ROOT / 'claims' / (self.name + '-flow.json'))
        assert ref['upstream'] == REV and ref['flow_revision'] == FLOW_REV
        assert ref['selector']['penalty'] == BASE and ref['hyp'] == self.hyp
        self.x, _, self.y, self.info, _ = self.loader['get_data'](
            'higgs_small', 'binclass', seed=0, add_noise=kind, noise_percent=frac)
        raw, labels, self.rows = split_ids(DATA / 'higgs_small')
        self.fingerprint = digest(self.x['train'])
        assert self.fingerprint == ref['train_input_sha256']
        assert (digest(raw), digest(labels)) == (ref['x_sha256'], ref['y_sha256'])
        with np.load(ROOT / 'claims' / (self.name + '-flow.npz')) as z:
            for part, ids in self.rows.items():
                assert np.array_equal(ids, z[part])
                assert np.array_equal(self.x[part][:, :K], raw[ids], equal_nan=True)
                assert np.array_equal(self.y[part], labels[ids])
        self.d = self.x['train'].shape[1]
        self.norm_cache = {}

    def inputs(self, cols, parts=('train', 'val')):
        key = (tuple(cols), tuple(parts))
        if key not in self.norm_cache:
            x = {p: self.x[p][:, cols] for p in parts}
            ds = self.loader['TabularDataset'](x, None, {p: self.y[p] for p in parts},
                                               dict(self.info, n_num_features=len(cols)),
                                               'quantile', 'indices', 0, None)
            self.norm_cache[key] = {p: a.contiguous().float()
                                    for p, a in ds.preprocess_data()[0].items()}
        return self.norm_cache[key]

    def ranking(self, factor, seed):
        assert factor in FACTORS and seed in range(10)
        path = self.folder / f'flow-{factor:g}-seed{seed}.json'
        if not path.exists():
            started = time.monotonic()
            print(time.strftime('%H:%M:%S'), 'Fitting', self.name, factor, seed, flush=True)
            flow = load_flow(Path('.tmp/neurips23-cache').resolve())
            assert flow.flow.PENALTIES['xor'] == BASE
            x = self.inputs(list(range(self.d)), ('train',))['train']
            result = flow.fit_current(x, self.y['train'], seed=seed,
                                      penalty=BASE * factor, device='cuda')
            scores = result['scores']
            assert scores.shape == (self.d,) and torch.isfinite(scores).all()
            put_json(path, dict(case=self.name, seed=seed, factor=factor,
                                train_input_sha256=self.fingerprint, flow_revision=FLOW_REV,
                                scores=scores.tolist(), config=result['config'],
                                selected=torch.topk(scores, K).indices.tolist(),
                                seconds=time.monotonic() - started, torch=torch.__version__))
        rec = read(path)
        assert (rec['seed'], rec['factor'], rec['case']) == (seed, factor, self.name)
        assert rec['train_input_sha256'] == self.fingerprint and rec['flow_revision'] == FLOW_REV
        assert rec['config']['penalty'] == BASE * factor
        assert torch.topk(torch.tensor(rec['scores']), K).indices.tolist() == rec['selected']
        return rec['selected']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=int, nargs='+', choices=range(6), default=list(range(6)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    for i in args.cases:
        data = Higgs(i)
        for factor in FACTORS:
            data.ranking(factor, SEARCH_SEED)
            print(time.strftime('%H:%M:%S'), 'Ready', data.name, factor, flush=True)
