"""Matched input-pretraining and gate ablations. Run from the repository root."""
import argparse
import copy
import importlib.util
from pathlib import Path

import numpy as np
import torch

import main_synthetic
import multiclass_oracle as oracle
from multiclass_checkpoints import optimizer, prepare, score_columns, test_columns
from multiclass_flow import VectorEndpoint, flow, pretrain, segment, simplex
from multiclass_p0 import mc, write_json
from multiclass_p0_eye import probes


OUT = Path('docs/ours-vs-lasso/paper/components')
ARMS = ('full', 'no_pretraining', 'fixed_gate')
REAL = ('eye', 'gesture')


def masked_inputs(nfeatures, device):
    generator = torch.Generator().manual_seed(19)
    return (torch.rand(3000, nfeatures, generator=generator) > .5).to(device).float().div_(.5 + 1e-8)


@torch.no_grad()
def feature_scores(model):
    return (model.gate.abs() * model.column_norm()).detach().cpu().numpy().copy()


def arm_model(initial, pretrained, arm):
    model = copy.deepcopy(initial if arm == 'no_pretraining' else pretrained)
    if arm == 'fixed_gate':
        assert torch.all(model.gate == 1)
        model.gate.requires_grad_(False)
    return model


def real_selection(ds, case):
    old, _, y, _, _, _, matrices = case
    k = old['k']
    reference = oracle.OUT / ds / 'seed-0'
    frozen = mc.read(reference / 'selection.json')
    codes = simplex(old['classes']).cuda()
    labels = codes[torch.as_tensor(y['train'], dtype=torch.long, device='cuda')]
    x = matrices['train'].cuda()
    space = flow.spatial_basis(x)
    val = probes(matrices, y, codes)['val']
    masks = masked_inputs(x.shape[1], x.device)
    torch.default_generator.manual_seed(0)
    initial = VectorEndpoint(x.shape[1], codes.shape[1]).cuda()
    pretrained = copy.deepcopy(initial)
    pretrain(pretrained, x, 256, 1500)
    for arm in ARMS:
        folder = OUT / ds / arm
        folder.mkdir(parents=True, exist_ok=True)
        model = arm_model(initial, pretrained, arm)
        rows = []

        @torch.no_grad()
        def record(step):
            rows.append((step, oracle.validation_loss(model, val, codes, 'denoise'),
                         model.gate.detach().cpu().numpy().copy(),
                         model.column_norm().detach().cpu().numpy().copy()))

        record(0)
        segment(model, space, labels, optimizer(model), torch.Generator().manual_seed(17),
                3000, 256, masks=masks, graph=True, observe=record)
        trace = score_columns(rows, k)
        np.testing.assert_array_equal(trace['step'], np.arange(0, 3001, 250))
        if arm == 'fixed_gate':
            assert (trace['gate'] == 1).all()
        if arm == 'full':
            with np.load(reference / 'trace.npz') as saved:
                np.testing.assert_allclose(trace['val_loss'], saved['val_loss'][:13], rtol=1e-6)
                np.testing.assert_array_equal(trace['selected'], saved['selected'][:13])
        mc.save(folder / 'trace.npz', **trace)
        best = int(np.argmin(trace['val_loss']))
        lock = dict(dataset=ds, arm=arm, train_hash=old['train'], k=k, mlp_config=case[5],
                    selector_seed=0, mlp_seed=1, readouts={})
        for name, i in [('validation', best), ('matched_step', frozen['best_step'] // 250)]:
            lock['readouts'][name] = dict(step=int(trace['step'][i]), loss=float(trace['val_loss'][i]),
                                          columns=np.sort(trace['selected'][i]).tolist())
        if arm == 'full':
            assert lock['readouts']['validation']['columns'] == frozen['columns']
        write_json(folder / 'selection.json', lock)
        print(ds, arm, 'locked', int(trace['step'][best]), flush=True)


def real_evaluation(ds, case, modules):
    labels = case[2]
    reference = oracle.OUT / ds / 'seed-0'
    baseline = mc.read(reference / 'selection.json')
    locks = [mc.read(OUT / ds / arm / 'selection.json') for arm in ARMS]
    with np.load(reference / 'predictions.npz') as f:
        cache = {tuple(baseline['columns']): (f['flow'].copy(), f['flow_val'].copy())}
    results = []
    for lock in locks:
        folder = OUT / ds / lock['arm']
        preds = {}
        for name, selection in lock['readouts'].items():
            cols = tuple(selection['columns'])
            if cols not in cache:
                test_pred, val_pred, _ = test_columns(np.asarray(cols), case, modules)
                cache[cols] = (test_pred, val_pred)
            test_pred, val_pred = cache[cols]
            preds[name], preds[name+'_val'] = test_pred, val_pred
            results.append(dict(dataset=ds, arm=lock['arm'], readout=name, step=selection['step'],
                                k=lock['k'], n_noise=sum(c >= lock['k'] for c in cols),
                                correct=int(np.sum(test_pred == labels['test'])), n=len(test_pred),
                                accuracy=float(np.mean(test_pred == labels['test']))))
        mc.save(folder / 'predictions.npz', **preds)
    write_json(OUT / ds / 'results.json', results)
    print(ds, 'evaluation complete', flush=True)


def run_real():
    modules = mc.upstream(mc.REPO, mc.DATA)
    cases = {ds: prepare(ds, True, modules) for ds in REAL}
    for ds, case in cases.items():
        real_selection(ds, case)
    for ds, case in cases.items():
        real_evaluation(ds, case, modules)


def run_xor(benchmark, *, gate_terminal=False):
    spec = importlib.util.spec_from_file_location('fsb_generator', benchmark / 'src/data.py')
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    frozen = {r['fold']: r for r in mc.read(OUT.parent.parent / 'binary-main/folds.json')
              if r['task'] == 'xor' and r['d'] == 512 and r['method'] == 'chosen'}
    assert set(frozen) == set(range(6))
    for meta, (x, y, _, support) in main_synthetic.cases(generator, 'xor', 512):
        fold = meta['fold']
        folder = OUT / 'xor512' / str(fold)
        folder.mkdir(parents=True, exist_ok=True)
        assert meta['sha'] == frozen[fold]['case'] and set(support.tolist()) == set(frozen[fold]['support'])
        result_file = folder / ('terminal-gates.json' if gate_terminal else 'result.json')
        if result_file.exists():
            continue
        x = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device='cuda')
        labels = torch.as_tensor(y, dtype=torch.float32, device='cuda').reshape(-1, 1)
        if torch.all((labels == 0) | (labels == 1)):
            labels = 2*labels - 1
        assert torch.all((labels == -1) | (labels == 1))
        torch.default_generator.manual_seed(0)
        initial = flow.ConditionalLabelEndpoint(512).cuda()
        pretrained = copy.deepcopy(initial)
        flow.pretrain_x(pretrained, x)
        space = flow.spatial_basis(x)
        masks = masked_inputs(512, x.device)
        scores = {}
        for arm in (('full', 'fixed_gate') if gate_terminal else ARMS):
            model = arm_model(initial, pretrained, arm)
            opt = optimizer(model)
            rng = torch.Generator().manual_seed(17)
            flow.fit_y_segment(model, space, labels, opt, rng, 3000, masks=masks)
            scores[arm] = feature_scores(model)
            if gate_terminal:
                with np.load(folder / 'scores.npz') as prior:
                    np.testing.assert_array_equal(scores[arm], prior[arm])
                flow.fit_y_segment(model, space, labels, opt, rng, 6000)
                scores[arm] = feature_scores(model)
            if arm == 'fixed_gate':
                np.testing.assert_array_equal(scores[arm], model.column_norm().detach().cpu().numpy())
            if arm == 'no_pretraining':
                flow.fit_y_segment(model, space, labels, opt, rng, 6000, penalty=flow.PENALTIES['xor'])
                scores['no_pretraining_terminal'] = feature_scores(model)
        records = {}
        for name, values in scores.items():
            assert np.isfinite(values).all()
            top = np.argsort(-values, kind='stable')[:2]
            records[name] = dict(top=top.tolist(), hits=len(set(top) & set(support)))
        mc.save(folder / ('terminal-gates.npz' if gate_terminal else 'scores.npz'), **scores)
        write_json(result_file, dict(fold=fold, case=meta['sha'], support=support.tolist(),
                   readouts=records, archived_full_terminal={'hits':frozen[fold]['hits'],
                                                              'top':frozen[fold]['top']}))
        print('xor512 fold', fold, 'complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('real', 'xor', 'xor_terminal'))
    parser.add_argument('--benchmark', type=Path)
    args = parser.parse_args()
    if args.stage.startswith('xor') and args.benchmark is None:
        parser.error('xor requires --benchmark with the Feature-Selection-Benchmark checkout')
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.stage == 'real':
            run_real()
        else:
            run_xor(args.benchmark, gate_terminal=args.stage == 'xor_terminal')
