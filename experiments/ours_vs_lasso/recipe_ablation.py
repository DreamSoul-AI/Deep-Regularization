"""Paired 2x2x2 ablation on the frozen effective-gate XOR512 experiment."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import torch

from src.effective_gate import EffectiveGateConfig
from experiments.ours_vs_lasso.effective_gate_legacy_recipe import LegacyRecipe, fit
from experiments.ours_vs_lasso.effective_gate_warmup import ROOT, score_metrics, sha, write_json
from experiments.ours_vs_lasso.verify_effective_legacy_recipe import verify as verify_controls

CONTROL = ROOT / '.tmp/xor-warmup-20261130-v1'
FULL = ROOT / '.tmp/xor-legacy-recipe-20261130-v1'
OUT = ROOT / '.tmp/xor-recipe-ablation-20261130-v1'
DOC = ROOT / 'docs/ours-vs-lasso/recipe-ablation-20261130'
FACTORS = ('mish', 'dropout', 'weight_decay')
CELLS = [''.join(bits) for bits in product('01', repeat=3)]
SCHEDULES = {'admm240': 0, 'warm120_admm120': 120}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def recipe(cell):
    old = LegacyRecipe()
    return LegacyRecipe(activation='mish' if cell[0] == '1' else 'relu',
                        dropout=old.dropout if cell[1] == '1' else 0.,
                        feature_dropout=old.feature_dropout if cell[1] == '1' else 0.,
                        weight_decay=old.weight_decay if cell[2] == '1' else 0.)


def load_model(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def check_pair(payload, old, cell, arm, support):
    final = payload['final']
    warm = SCHEDULES[arm]
    expected = asdict(recipe(cell))
    for state, ref in ((final, old['final']), (payload['stages'][120], old['stages'][120])):
        assert state['recipe'] == expected
        for key in ('config', 'completed_epochs', 'seed', 'warmup_epochs', 'transition'):
            assert state[key] == ref[key]
        for key in ('mean', 'std', 'torch_rng'):
            assert torch.equal(state[key], ref[key])
        for key, tensor in ref['initial'].items():
            assert torch.equal(tensor, state['initial'][key])
        w = state['model']
        assert all(torch.isfinite(t).all() for t in w.values())
        assert torch.equal(w['dropout_rng'], state['initial']['dropout_rng']) == (cell[1] == '0')
        g = w['gate'] * torch.cat([w['linear.weight'], w['square_weight']]).norm(dim=0)
        assert torch.equal(g.abs(), state['scores'])
    assert len(final['trace']) == 240 and final['warmup_epochs'] == warm
    assert all(t['phase'] == 'bce_only' and 'prox' not in t for t in final['trace'][:warm])
    assert all(t['phase'] == 'admm' and t['prox']['certified'] for t in final['trace'][warm:])
    assert torch.isfinite(final['z']).all() and torch.isfinite(final['dual']).all()
    group, = final['optimizer']['param_groups']
    control_group, = old['final']['optimizer']['param_groups']
    assert group == dict(control_group, weight_decay=expected['weight_decay'])
    assert {int(s['step']) for s in final['optimizer']['state'].values()} == {3360}
    return dict(metrics=score_metrics(final['scores'], support),
                epoch120=score_metrics(payload['stages'][120]['scores'], support))


def fit_cell(cell):
    # Separate processes isolate the two constructor substitutions in fit().
    assert cell in CELLS[1:-1]
    if platform.system() == 'Windows':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = read(CONTROL / 'manifest.json')
    cfg = EffectiveGateConfig(**manifest['config'])
    rows = []
    for case in manifest['cases']:
        fold = case['fold']
        data = CONTROL / 'cases' / f'xor-fold{fold}.npz'
        assert sha(data) == case['sha256']
        with np.load(data, allow_pickle=False) as arrays:
            x = arrays['x'][arrays['train']][:, arrays['permutation']]
            y = arrays['y'][arrays['train']]
        for arm, warm in SCHEDULES.items():
            name = f'xor-fold{fold}-{arm}.pt'
            checkpoint = OUT / f'{cell}-{name}'
            if not checkpoint.exists():
                final, stages = fit(x, y, recipe=recipe(cell), seed=0, warmup_epochs=warm,
                                    config=cfg, save_epochs=(120,))
                temp = checkpoint.with_suffix('.partial')
                torch.save(dict(final=final, stages=stages), temp)
                temp.replace(checkpoint)
            saved = load_model(checkpoint)
            result = check_pair(saved, load_model(CONTROL / name), cell, arm, case['support'])
            rows.append(dict(cell=cell, arm=arm, fold=fold, support=case['support'], source='new',
                             data_sha256=case['sha256'], checkpoint=checkpoint.name,
                             checkpoint_sha256=sha(checkpoint), **result))
            print(f'{cell} fold {fold} {arm} verified', flush=True)
    return rows


def collect_controls():
    rows = []
    for cell, directory in [('000', CONTROL), ('111', FULL)]:
        for line in (directory / 'results.jsonl').read_text(encoding='utf-8').splitlines():
            prior = json.loads(line)
            record = {k: prior[k] for k in ('arm', 'fold', 'support', 'data_sha256', 'checkpoint',
                                             'checkpoint_sha256', 'metrics', 'epoch120')}
            rows.append(dict(cell=cell, source=directory.name, **record))
    return rows


def summarize(rows):
    indexed = {(r['cell'], r['arm'], r['fold']): r for r in rows}
    assert len(indexed) == len(rows) == 96
    result = {}
    for arm in SCHEDULES:
        means = {}
        for cell in CELLS:
            six = [indexed[cell, arm, i]['metrics'] for i in range(6)]
            means[cell] = sum(r['recall'] for r in six) / 6
        effects = {}
        for i, factor in enumerate(FACTORS):
            edges = {}
            for off in CELLS:
                if off[i] == '0':
                    on = off[:i] + '1' + off[i+1:]
                    edges[f'{off}->{on}'] = means[on] - means[off]
            effects[factor] = dict(paired_differences=edges, mean=sum(edges.values()) / 4)
        result[arm] = dict(mean_recall=means, effects=effects)
    return result


def run(workers):
    verify_controls(FULL, CONTROL)
    prior = read(CONTROL / 'manifest.json')
    assert (platform.python_version(), torch.__version__, np.__version__) == (prior['python'], prior['torch'], prior['numpy'])
    assert prior['arms'] == SCHEDULES
    OUT.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__), DOC / 'PROTOCOL.md', CONTROL / 'results.jsonl', FULL / 'results.jsonl',
                    CONTROL / 'manifest.json', FULL / 'manifest.json']
    hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths}
    manifest = dict(factors=FACTORS, recipes={c: asdict(recipe(c)) for c in CELLS}, arms=SCHEDULES,
                    config=prior['config'], cases=prior['cases'], data_seed=0, model_seed=0,
                    python=prior['python'], torch=torch.__version__, numpy=np.__version__, sources=hashes)
    frozen = OUT / 'manifest.json'
    if frozen.exists():
        assert read(frozen) == json.loads(json.dumps(manifest))
    else:
        write_json(frozen, manifest)
    start = datetime.now(timezone.utc).isoformat()
    rows = collect_controls()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cell_rows in pool.map(fit_cell, CELLS[1:-1]):
            rows.extend(cell_rows)
    rows.sort(key=lambda r: (r['cell'], r['arm'], r['fold']))
    assert all(sha(ROOT / p) == h for p, h in hashes.items())
    with (OUT / 'results.jsonl').open('w', encoding='utf-8') as stream:
        for r in rows:
            stream.write(json.dumps(r) + '\n')
    write_json(OUT / 'summary.json', summarize(rows))
    write_json(OUT / 'verification.json', dict(started_utc=start, finished_utc=datetime.now(timezone.utc).isoformat(),
               workers=workers, threads_per_fit=1, reused=24, new=72, status='passed',
               boundary_ties=sum(r['metrics']['boundary_tie'] for r in rows),
               results_sha256=sha(OUT / 'results.jsonl'), manifest_sha256=sha(frozen)))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=4)
    run(parser.parse_args().workers)
