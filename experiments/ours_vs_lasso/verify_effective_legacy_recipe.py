"""Reload paired recipe/control checkpoints without training or inference."""
import argparse
import json
from pathlib import Path

import torch

from experiments.ours_vs_lasso.effective_gate_warmup import sha, write_json
from experiments.ours_vs_lasso.verify_effective_warmup import verify as verify_saved


def verify(directory, control):
    directory, control = Path(directory), Path(control)
    result = verify_saved(directory)
    prior_result = verify_saved(control)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    prior = json.loads((control / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['controls']['manifest_sha256'] == sha(control / 'manifest.json')
    assert manifest['controls']['results_sha256'] == sha(control / 'results.jsonl')
    assert manifest['config'] == prior['config'] and manifest['cases'] == prior['cases']
    assert manifest['recipe'] == dict(activation='mish', feature_dropout=.6, dropout=.04308691548552568,
                                      weight_decay=.001, dropout_seed=1000003)
    assert all(manifest[key] == prior[key] for key in ['python', 'torch', 'numpy', 'seed', 'threads', 'device', 'arms'])
    rows = [json.loads(s) for s in (directory / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
    controls = [json.loads(s) for s in (control / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
    for row in rows:
        old_row = next(r for r in controls if (r['fold'], r['arm']) == (row['fold'], row['arm']))
        assert row['data_sha256'] == old_row['data_sha256']
        assert row['reused_control'] == dict(checkpoint_sha256=old_row['checkpoint_sha256'], metrics=old_row['metrics'], epoch120=old_row['epoch120'])
        assert manifest['controls']['checkpoints'][old_row['checkpoint']] == sha(control / old_row['checkpoint'])
        new = torch.load(directory / row['checkpoint'], map_location='cpu', weights_only=True)
        old = torch.load(control / old_row['checkpoint'], map_location='cpu', weights_only=True)
        for state, ref in [(new['final'], old['final']), (new['stages'][120], old['stages'][120])]:
            assert state['recipe'] == manifest['recipe']
            assert set(state['initial']) == set(ref['initial']) | {'dropout_rng'}
            assert all(torch.equal(v, state['initial'][k]) for k, v in ref['initial'].items())
            assert torch.equal(state['torch_rng'], ref['torch_rng'])
            assert not torch.equal(state['initial']['dropout_rng'], state['model']['dropout_rng'])
        opt, old_opt = new['final']['optimizer'], old['final']['optimizer']
        assert len(opt['param_groups']) == 1 and len(old_opt['param_groups']) == 1
        group, old_group = opt['param_groups'][0], old_opt['param_groups'][0]
        assert group['weight_decay'] == .001 and old_group['weight_decay'] == 0.
        assert {k: v for k, v in group.items() if k != 'weight_decay'} == {k: v for k, v in old_group.items() if k != 'weight_decay'}
        assert set(group['params']) == set(opt['state']) == set(old_opt['state'])
    summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    assert summary['control_mean_recall'] == prior_result['mean_recall'] and summary['reused_fits'] == 12
    result.update(reused_fits=12, control_mean_recall=prior_result['mean_recall'],
                  pairing=manifest['pairing'], verifier_sha256=sha(__file__),
                  scope='Reloaded 12 new and 12 control checkpoints; matched initial parameters and sampler RNG, checked all-parameter decay and saved-state rankings. No training/inference; no global ADMM convergence claim.')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.directory, args.control)
    write_json(args.output, result)
    print(json.dumps({k: result[k] for k in ['status', 'fits', 'reused_fits', 'mean_recall', 'control_mean_recall']}))
