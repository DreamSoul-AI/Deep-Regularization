"""Restore the legacy activation/dropout/decay bundle on the effective gate.

Single-process research adapter; reuse the frozen warm-up training loop and
previous controls. This does not change the repository's default model.
"""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.effective_gate import EffectiveGateConfig, EffectiveGateMLP
from experiments.ours_vs_lasso import effective_gate_warmup as base
from experiments.ours_vs_lasso.verify_effective_warmup import verify as verify_saved

ROOT, sha, write_json, score_metrics = base.ROOT, base.sha, base.write_json, base.score_metrics


@dataclass(frozen=True)
class LegacyRecipe:
    activation: str = 'mish'
    feature_dropout: float = .6
    dropout: float = .04308691548552568
    weight_decay: float = .001
    dropout_seed: int = 1000003


class LegacyRecipeMLP(EffectiveGateMLP):
    """Same parameters and effective coordinate; stochastic forward only.

Both input masks act AFTER centering/squaring and share the parent feature
identity. A private, checkpointed CPU RNG preserves the control's minibatches.
"""
    def __init__(self, features, square_mean, hidden_size=32, *, recipe=None):
        super().__init__(features, square_mean, hidden_size)
        self.recipe = recipe or LegacyRecipe()
        if self.recipe.activation not in ('mish', 'relu'):
            raise ValueError('Unsupported activation')
        if not (0 <= self.recipe.feature_dropout < 1 and 0 <= self.recipe.dropout < 1):
            raise ValueError('Dropout must be in [0, 1)')
        if self.recipe.activation == 'mish':
            self.layers[0], self.layers[2] = nn.Mish(), nn.Mish()
        generator = torch.Generator(device='cpu').manual_seed(self.recipe.dropout_seed)
        self.register_buffer('dropout_rng', generator.get_state())

    def forward(self, x):
        if not self.training or not (self.recipe.feature_dropout or self.recipe.dropout):
            return super().forward(x)
        if x.device.type != 'cpu':
            raise ValueError('This paired research adapter is CPU-only')
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.dropout_rng)
            gate = self.gate
            if self.recipe.feature_dropout:
                mask = (torch.rand_like(gate) > self.recipe.feature_dropout).float()
                gate = gate * mask / (1. - self.recipe.feature_dropout + 1e-8)
            mask = F.dropout(torch.ones_like(x), p=self.recipe.dropout, training=True)
            h = self.linear(x * gate * mask)
            h = h + F.linear((x.square() - self.square_mean) * gate * mask, self.square_weight)
            h = self.layers[0](h)
            h = F.dropout(h, p=self.recipe.dropout, training=True)
            h = self.layers[3](self.layers[2](self.layers[1](h)))
            self.dropout_rng.copy_(torch.get_rng_state())
        return h


def fit(inputs, targets, *, recipe=None, **kwargs):
    """Scope two constructor substitutions to one synchronous fit.

    Reuse the retained loop verbatim (including its continuous Adam state).
    Do not run concurrent fits in this process while the constructors are bound.
    """
    recipe = recipe or LegacyRecipe()
    adam = torch.optim.Adam

    def model_factory(*args):
        return LegacyRecipeMLP(*args, recipe=recipe)

    def optimizer_factory(params, **options):
        options['weight_decay'] = recipe.weight_decay
        return adam(params, **options)

    with patch.object(base, 'EffectiveGateMLP', model_factory), patch.object(torch.optim, 'Adam', optimizer_factory):
        state, stages = base.fit(inputs, targets, **kwargs)
    for item in [state, *stages.values()]:
        item['recipe'] = asdict(recipe)
    return state, stages


def run(output, control):
    output, control = Path(output), Path(control)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    write_json(output / 'status.json', dict(status='verifying_controls', completed_fits=0))
    started = time.perf_counter()
    try:
        control_receipt = verify_saved(control)
        prior = json.loads((control / 'manifest.json').read_text(encoding='utf-8'))
        assert (prior['python'], prior['torch'], prior['numpy']) == (platform.python_version(), torch.__version__, np.__version__)
        config, recipe = EffectiveGateConfig(**prior['config']), LegacyRecipe()
        controls = [json.loads(s) for s in (control / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
        (output / 'cases').mkdir()
        for case in prior['cases']:
            name = f"xor-fold{case['fold']}.npz"
            shutil.copyfile(control / 'cases' / name, output / 'cases' / name)
            assert sha(output / 'cases' / name) == case['sha256']
        sources = list(prior['sources']) + [
            'src/feature_selection.py',
            'experiments/ours_vs_lasso/effective_gate_legacy_recipe.py',
            'experiments/ours_vs_lasso/verify_effective_warmup.py',
            'experiments/ours_vs_lasso/verify_effective_legacy_recipe.py',
            'tests/ours_vs_lasso/test_effective_legacy_recipe.py',
            'docs/ours-vs-lasso/legacy-recipe-20261130/PROTOCOL.md']
        manifest = dict(scope='XOR512 paired legacy recipe bundle: 12 new fits, 12 saved controls; ranking only',
                        run_id=output.name, pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat(),
                        config=asdict(config), recipe=asdict(recipe), arms=prior['arms'], seed=0,
                        threads=1, device='cpu', python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                        cases=prior['cases'], historical_pairing=prior['historical_pairing'],
                        pairing='Exact same input bytes, initial trainable tensors, environment and minibatch RNG as previous warm-up controls.',
                        sources={name: sha(ROOT / name) for name in sources},
                        controls=dict(run_id=prior['run_id'], manifest_sha256=sha(control / 'manifest.json'),
                                      results_sha256=sha(control / 'results.jsonl'),
                                      checkpoints={r['checkpoint']: r['checkpoint_sha256'] for r in controls}))
        write_json(output / 'manifest.json', manifest)
        write_json(output / 'control_verification.json', control_receipt)
        for fold in range(6):
            with np.load(output / 'cases' / f'xor-fold{fold}.npz', allow_pickle=False) as case:
                inputs = case['x'][case['train']][:, case['permutation']]
                targets, support = case['y'][case['train']], case['support'].tolist()
            for arm, warmup in manifest['arms'].items():
                write_json(output / 'status.json', dict(status='running', fold=fold, arm=arm, completed_fits=len(rows), total_fits=12))
                def progress(epoch, trace):
                    if epoch % 60 == 0:
                        print(f"fold={fold} arm={arm} epoch={epoch} loss={trace['task_loss']:.6f}", flush=True)
                begin = time.perf_counter()
                state, stages = fit(inputs, targets, recipe=recipe, warmup_epochs=warmup, config=config,
                                    save_epochs=(120,), on_epoch=progress)
                old_row = next(r for r in controls if (r['fold'], r['arm']) == (fold, arm))
                assert sha(control / old_row['checkpoint']) == old_row['checkpoint_sha256']
                old = torch.load(control / old_row['checkpoint'], map_location='cpu', weights_only=True)
                assert all(torch.equal(value, state['initial'][key]) for key, value in old['final']['initial'].items())
                assert torch.equal(state['torch_rng'], old['final']['torch_rng'])
                assert torch.equal(stages[120]['torch_rng'], old['stages'][120]['torch_rng'])
                checkpoint = output / f'xor-fold{fold}-{arm}.pt'
                torch.save(dict(final=state, stages=stages), checkpoint)
                row = dict(fold=fold, arm=arm, data_sha256=manifest['cases'][fold]['sha256'], support=support,
                           checkpoint=checkpoint.name, checkpoint_sha256=sha(checkpoint), seconds=time.perf_counter() - begin,
                           metrics=score_metrics(state['scores'], support), epoch120=score_metrics(stages[120]['scores'], support),
                           scores=state['scores'].tolist(), transition=state['transition'], final_trace=state['trace'][-1],
                           admm_updates=sum(t['phase'] == 'admm' for t in state['trace']),
                           certified_updates=sum(t.get('prox', {}).get('certified', False) for t in state['trace']),
                           reused_control=dict(checkpoint_sha256=old_row['checkpoint_sha256'], metrics=old_row['metrics'], epoch120=old_row['epoch120']))
                with (output / 'results.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                rows.append(row)
                print(f"DONE fold={fold} arm={arm} recall={row['metrics']['recall']}", flush=True)
        assert all(sha(ROOT / name) == digest for name, digest in manifest['sources'].items())
        summary = dict(status='complete', completed_fits=len(rows), reused_fits=12, seconds=time.perf_counter() - started,
                       completed_at=datetime.now(timezone.utc).isoformat(),
                       mean_recall={a: sum(r['metrics']['recall'] for r in rows if r['arm'] == a) / 6 for a in manifest['arms']},
                       epoch120_recall={a: sum(r['epoch120']['recall'] for r in rows if r['arm'] == a) / 6 for a in manifest['arms']},
                       control_mean_recall={a: sum(r['metrics']['recall'] for r in controls if r['arm'] == a) / 6 for a in manifest['arms']})
        write_json(output / 'summary.json', summary)
        write_json(output / 'status.json', summary)
        print(json.dumps(summary), flush=True)
    except BaseException as exc:
        write_json(output / 'status.json', dict(status='failed', completed_fits=len(rows), error=repr(exc)))
        raise


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.control)
