"""Matched XOR512 follow-up using the frozen pruning and evaluation code."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import repeat
import json
from pathlib import Path
import platform
from unittest.mock import patch

import numpy as np
import torch

from experiments.ours_vs_lasso import report_xor_gate_budget as evaluation
from experiments.ours_vs_lasso import xor_gate_budget as training
from experiments.ours_vs_lasso.validate_current_dropout import DOC, ROOT, sha


CUTS = {36: 256, 48: 128, 72: 64, 96: 32, 120: 16, 144: 8, 168: 4, 192: 2}
LOCAL = ROOT / '.tmp/xor-gate-budget-512-first36-v1'
REPORT = DOC / 'xor-budget-first36'
REFERENCE = training.REPORT / 'results.json'


def run_fold(row, manifest_hash):
    # A worker has its own interpreter on Windows. Bind only the new schedule
    # and output directory, leaving the original training source verifiable.
    with patch.multiple(training, CUTS=CUTS, LOCAL=LOCAL):
        training.run_fold(row, manifest_hash)


def preflight(rows, old):
    source = old['manifest']
    assert source == json.loads((training.LOCAL / 'manifest.json').read_bytes())
    assert source['cuts'] == {str(k): v for k, v in training.CUTS.items()}
    assert [(24 if k == 36 else k, v) for k, v in CUTS.items()] == list(training.CUTS.items())
    assert source['config'] == asdict(training.CONFIG) and source['recipe'] == asdict(training.DROPOUT)
    assert (platform.python_version(), np.__version__, str(torch.__version__)) == tuple(
        source[k] for k in ('python', 'numpy', 'torch'))
    assert all(sha(ROOT / p) == h for p, h in source['sources'].items())
    assert sha(Path(evaluation.__file__)) == old['analysis_sha256']
    reference = {f['fold']: f for f in old['folds']}
    assert sorted(reference) == list(range(6))
    assert sorted(i for i, f in reference.items() if f['stages'][-1]['ranking']['hits'] == 0) == [1, 2, 3, 5]
    for row in rows:
        fold = row['fold']
        prior = reference[fold]
        assert row['case_sha256'] == prior['case_sha256']
        assert row['checkpoint_sha256'] == prior['control_checkpoint_sha256']
        training.read_case(row)
        training.read_control(row)
        assert sha(training.LOCAL / f'fold-{fold}.pt') == prior['budget_checkpoint_sha256']
    paths = [Path(__file__), Path(evaluation.__file__), Path(evaluation.__file__).with_name('diagnose_xor_checkpoints.py'),
             REFERENCE, REPORT / 'PROTOCOL.md', DOC / 'xor-diagnosis.json']
    sources = {**source['sources'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in paths}}
    return {**source, 'cuts': {str(k): v for k, v in CUTS.items()}, 'sources': sources}


def compare_prior(result, old):
    by_fold = {f['fold']: f for f in old['folds']}
    assert result['reused_control'] == old['reused_control']
    comparisons = []
    for f in result['folds']:
        prior = by_fold[f['fold']]
        assert f['control'] == prior['control'] and f['shuffled_true_columns'] == prior['shuffled_true_columns']
        pair = dict(fold=f['fold'], checkpoint24_sha256=prior['budget_checkpoint_sha256'])
        for name, record in [('first24', prior), ('first36', f)]:
            first, second, *_, final = record['stages']
            pair[name] = dict(first_ranks=first['true_ranks_before'],
                              survived_first=first['surviving_true'], survived_48=second['surviving_true'],
                              exit_epochs=record['exit_epochs'], final_hits=final['ranking']['hits'],
                              independent=final['independent'])
        comparisons.append(pair)
    return comparisons


def run(report_only):
    torch.set_num_threads(1)
    rows = training.controls()
    old = json.loads(REFERENCE.read_bytes())
    manifest = preflight(rows, old)
    LOCAL.mkdir(exist_ok=True, parents=True)
    path = LOCAL / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_bytes()) == manifest
    else:
        if report_only:
            raise FileNotFoundError(path)
        path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    if not report_only:
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(run_fold, rows, repeat(sha(path))))
    with patch.multiple(evaluation, CUTS=CUTS, LOCAL=LOCAL):
        result = evaluation.summarize()
    result['paired_first_cut'] = compare_prior(result, old)
    result['first24_final'] = old['summary'][-1]
    output = REPORT / 'results.json'
    temporary = output.with_suffix('.partial')
    temporary.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    temporary.replace(output)
    print(json.dumps(result['summary'][-1], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true', help='Verify and score saved models without training.')
    run(parser.parse_args().report_only)
