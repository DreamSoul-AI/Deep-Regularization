"""Read-only reconstruction of saved XOR512 rankings; never trains a model."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/analyses/xor_mechanisms_20261118_v1'
STUDIES = {
    'components': ('xor_components_20261109_v1', 'b4210308d7a3c078c7f9302f774443ef8a8e158a620b1864419c3c3fccf71e5d'),
    'path': ('xor_hierarchy_path_20261112_v1', 'a093b5b42a4693b0de374959dfad9c16bf5dc81cdb1d29296d4457b0a3bb0585'),
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def recovery(scores, ids, support, nonzero=True):
    scores = np.asarray(scores, float)
    ids = np.asarray(ids)
    truth = np.isin(ids, support)
    eligible = np.flatnonzero(scores > 0) if nonzero else np.arange(len(scores))
    order = eligible[np.lexsort((ids[eligible], -scores[eligible]))]
    chosen = order[:2]
    if len(chosen) == 0:
        return dict(value=0., lower=0., upper=0., selected=[])
    cut = scores[chosen[-1]]
    above = eligible[scores[eligible] > cut]
    tied = eligible[scores[eligible] == cut]
    seats = len(chosen) - len(above)
    sure = int(truth[above].sum())
    positive = int(truth[tied].sum())
    return dict(value=float(truth[chosen].sum() / 2),
                lower=(sure + max(0, seats - (len(tied) - positive))) / 2,
                upper=(sure + min(seats, positive)) / 2,
                selected=ids[chosen].tolist())


def score_row(scores, ids, support, updates, **extra):
    scores = np.asarray(scores, float)
    positions = [int(np.flatnonzero(ids == j)[0]) for j in support]
    ranks = [[int((scores > scores[j]).sum()) + 1, int((scores >= scores[j]).sum())] for j in positions]
    return dict(updates=int(updates), recall=recovery(scores, ids, support),
                true_rank_bounds=ranks, true_scores=scores[positions].tolist(),
                active=int((scores > 0).sum()), **extra)


def verify_study(key):
    name, expected = STUDIES[key]
    root = ROOT / 'results/studies' / name
    assert sha(root / 'freeze.json') == expected
    freeze, completion = read(root / 'freeze.json'), read(root / 'completion.json')
    assert completion['freeze_sha256'] == expected
    for mapping in (freeze['files'], completion['files']):
        for name, digest in mapping.items():
            assert sha(root / name) == digest, name
    parent_count = 0
    if key == 'path':
        proof = read(root / 'parent_evidence.json')
        parent = Path(read(root / 'study.json')['parent_root'])
        actual = {p.relative_to(parent).as_posix(): sha(p) for p in parent.rglob('*') if p.is_file()}
        assert actual == proof['files']
        parent_count = len(actual)
    return root, dict(freeze_sha256=expected, frozen_files=len(freeze['files']),
                      output_hashes=len(completion['files']), preserved_parent_files=parent_count,
                      completion_sha256=sha(root / 'completion.json'))


def extract(root, job):
    d = root / 'jobs' / job['job_id']
    accepted = read(root / 'accepted' / (job['job_id'] + '.json'))
    assert accepted == dict(job_id=job['job_id'], freeze_sha256=sha(root / 'freeze.json'),
                           completion_sha256=sha(d / 'completion.json'))
    assert read(d / 'worker_config.json')['job'] == job
    with np.load(root / 'inputs' / job['input']) as data:
        ids, support = data['original_feature_ids'], data['support']
    assert sha(root / 'inputs' / job['input']) == job['input_sha256']
    result = read(d / 'result.json')
    assert result['updates'] == 24000
    assert result['original_feature_ids'] == ids.tolist()
    is_lasso = job.get('method') == 'lassonet'
    rows, auxiliary = [], []
    if is_lasso:
        for checkpoint, updates in [('initial.pt', 0), ('dense.pt', 300)]:
            weights = torch.load(d / checkpoint, map_location='cpu', weights_only=False)
            norm = torch.linalg.vector_norm(weights['skip.weight'], dim=0).numpy()
            rows.append(score_row(norm, ids, support, updates, phase='initial' if updates == 0 else 'dense'))
        with (d / 'path.jsonl').open() as f:
            path = [json.loads(line) for line in f]
        for row in path:
            prefix = np.where(np.asarray(row['removed']) == 0, 396, row['removed'])
            primary = recovery(prefix, ids, support, nonzero=False)
            rows.append(score_row(row['norm'], ids, support, row['updates'],
                                  phase='path', point=row['point'], penalty=row['lambda_'], prefix=primary))
        final = recovery(result['scores'], ids, support, nonzero=False)
        nonempty = [r for r in rows if r['phase'] == 'path' and r['active'] > 0]
        summary = dict(dense=rows[1], last_nonempty=nonempty[-1] if nonempty else None,
                       first_empty=next((r['updates'] for r in rows[2:] if r['active'] == 0), None),
                       first_guaranteed_prefix_full=next((r['updates'] for r in rows[2:] if r['prefix']['lower'] == 1), None),
                       first_guaranteed_norm_full=next((r['updates'] for r in rows if r['active'] > 0 and r['recall']['lower'] == 1), None),
                       guard_activations=result['guard_activations'])
    else:
        with (d / 'history.jsonl').open() as f:
            for line in f:
                row = json.loads(line)
                rows.append(score_row(np.abs(row['g']), ids, support, row['global_step'],
                                      phase='train', penalty=row['C']))
                auxiliary.append(score_row(np.abs(row['z']), ids, support, row['global_step'], phase='auxiliary'))
        final = recovery(result['scores'], ids, support)
        summary = dict(first=rows[0], final=rows[-1], auxiliary_final=auxiliary[-1],
                       epochs_with_any_recovery=sum(r['recall']['lower'] > 0 for r in rows),
                       epochs_with_full_recovery=sum(r['recall']['lower'] == 1 for r in rows),
                       auxiliary_epochs_with_any_recovery=sum(r['recall']['lower'] > 0 for r in auxiliary),
                       ever_recovered_ids=[int(x) for x in sorted(set().union(*(set(r['recall']['selected']) & set(support) for r in rows)))],
                       min_true_rank=[min(r['true_rank_bounds'][i][0] for r in rows) for i in range(2)],
                       g_active_range=[min(r['active'] for r in rows), max(r['active'] for r in rows)],
                       z_active_range=[min(r['active'] for r in auxiliary), max(r['active'] for r in auxiliary)])
    for a, b in [('value','recall_at_k'), ('lower','recall_at_k_lower'), ('upper','recall_at_k_upper')]:
        assert final[a] == result['evaluation'][b], (job['job_id'], a)
    return dict(job_id=job['job_id'], arm=job['arm'], instance=job['instance'],
                input_sha256=job['input_sha256'], support=support.tolist(), final=final,
                summary=summary, rows=rows, auxiliary=auxiliary)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'figures').mkdir(exist_ok=True)
    audit, extracted = {}, {}
    for key in STUDIES:
        root, audit[key] = verify_study(key)
        p = read(root / 'study.json')
        extracted[key] = [extract(root, j) for j in p['jobs']]
        # All arms within the component study see identical actual minibatch sequences.
        for i in (1, 2):
            jobs = [j for j in p['jobs'] if j['instance'] == i]
            assert len({j['input_sha256'] for j in jobs}) == 1
            orders = [read(root / 'jobs' / j['job_id'] / 'batch_orders.json') for j in jobs]
            assert all(o == orders[0] and len(o) == 2400 for o in orders)
        print(key, 'verified', flush=True)
    # Explicit tie and nonzero-only software checks; not scientific fits.
    assert recovery([1,1,1,1], np.arange(4), [0,1])['lower'] == 0
    assert recovery([1,1,1,1], np.arange(4), [0,1])['upper'] == 1
    assert recovery([0,0,0,0], np.arange(4), [0,1])['upper'] == 0
    assert recovery([0,0,0,0], np.arange(4), [0,1], False)['upper'] == 1
    write(OUT / 'trajectories.json', extracted)
    write(OUT / 'findings.json', {key: [{k:v for k,v in j.items() if k not in ('rows','auxiliary')} for j in jobs] for key,jobs in extracted.items()})
    write(OUT / 'provenance.json', dict(status='verified', studies=audit, training_runs_started=0,
                                     scope='Retrospective saved-score diagnostics. No checkpoint or readout selected for deployment.',
                                     analysis_source_sha256=sha(__file__)))
    print(json.dumps(audit), flush=True)


if __name__ == '__main__': main()
