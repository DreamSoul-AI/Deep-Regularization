"""Read-only diagnosis of new-run rankings; never train or rewrite study files."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / 'results/studies/xor_bidirectional_20261121_v1'
SNAP = STUDY / 'source_snapshot'
for path in (SNAP, SNAP / 'src', SNAP / 'vendor'):
    sys.path.insert(0, str(path))
from experiments.deep_regularization.xor_components_worker import evaluate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranks(scores, columns):
    return [[1 + int(np.sum(scores > scores[j])), int(np.sum(scores >= scores[j]))]
            for j in columns]


def main():
    sources = {}
    def record(path):
        sources[path.relative_to(ROOT).as_posix()] = sha(path)
        return path
    assert sha(STUDY / 'freeze.json') == 'b9db4dea2f7f223000e5660a0fe43eb5e647f953865d7a0b344f11ed9c6c46c2'
    summary = json.loads(record(STUDY / 'summary.json').read_text())
    record(STUDY / 'freeze.json')
    record(STUDY / 'completion.json')
    rows = []
    for entry in summary['rows']:
        folder = STUDY / 'jobs' / entry['job_id']
        with np.load(record(STUDY / 'inputs' / f"xor512_i{entry['instance']}.npz")) as a:
            ids, support = a['original_feature_ids'], a['support']
        columns = [int(np.flatnonzero(ids == j)[0]) for j in sorted(support)]
        scores = np.load(record(folder / 'epoch_scores.npy'))
        result = json.loads(record(folder / 'result.json').read_text())
        ev = [evaluate(x, ids, support, current=True) for x in scores]
        first_full = next((10*(i+1) for i,e in enumerate(ev) if e['recall_at_k_lower']==1), None)
        row = dict(arm=entry['arm'], instance=entry['instance'],
                   true_features=list(map(int, sorted(support))),
                   first_unambiguous_full_norm_recall_update=first_full,
                   epochs_with_positive_norm_recall=sum(e['recall_at_k']>0 for e in ev),
                   epochs_with_unambiguous_full_norm_recall=sum(e['recall_at_k_lower']==1 for e in ev),
                   final_norm_true_ranks=ranks(scores[-1], columns),
                   final_primary_true_ranks=ranks(np.asarray(result['scores']), columns),
                   primary_recall=entry['recall_at_k'],
                   primary_tie_bounds=[entry['recall_at_k_lower'], entry['recall_at_k_upper']])
        if entry['arm'].startswith('L'):
            path = [json.loads(line) for line in record(folder / 'path.jsonl').read_text().splitlines()]
            pn = np.asarray([x['norm'] for x in path])
            events = []
            for feature, col in zip(sorted(support), columns):
                zero = int(np.flatnonzero(pn[:, col] == 0)[0])
                reentry = next((j for j in range(zero+1,len(path)) if pn[j,col]>0), None)
                event = dict(feature=int(feature), first_zero_point=path[zero]['point'],
                             first_zero_updates=path[zero]['updates'],
                             first_zero_lambda=path[zero]['lambda_'],
                             first_reentry_point=None if reentry is None else path[reentry]['point'],
                             first_reentry_updates=None if reentry is None else path[reentry]['updates'])
                events.append(event)
            nz = np.flatnonzero((pn>0).any(axis=1))
            last = int(nz[-1])
            assert np.array_equal(pn[last], np.asarray(result['last_nonempty_scores']))
            row.update(path_events=events, secondary=entry['secondary_readout'],
                       last_nonempty_updates=path[last]['updates'],
                       last_nonempty_positive_features=list(map(int, ids[pn[last]>0])),
                       last_nonempty_norm_true_ranks=ranks(pn[last], columns),
                       last_nonempty_positive_only_evaluation=evaluate(pn[last],ids,support,current=True))
        rows.append(row)
    output = dict(study=STUDY.relative_to(ROOT).as_posix(),
                  note='Post-completion diagnosis only; frozen primary and secondary metrics are unchanged. Epoch norm readout uses nonzero-only selection.',
                  rows=rows, source_sha256=sources)
    for relative, digest in sources.items():
        assert sha(ROOT / relative) == digest
    target = Path(__file__).with_name('audit.json')
    target.write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
