"""All-new, common-input reciprocal swaps with a five-hour outer deadline."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

SOURCE_ROOT = Path(__file__).resolve().parents[2]
for path in (SOURCE_ROOT, SOURCE_ROOT/'src', SOURCE_ROOT/'vendor'):
    sys.path.insert(0, str(path))

import numpy as np
import torch
from deep_regularization.runner import write_json
from experiments.deep_regularization import adaptive_study as base, study as common
from experiments.deep_regularization import xor_bidirectional_worker as worker

STUDY_ID = 'xor_bidirectional_20261121_v1'
PROTOCOL = 'docs/plans/PLAN_20261121_XOR_DIRECT_PROX_V1.md'
ARMS = ('L_native', 'O_native', 'L_affine', 'O_zscore',
        'L_adam', 'O_switch', 'L_delayed', 'O_frequent')
CONTRASTS = (('L_affine', 'L_native', 'scaling_O_to_L'),
             ('O_zscore', 'O_native', 'scaling_L_to_O'),
             ('L_adam', 'L_native', 'optimizer_O_to_L'),
             ('O_switch', 'O_native', 'optimizer_L_to_O'),
             ('L_delayed', 'L_native', 'cadence_O_to_L'),
             ('O_frequent', 'O_native', 'cadence_L_to_O'))
INPUT_HASHES = ('174ed6fd469b8c0b4e003d55b883990ea1dacb87148e3855731b6a795642d84e',
                'acb249f8b3e7a15e5dcc350c502d3bd50be546aece8ca5662cbee0ada7b489fa')


def records():
    return [dict(instance=i, input=f'xor512_i{i}.npz', input_sha256=INPUT_HASHES[i-1],
                 init_seed=11360001+i*10000, sampler_seed=31360001+i*10000)
            for i in (1, 2)]


def jobs_from_records(items):
    jobs = []
    for arm in ARMS:
        for item in items:
            ours = arm.startswith('O_')
            job = dict(job_id=f'xor512_i{item["instance"]}_{arm}', arm=arm,
                instance=item['instance'], method='current' if ours else 'lassonet',
                seed=item['init_seed'], sampler_seed=item['sampler_seed'],
                input=item['input'], input_sha256=item['input_sha256'], origin='new',
                p=512, k=2, n_train=720, epochs=2400, batch_size=72, batch_count=10,
                updates=24000, hidden_dims=[32, 32], study_id=STUDY_ID, protocol_ref=PROTOCOL,
                scaling='affine' if arm in ('O_native', 'O_switch', 'O_frequent', 'L_affine') else 'zscore',
                device='cuda:0' if ours else 'cpu')
            if ours:
                job.update(C=.01, rho=1., lr=.001, switch_epoch=30 if arm=='O_switch' else None,
                           per_batch=arm=='O_frequent')
            else:
                job.update(dense_epochs=30, epochs_per_point=6,
                    lambdas=[3.2768*1.02**j for j in range(395)],
                    optimizer_policy='adam' if arm=='L_adam' else 'adam_then_sgd',
                    prox_interval=10 if arm=='L_delayed' else 1)
            jobs.append(job)
    return jobs


def prepare(root, verification, timing):
    _, proofs = common.validate_verification(verification, 'local')
    if root.exists():
        raise FileExistsError('Never overwrite an existing study')
    timing_record = base.read(timing)
    if timing_record['status']!='passed' or timing_record['estimated_total_seconds_with_reserve'] > 17700:
        raise ValueError('Timing preflight does not fit the work envelope')
    input_root = SOURCE_ROOT/'results/studies/xor_components_20261109_v1/inputs'
    for item in records():
        if common.sha(input_root/item['input'])!=item['input_sha256']:
            raise ValueError('Common input identity differs')
    root.mkdir(parents=True)
    for folder in ('inputs', 'jobs', 'accepted', 'logs', 'figures', 'preflight', 'source_snapshot'):
        (root/folder).mkdir()
    for item in records():
        shutil.copy2(input_root/item['input'], root/'inputs'/item['input'])
    write_json(root/'inputs/manifest.json', dict(study_id=STUDY_ID, datasets=records(),
        input_origin=str(input_root), note='Input arrays only; no old results or checkpoints. New training seeds.'))
    for path in (Path(verification), Path(timing), *proofs.values()):
        shutil.copy2(path, root/'preflight'/path.name)
    sources = list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))
    sources += list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL, SOURCE_ROOT/'pyproject.toml',
                SOURCE_ROOT/'tests/study/test_xor_bidirectional.py']
    for path in sources:
        target = root/'source_snapshot'/path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    import lassonet
    package = Path(lassonet.__file__).parent
    for path in package.rglob('*.py'):
        target = root/'source_snapshot/vendor/lassonet'/path.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    dist = importlib.metadata.distribution('lassonet')
    for member in dist.files or []:
        if member.name.upper().startswith(('LICENSE', 'COPYING')):
            shutil.copy2(dist.locate_file(member), root/'source_snapshot/vendor/lassonet'/member.name)
    protocol = dict(study_id=STUDY_ID, jobs=jobs_from_records(records()), runtime=common.runtime_identity(),
        execution_target='local', budget_seconds=18000, training_deadline_seconds=17700,
        reserve_seconds=300, report_every=1000, reused_evaluations=0,
        authorization='User requested new reciprocal experiments and selected up to 4-5 hours.',
        objective='Recall@2 only; all 16 fits newly trained; one fixed observed input pair')
    write_json(root/'study.json', protocol)
    write_json(root/'freeze.json', dict(files={p.relative_to(root).as_posix():common.sha(p)
                                              for p in root.rglob('*') if p.is_file()}))
    freeze = common.sha(root/'freeze.json')
    write_json(root/'run_status.json', dict(status='prepared', completed_jobs=0, total_jobs=16,
                                           reused_jobs=0, freeze_sha256=freeze))
    return dict(root=str(root), freeze_sha256=freeze, new_jobs=16, reused_jobs=0)


def verify(root, expected):
    if common.sha(root/'freeze.json')!=expected:
        raise ValueError('Freeze differs')
    for name, digest in base.read(root/'freeze.json')['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or common.sha(path)!=digest:
            raise ValueError(f'Frozen file changed: {name}')
    p = base.read(root/'study.json')
    if (p['study_id']!=STUDY_ID or p['jobs']!=jobs_from_records(records())
        or p['budget_seconds']!=18000 or p['training_deadline_seconds']!=17700
        or p['reused_evaluations']!=0):
        raise ValueError('Study design differs')
    return p


def validate_job(root, job):
    d = root/'jobs'/job['job_id']
    c, r = base.read(d/'completion.json'), base.read(d/'result.json')
    if c['job_id']!=job['job_id'] or base.read(d/'worker_config.json')['job']!=job:
        raise ValueError('Job identity differs')
    for name, digest in c['files'].items():
        if common.sha(d/name)!=digest:
            raise ValueError(f'Job artifact changed: {name}')
    if (r['status']!='complete_audited' or r['updates']!=job['updates']
        or r['completed_epochs']!=job['epochs'] or r['origin']!='new'
        or r['input_sha256']!=job['input_sha256']):
        raise ValueError('Incomplete or reused result')
    with np.load(root/'inputs'/job['input'], allow_pickle=False) as a:
        ids, support = a['original_feature_ids'], a['support']
    ours = job['method']=='current'
    epoch_scores = np.load(d/'epoch_scores.npy', allow_pickle=False)
    if epoch_scores.shape!=(job['epochs'], job['p']) or not np.isfinite(epoch_scores).all():
        raise ValueError('Invalid score trajectory')
    if ours:
        if worker.current.audit_run(d, job, replay=False)!=r['audit']:
            raise ValueError('Saved recurrence audit differs')
        history = [json.loads(line) for line in (d/'history.jsonl').read_text().splitlines()]
        np.testing.assert_array_equal(epoch_scores, np.abs(np.asarray([h['g'] for h in history], np.float32)))
        scores = epoch_scores[-1]
        if base.read(d/'package_config.json')!=worker.current.config(root/'inputs'/job['input'], d, job):
            raise ValueError('Resolved current configuration differs')
    else:
        trace = base.read(d/'policy_trace.json')
        if len(trace)!=job['epochs']:
            raise ValueError('Incomplete update trace')
        for epoch, row in enumerate(trace):
            point = (epoch-job['dense_epochs'])//job['epochs_per_point']
            lam = 0. if point < 0 else job['lambdas'][point]
            opt = 'Adam' if epoch<job['dense_epochs'] or job['optimizer_policy']=='adam' else 'SGD'
            interval = job['prox_interval']
            coefficient = sum([.001*lam]*interval)
            if (row['epoch']!=epoch or row['lambda_']!=lam or row['optimizer']!=opt
                or row['optimizer_entries']<=0 or len(row['calls'])!=job['batch_count']//interval):
                raise ValueError('LassoNet update policy differs')
            for step, call in zip(range(interval, job['batch_count']+1, interval), row['calls']):
                if call['step']!=step or call['coefficient']!=coefficient or call['post_violation']>2e-5:
                    raise ValueError('Prox coefficient, timing or feasibility differs')
        removed = np.zeros(job['p'], dtype=int)
        last = np.zeros(job['p'])
        path = [json.loads(line) for line in (d/'path.jsonl').read_text().splitlines()]
        if len(path)!=len(job['lambdas']):
            raise ValueError('Incomplete path')
        for point, row in enumerate(path):
            epoch = job['dense_epochs']+(point+1)*job['epochs_per_point']-1
            norm = epoch_scores[epoch]
            removed[(removed==0)&(norm==0)] = point+1
            if np.any(norm):
                last = norm.copy()
            if (row['point']!=point or row['updates']!=(epoch+1)*job['batch_count']
                or row['lambda_']!=job['lambdas'][point] or row['removed']!=removed.tolist()):
                raise ValueError('Removal history differs')
            np.testing.assert_array_equal(norm, row['norm'])
        scores = np.where(removed==0, len(job['lambdas'])+1, removed)
        if r['censored_features']!=int((removed==0).sum()):
            raise ValueError('Censoring differs')
        np.testing.assert_array_equal(last, r['last_nonempty_scores'])
        if r['last_nonempty_recall']!=worker.shared.evaluate(last, ids, support):
            raise ValueError('Secondary readout differs')
        final = torch.load(d/'final.pt', map_location='cpu', weights_only=False)
        np.testing.assert_array_equal(torch.linalg.vector_norm(final['model']['skip.weight'], dim=0).numpy(), epoch_scores[-1])
    np.testing.assert_array_equal(scores, r['scores'])
    if r['original_feature_ids']!=ids.tolist() or r['evaluation']!=worker.shared.evaluate(scores, ids, support, current=ours):
        raise ValueError('Recovery differs')
    orders = base.read(d/'batch_orders.json')
    if len(orders)!=job['epochs']:
        raise ValueError('Incomplete minibatch record')
    common_ref = root/'jobs'/f'xor512_i{job["instance"]}_L_native'
    if d!=common_ref and orders!=base.read(common_ref/'batch_orders.json'):
        raise ValueError('Minibatches not paired')
    ref = root/'jobs'/f'xor512_i{job["instance"]}_{"O" if ours else "L"}_native'
    if d!=ref:
        if base.read(d/'initialization.json')!=base.read(ref/'initialization.json'):
            raise ValueError('Initialization not paired')
        if ours:
            worker.current.check_initial(torch.load(d/'initial.pt', map_location='cpu', weights_only=False),
                                         torch.load(ref/'initial.pt', map_location='cpu', weights_only=False))
        else:
            left = torch.load(d/'initial.pt', map_location='cpu', weights_only=False)
            right = torch.load(ref/'initial.pt', map_location='cpu', weights_only=False)
            for name in left:
                torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
        if job['arm'] in ('L_adam', 'O_switch'):
            prefix = job.get('dense_epochs', job.get('switch_epoch'))
            np.testing.assert_array_equal(epoch_scores[:prefix], np.load(ref/'epoch_scores.npy')[:prefix])
    return r


def summary(root, p, status):
    rows = []
    for job in p['jobs']:
        receipt = root/'accepted'/f'{job["job_id"]}.json'
        if not receipt.exists():
            continue
        if base.read(receipt)!=dict(job_id=job['job_id'], freeze_sha256=common.sha(root/'freeze.json'),
            completion_sha256=common.sha(root/'jobs'/job['job_id']/'completion.json')):
            raise ValueError('Acceptance differs')
        r = validate_job(root, job)
        rows.append(dict(job_id=job['job_id'], arm=job['arm'], instance=job['instance'], origin='new',
            **r['evaluation'], guard_activations=r['guard_activations'], censored_features=r['censored_features'],
            secondary_readout=r.get('last_nonempty_recall')))
    pairs = []
    for a, b, label in CONTRASTS:
        for i in (1, 2):
            x = next((r for r in rows if (r['arm'], r['instance'])==(a, i)), None)
            y = next((r for r in rows if (r['arm'], r['instance'])==(b, i)), None)
            if x and y:
                pairs.append(dict(contrast=label, instance=i, delta=x['recall_at_k']-y['recall_at_k'],
                    lower=x['recall_at_k_lower']-y['recall_at_k_upper'], upper=x['recall_at_k_upper']-y['recall_at_k_lower']))
    return dict(status=status, new_jobs=len(rows), reused_jobs=0, rows=rows, paired_differences=pairs)


def trajectories(root, p, s):
    rows = []
    for outcome in s['rows']:
        job = next(j for j in p['jobs'] if j['job_id']==outcome['job_id'])
        with np.load(root/'inputs'/job['input'], allow_pickle=False) as a:
            ids, support = a['original_feature_ids'], a['support']
        values = np.load(root/'jobs'/job['job_id']/'epoch_scores.npy', allow_pickle=False)
        for epoch, scores in enumerate(values):
            cutoff = float(np.sort(scores)[-2])
            signals = []
            for feature in sorted(support):
                score = float(scores[np.flatnonzero(ids==feature)[0]])
                signals.append(dict(feature=int(feature), rank_lower=1+int(np.sum(scores>score)),
                    rank_upper=int(np.sum(scores>=score)), score=score,
                    score_over_second=score/cutoff if cutoff>0 else None))
            rows.append(dict(arm=job['arm'], instance=job['instance'], updates=(epoch+1)*job['batch_count'],
                signals=signals, **worker.shared.evaluate(scores, ids, support, current=True)))
    return rows


def report(root, p, status):
    s = summary(root, p, status)
    write_json(root/'summary.json', s)
    lines = ['# XOR512: new bidirectional component comparisons', '',
        f'Status: **{status}**. {len(s["rows"])}/16 new fits; zero reused outcomes.', '',
        'One shared pair of previously observed input datasets, new paired initialization/sampler seeds, '
        '24,000 updates and 1,728,000 training examples per fit. All baselines trained anew. '
        'Primary outcome: Recall@2, with unchanged native readout inside each method family.']
    for family, title in (('L', 'Changing LassoNet toward ours'), ('O', 'Changing ours toward LassoNet')):
        lines += ['', '## '+title, '', '| Arm | Instance 1 [tie bounds] | Instance 2 [tie bounds] | Mean |',
                  '|---|---:|---:|---:|']
        for arm in (a for a in ARMS if a.startswith(family)):
            rr = [next((r for r in s['rows'] if (r['arm'], r['instance'])==(arm, i)), None) for i in (1, 2)]
            vals = [f"{r['recall_at_k']:.0%} [{r['recall_at_k_lower']:.0%},{r['recall_at_k_upper']:.0%}]" if r else 'pending' for r in rr]
            mean = f"{sum(r['recall_at_k'] for r in rr)/2:.0%}" if all(rr) else 'pending'
            lines.append(f'| {arm} | {vals[0]} | {vals[1]} | {mean} |')
        lines += ['', 'Each changed arm is compared with the newly trained native baseline on the same instance. '
                  'A tie interval or a failed native reference can prevent a necessity conclusion.']
    lines += ['', '## Paired component effects', '', '| Contrast | Instance | Delta (pp) | Tie interval (pp) |', '|---|---:|---:|---:|']
    for r in s['paired_differences']:
        lines.append(f"| {r['contrast']} | {r['instance']} | {100*r['delta']:+.0f} | [{100*r['lower']:+.0f},{100*r['upper']:+.0f}] |")
    lines += ['', 'Scaling: train-only z-score versus 2x-1. Optimizer: continuous Adam versus Adam300 then SGD momentum .9. '
        'Cadence: every-update versus every-ten-update regularizer operation. In L_delayed the prox coefficient sums over ten steps; '
        'hierarchy can be violated between joint projections. This is a cadence intervention, not a scalar ADMM transplant.', '',
        'LassoNet uses official 0.0.20 model/prox with the documented zero-norm guard in a fixed-budget loop; '
        '300 dense updates plus 395 lambda points of 60 updates, with no early stopping. Its native group-L1 remains inside LassoNet. '
        'Our arms retain RatioNorm without a standalone L1, C=.01, rho1, lr.001, square inputs and final nonzero |g| readout.', '',
        'LassoNet primary readout is first-removal point; unremoved features tie above removed ones. '
        'Its secondary last-nonempty norm readout is reported separately, never selected after outcomes. '
        'Trajectory norm rankings are diagnostics and are not the primary LassoNet removal readout. '
        'Equal updates/examples are not equal FLOPs or wall time. Two observed datasets do not establish a general law or new defaults.', '',
        '| LassoNet arm | Instance | Secondary Recall@2 [bounds] | Censored features | Guard activations |', '|---|---:|---:|---:|---:|']
    for r in s['rows']:
        if r['secondary_readout'] is not None:
            e = r['secondary_readout']
            lines.append(f"| {r['arm']} | {r['instance']} | {e['recall_at_k']:.0%} [{e['recall_at_k_lower']:.0%},{e['recall_at_k_upper']:.0%}] | {r['censored_features']} | {r['guard_activations']} |")
    if status=='complete':
        t = trajectories(root, p, s)
        write_json(root/'figures/trajectories.json', t)
        plot(root, s, t)
        lines += ['', '![Primary Recall@2](figures/recall.png)',
                  '![True-feature ranks](figures/true_feature_ranks.png)',
                  '![Instantaneous norm Recall@2](figures/norm_recall.png)']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return s


def plot(root, s, t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ('Native', 'Scaling swap', 'Optimizer swap', 'Cadence swap')
    families = (('L_native', 'L_affine', 'L_adam', 'L_delayed'),
                ('O_native', 'O_zscore', 'O_switch', 'O_frequent'))
    colors = ('#333333', '#147d92', '#be6d22', '#7850a0')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, arms, title in zip(axes, families, ('LassoNet toward ours', 'Ours toward LassoNet')):
        for i, marker in ((1, 'o'), (2, 's')):
            rr = [next(r for r in s['rows'] if (r['arm'], r['instance'])==(arm, i)) for arm in arms]
            v = np.array([r['recall_at_k'] for r in rr])*100
            lo = np.array([r['recall_at_k_lower'] for r in rr])*100
            hi = np.array([r['recall_at_k_upper'] for r in rr])*100
            ax.errorbar(np.arange(4)+(i-1.5)*.08, v, yerr=[v-lo, hi-v], fmt=marker,
                        capsize=4, label=f'Instance {i}')
        ax.set(xticks=range(4), xticklabels=labels, ylim=(-5, 105), title=title, ylabel='Primary Recall@2 (%)')
        ax.tick_params(axis='x', rotation=15)
        ax.grid(axis='y', alpha=.2)
        ax.legend()
    fig.suptitle('New runs only · 24,000 updates each · bars show exact-score tie bounds')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(root/'figures'/f'recall.{ext}', dpi=160)
    plt.close(fig)
    for kind, filename in (('rank', 'true_feature_ranks'), ('recall', 'norm_recall')):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
        for row_index, arms in enumerate(families):
            for i in (1, 2):
                ax = axes[row_index, i-1]
                for arm, color, label in zip(arms, colors, labels):
                    rr = [r for r in t if r['arm']==arm and r['instance']==i]
                    x = [r['updates'] for r in rr]
                    if kind=='recall':
                        ax.plot(x, [r['recall_at_k']*100 for r in rr], color=color, label=label)
                    else:
                        for j, style in enumerate(('-', '--')):
                            low = [r['signals'][j]['rank_lower'] for r in rr]
                            high = [r['signals'][j]['rank_upper'] for r in rr]
                            ax.plot(x, low, style, color=color, lw=1, label=f'{label}: feature {rr[0]["signals"][j]["feature"]}')
                            ax.fill_between(x, low, high, color=color, alpha=.08)
                ax.set_title(f'{"LassoNet" if row_index==0 else "Ours"} · instance {i}')
                ax.set_xlabel('Neural updates')
                ax.set_ylabel('True-feature rank' if kind=='rank' else 'Instantaneous norm Recall@2 (%)')
                ax.grid(alpha=.2)
                ax.legend(fontsize=7, ncol=2)
                if kind=='rank':
                    ax.set_yscale('log')
                    ax.set_ylim(550, .9)
                    ax.axhline(2, color='black', lw=.7)
                else:
                    ax.set_ylim(-5, 105)
        fig.suptitle('Norm trajectories are diagnostics; LassoNet primary readout is first removal')
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(root/'figures'/f'{filename}.{ext}', dpi=160)
        plt.close(fig)


def verify_completion(root, expected):
    p = verify(root, expected)
    c = base.read(root/'completion.json')
    if c['completed_jobs']!=16 or c['freeze_sha256']!=expected:
        raise ValueError('Incomplete completion')
    for name, digest in c['files'].items():
        if common.sha(root/name)!=digest:
            raise ValueError(f'Output changed: {name}')
    s = summary(root, p, 'complete')
    if s!=base.read(root/'summary.json') or len(s['rows'])!=16 or len(s['paired_differences'])!=12:
        raise ValueError('Summary coverage differs')
    t = trajectories(root, p, s)
    if len(t)!=38400 or t!=base.read(root/'figures/trajectories.json'):
        raise ValueError('Trajectory report differs')
    return dict(status='verified', new_jobs=16, reused_jobs=0, paired_contrasts=12,
                trajectory_rows=len(t), frozen_files=len(base.read(root/'freeze.json')['files']),
                output_hashes=len(c['files']), freeze_sha256=expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'run', 'worker', 'verify'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--verification', type=Path)
    parser.add_argument('--timing', type=Path)
    parser.add_argument('--freeze')
    parser.add_argument('--job')
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action=='prepare':
        print(json.dumps(prepare(root, args.verification, args.timing)))
    elif args.action=='verify':
        print(json.dumps(verify_completion(root, args.freeze)))
    elif args.action=='run':
        base.run(root, args.freeze, entrypoint=__file__, verifier=verify, reporter=report,
                 completion_verifier=verify_completion, job_validator=validate_job)
    else:
        p = verify(root, args.freeze)
        state = base.read(root/'run_status.json')
        if (not Path(__file__).resolve().is_relative_to(root/'source_snapshot')
            or state['status']!='running' or state['current_job']!=args.job):
            raise RuntimeError('Matching frozen controller required')
        job = next(j for j in p['jobs'] if j['job_id']==args.job)
        worker.run_job(root/'inputs'/job['input'], root/'jobs'/job['job_id'], job, args.deadline)


if __name__=='__main__':
    main()
