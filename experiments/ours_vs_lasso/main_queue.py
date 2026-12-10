"""Single GPU queue with score-based restarts and a separate, pinned RF environment."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

P = Path(__file__).resolve().parent
D = Path('.tmp/binary-main')
OLD = Path('docs/ours-vs-lasso/real-benchmark')
ROOT = OLD.parent/'binary-main'
HIGGS = OLD.parent/'neurips23-higgs'
NAMES = ('arcene', 'madelon', 'dexter', 'dorothea', 'gisette')


def launch(label, script, *args, deps=None):
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONUTF8='1')
    if deps:
        env['PYTHONPATH'] = str(Path(deps).resolve())
    cmd = [sys.executable, '-u', str(P/script), *map(str, args)]
    print(time.strftime('%H:%M:%S'), label, flush=True)
    with (D/(label+'.log')).open('a', encoding='utf8') as out:
        out.write(json.dumps(cmd)+'\n')
        out.flush()
        rc = subprocess.call(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
    with (D/'queue.jsonl').open('a', encoding='utf8') as f:
        f.write(json.dumps(dict(label=label, args=cmd, exit=rc, time=time.time()))+'\n')
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def replay(base, tuned=False):
    archive = base/'Feature-Selection-Benchmark'
    cache = base/'.tmp/fsb-real-20261205'
    pinned = cache/'rf-replay-env'
    target = D/('refit' if tuned else 'full')
    target.mkdir(exist_ok=True)
    missing = []
    for ds in NAMES:
        for method in ('flow', 'flex'):
            name = f'{ds}-{method}'
            source = OLD/'full'/'evidence'
            if not (source/(name+'.npz')).exists():
                source = D/'new'
            if tuned and ds != 'dorothea' and method == 'flow':
                cfg = json.loads((D/f'{ds}-choice.json').read_bytes())
                if cfg['factor'] != 1.:
                    source = D/'tuned'
            if not (source/(name+'.npz')).exists():
                missing.append(name)
                continue
            if source == OLD/'full'/'evidence' or (tuned and source == D/'new'):
                if tuned and source == D/'new':
                    source = D/'full'
                for s in ['.json','.npz','-pred.npz']:
                    shutil.copy2(source/(name+s), target/(name+s))
                continue
            dst = target/(name+'.npz')
            if (target/(name+'.json')).exists():
                assert dst.read_bytes() == (source/dst.name).read_bytes()
                continue
            shutil.copy2(source/dst.name, dst)
            rc = launch('replay-'+target.name+'-'+name, 'real_benchmark.py',
                        '--data', cache if ds=='dorothea' else base/'data',
                        '--archive', archive/'results/external-data', '--cache', cache, '--out', target,
                        '--dataset', ds, '--method', method, '--profile', 'full', deps=pinned)
            if rc:
                missing.append(name)
    if not missing:
        rc = launch('table2-'+target.name, 'report_real_benchmark.py', '--benchmark', archive,
                    '--run', target, '--profile', 'full', '--out', ROOT/target.name, deps=pinned)
        assert not rc
    else:
        raise FileNotFoundError(f'Missing scores: {missing}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--jobs', nargs='+', required=True,
                        choices=['full','real','refit','synthetic','flex','higgs-flex','AM','downstream'])
    args = parser.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    for job in args.jobs:
        if job in ['full','refit']:
            replay(args.base, job=='refit')
        elif job in ['real','synthetic','flex']:
            launch(job, 'main_selection.py', job, '--base', args.base)
        elif job == 'higgs-flex':
            for i, p in enumerate([50,75],4):
                out = HIGGS/'flex'/f'corrupted_feats-{p}-native.json'
                if not out.exists():
                    launch(f'higgs-flex-{i}', 'higgs_lassoflexnet.py', '--phase', 'fit', '--cases', i)
        elif job == 'AM':
            launch('higgs-am','main_higgs.py','--methods','AM','--device','cuda')
        elif job == 'downstream':
            for name in ['all','flow','flex','univariate','lasso','rf','xgb','1L','AGL','DeepLasso','LassoNet','AM']:
                launch('higgs-mlp-'+name, 'main_higgs.py', '--methods', name, '--evaluate',
                       deps='.tmp/higgs-hpo/deps')


if __name__ == '__main__':
    main()
