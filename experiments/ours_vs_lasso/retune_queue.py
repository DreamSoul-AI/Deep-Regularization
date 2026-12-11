"""One training process at a time, concurrent with one CPU validation worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CalledProcessError

from main_queue import D, launch, ROOT

NAMES = ('madelon','gisette','arcene','dexter','dorothea')


def run(base, skip_synthetic=False):
    D.mkdir(parents=True,exist_ok=True)
    rf = base/'.tmp/fsb-real-20261205/rf-replay-env'
    hpo = Path('.tmp/higgs-hpo/deps')
    real = ROOT/'retune/real'
    failed = []

    def job(label,script,*args,deps=None):
        try:
            launch('retune-'+label,script,*args,deps=deps)
        except CalledProcessError:
            print('FAILED',label,flush=True)
            failed.append(label)
            return False
        return True

    def stage(name,part):
        flag = dict(search='dev0.npz',cv='lock.json',refit='final.npz',test='test.json')
        if (real/f'{name}-{flag[part]}').exists() and part!='search':
            return True
        return job(name+'-'+part,'retune_real.py','--base',base,part,name,
                   deps=rf if part in ('cv','test') else None)

    if not skip_synthetic:
        job('synthetic','retune_synthetic.py','--base',base)
    with ThreadPoolExecutor(max_workers=1) as pool:
        validation = {}
        for name in NAMES:
            if stage(name,'search'):
                validation[name] = pool.submit(stage,name,'cv')
        selected = []
        for i in range(6):
            if job(f'higgs-{i}-search','retune_higgs.py','search','--cases',i,deps=hpo):
                selected.append(i)
        tests = []
        for name,future in validation.items():
            if future.result() and stage(name,'refit'):
                tests.append(pool.submit(stage,name,'test'))
        for i in selected:
            job(f'higgs-{i}-test','retune_higgs.py','test','--cases',i,deps=hpo)
        for item in tests:
            item.result()
    if failed:
        raise RuntimeError(f'Incomplete jobs: {failed}')
    print('Queue complete.',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',required=True,type=Path)
    p.add_argument('--skip-synthetic',action='store_true')
    args = p.parse_args()
    run(args.base,args.skip_synthetic)
