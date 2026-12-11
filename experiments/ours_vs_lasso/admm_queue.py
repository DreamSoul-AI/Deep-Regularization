"""Run one GPU fit and at most one downstream RF batch simultaneously."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CalledProcessError

from main_queue import launch, D
from admm_dynamics import names, OUT, REAL, FACTORS, record, RULES


def run(base):
    D.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    deps = base/'.tmp/fsb-real-20261205/rf-replay-env'
    include = [ds+'-full' for ds in REAL if not ds.endswith('-full')]
    record(OUT/'transfer-plan.json',dict(names=include,criterion='mean inner score at 6000 then first factor',
        ranking='exploratory paired fixed RF, no test-based selection',seeds=[51966,51967,51968],
        candidates=FACTORS,assess=['1024','6000',*RULES],rule_refit='apply separately to each training path'))
    failures = []
    def stage(name,score=False):
        label = ('dy-score-' if score else 'dy-train-')+name
        try:
            launch(label,('score_dynamics.py' if score else 'admm_dynamics.py'),
                   '--base',base,name,deps=deps if score else None)
        except CalledProcessError:
            failures.append(label)
            print('ERROR',label,flush=True)
            return False
        return True
    with ThreadPoolExecutor(max_workers=1) as workers:
        tasks = []
        order = [name for name in REAL if not name.endswith('-full')]+include+[n for n in names() if n not in REAL+include]
        for name in order:
            if not all((OUT/f'{name}-c{f:g}.json').exists() for f in FACTORS):
                if not stage(name):
                    continue
            if name in REAL+include:
                tasks.append(workers.submit(stage,name,True))
        for task in tasks:
            task.result()
    if failures:
        raise RuntimeError(str(failures))
    print('All trajectories complete',flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    run(p.parse_args().base)
