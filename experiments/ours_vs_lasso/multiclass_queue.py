"""Serial GPU fits, one pinned CPU random forest job at a time, with resumable results."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import subprocess
from main_queue import launch
from multiclass_fsb import FIXED, EXTRA, OUT

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    args=p.parse_args()
    assert (OUT/'har.json').exists()
    failures=[]
    def work(ds,stage):
        try:
            launch(f'mc-{ds}-{stage}','multiclass_fsb.py','--stage',stage,'--base',args.base,ds,
                   deps=args.base/'.tmp/fsb-real-20261205/rf-replay-env' if stage=='score' else None)
            return True
        except subprocess.CalledProcessError as e:
            failures.append((ds,stage,e.returncode))
            print('FAILED',ds,stage,e.returncode,flush=True)
            return False
    with ThreadPoolExecutor(max_workers=1) as workers:
        jobs=[]
        for ds in (*FIXED[1:],*EXTRA):
            if (OUT/f'{ds}.json').exists():
                continue
            if (OUT/f'{ds}-selector.npz').exists() or work(ds,'fit'):
                jobs.append(workers.submit(work,ds,'score'))
        for j in jobs:
            j.result()
    if failures:
        raise RuntimeError(failures)
    print('All FSB results archived',flush=True)
