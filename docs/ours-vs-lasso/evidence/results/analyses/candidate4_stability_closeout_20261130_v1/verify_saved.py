"""Independently replay the completed frozen study; never launch training."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
STUDY=ROOT/'results/studies/candidate4_stability_20261130_v1'
OUTPUT=Path(__file__).with_name('verification.json')
FREEZE='36bcecb03a5d9276f1ded8956ef15da805d49981c7617101ad3bc1abbb008d97'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def main():
    state=read(STUDY/'run_status.json')
    supervisor=read(STUDY/'budget_supervisor.json')
    if state['status']!='complete' or supervisor.get('exit_code')!=0:
        raise ValueError('Completed study and successful supervisor required')
    if OUTPUT.exists():
        raise FileExistsError('Preserve the completed independent verification')
    remaining=state['started_wall']+7200-time.time()-60
    if remaining<=0:
        raise TimeoutError('Original execution deadline applies to this audit too')
    entry=STUDY/'source_snapshot/experiments/deep_regularization/candidate4_stability_study.py'
    done=subprocess.run([sys.executable,'-B',str(entry),'verify','--root',str(STUDY),'--freeze',FREEZE],
        env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},cwd=ROOT,
        capture_output=True,text=True,check=True,timeout=min(600,remaining))
    verification=json.loads(done.stdout)
    summary=read(STUDY/'summary.json')
    new=[r for r in summary['rows'] if r['arm']=='admm_l1_no_momentum']
    assert len(new)==2 and all(r['updates']==24000 for r in new)
    assert len(summary['rows'])==6 and summary['pqi_started'] is False
    verification.update(freeze_sha256=FREEZE,frozen_files=len(read(STUDY/'freeze.json')['files']),
        unchanged_parent_files=len(read(STUDY/'parent_inventory.json')['files']),
        independent_update_replays=sum(r['audit']['independent_update_replays'] for r in new),
        new_training_fits=2,reused_control_fits=4,new_lassoflexnet_fits=0,
        guard_activations=sum(r['guard_activations'] for r in new),
        elapsed_from_original_launch_seconds=time.time()-state['started_wall'],
        primary=[dict(instance=r['instance'],**r['evaluation']) for r in new],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    OUTPUT.write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(verification,indent=2))

if __name__=='__main__':
    main()
