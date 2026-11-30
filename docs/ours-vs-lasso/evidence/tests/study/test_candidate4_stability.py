"""Stability regressions on deterministic tensors and random-label fixtures."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
from experiments.deep_regularization import candidate4_stability_study as s
from experiments.deep_regularization import candidate4_stable_worker as w
from experiments.deep_regularization import candidate4_worker as old
from experiments.deep_regularization.round2_data import make_arrays


def test_frozen_followup_only_removes_regularized_momentum():
    original=[j for j in s.base.jobs() if j["arm"]=="admm_l1"]
    assert len(s.jobs())==2
    ignored={"arm","job_id","study_id","protocol_ref","regularized_momentum"}
    for a,b in zip(s.jobs(),original):
        assert {k:v for k,v in a.items() if k not in ignored}=={k:v for k,v in b.items() if k not in ignored}
        assert a["regularized_momentum"]==0 and a["updates"]==24000


@pytest.mark.parametrize("momentum",[0.,.9])
def test_actual_sgd_copy_recurrence_exposes_and_repairs_local_instability(momentum):
    torch.set_num_threads(1)
    b=torch.nn.Parameter(torch.tensor([[1e-6]],dtype=torch.float64))
    a=torch.nn.Parameter(torch.zeros(1,1,dtype=torch.float64))
    state=w.initialize_copies(b,a); state["z"].zero_()
    opt=torch.optim.SGD([b,a],lr=.001,momentum=momentum,foreach=False)
    vector=np.asarray([1e-6,0.,0.]); matrix=s.stability_matrix(momentum)
    for _ in range(50):
        before=b.detach().clone()
        opt.zero_grad(); w.augmented_penalty(b,a,state,1/(3*.001)).backward(); opt.step()
        state,_=w.split_update(b.detach(),a.detach(),state,1000.,"l1")
        assert state["z"].count_nonzero()==0
        vector=matrix@vector
        np.testing.assert_allclose([b.item(),(b-before).item(),state["uz"].item()],vector,rtol=1e-11,atol=1e-16)
    radius=max(abs(np.linalg.eigvals(matrix)))
    if momentum==0:
        assert radius==pytest.approx(np.sqrt(2/3))
        assert np.linalg.norm(vector)<1e-8
    else:
        assert radius==pytest.approx(1.2153891210218701)
        assert np.linalg.norm(vector)>1e-3


def test_zero_momentum_primal_step_descends_all_three_fixed_quadratics():
    torch.manual_seed(912)
    b=torch.nn.Parameter(torch.randn(2,8,dtype=torch.float64))
    a=torch.nn.Parameter(torch.randn(5,8,dtype=torch.float64))
    state={k:torch.randn_like(v) for k,v in w.initialize_copies(b,a).items()}
    rho=1/(3*.001)
    before=w.augmented_penalty(b,a,state,rho)
    before.backward()
    grad2=float(b.grad.square().sum()+a.grad.square().sum())
    torch.optim.SGD([b,a],lr=.001,momentum=0,foreach=False).step()
    after=w.augmented_penalty(b,a,state,rho)
    assert float(after)<=float(before)-.001*(1-.001*2*rho/2)*grad2+1e-9


def fixture(root):
    rng=np.random.RandomState(301130)
    arrays=make_arrays(rng.rand(100,8),rng.randint(0,2,100),stage="skip",
                       split_seed=91202,validation_seed=91203,permutation_seed=91204)
    path=root/"input.npz"; np.savez_compressed(path,**arrays)
    j=dict(s.jobs()[0],p=8,n_train=72,epochs=6,updates=36,batch_size=12,batch_count=6,
           dense_epochs=2,epochs_per_point=2,lambdas=[.03,.06],hidden_dims=[4,4],
           input=path.name,input_sha256=s.common.sha(path))
    return path,j


def test_new_worker_old_policy_matches_original_and_prefix_is_unchanged(tmp_path):
    path,j=fixture(tmp_path)
    control=old.run_job(path,tmp_path/"old",j,time.time()+90)
    compatible=dict(j,regularized_momentum=.9)
    w.run_job(path,tmp_path/"compatible",compatible,time.time()+90)
    for name in ("initial.pt","warm_start.pt","final.pt"):
        s.base.assert_tree_equal(torch.load(tmp_path/"old"/name,weights_only=False),
                                torch.load(tmp_path/"compatible"/name,weights_only=False))
    fixed=w.run_job(path,tmp_path/"fixed",j,time.time()+90)
    assert fixed["audit"]["independent_update_replays"]==24
    for name in ("initial.pt","warm_start.pt"):
        s.base.assert_tree_equal(torch.load(tmp_path/"old"/name,weights_only=False),
                                torch.load(tmp_path/"fixed"/name,weights_only=False))
    final=torch.load(tmp_path/"fixed/final.pt",weights_only=False)
    assert final["optimizer"]["param_groups"][0]["momentum"]==0
    final["optimizer"]["param_groups"][0]["momentum"]=.9
    torch.save(final,tmp_path/"fixed/final.pt")
    with pytest.raises(ValueError,match="optimizer"):
        w.audit_run(tmp_path/"fixed",j,path)


def test_separate_process_followup_validates_against_both_preserved_controls(tmp_path):
    path,j=fixture(tmp_path)
    parent=tmp_path/"parent"; (parent/"jobs").mkdir(parents=True)
    (tmp_path/"inputs").mkdir(); (tmp_path/"jobs").mkdir()
    import shutil
    shutil.copy2(path,tmp_path/"inputs"/path.name)
    # The suite may already have initialized CUDA. Production CPU controls were
    # saved in fresh workers; reproduce that process boundary for every arm,
    # without dropping CUDA RNG fields or weakening exact state equality.
    if torch.cuda.is_available():
        torch.cuda.init()
    (parent/"inputs").mkdir()
    shutil.copy2(path,parent/"inputs"/path.name)
    old_jobs=[dict(j,arm=arm,job_id=f"xor512_i1_{arm}") for arm in ("native","admm_l1")]
    s.write_json(parent/"study.json",dict(jobs=old_jobs))
    for old_job in old_jobs:
        done=subprocess.run([sys.executable,"-B",str(Path(s.base.__file__)),"worker","--root",str(parent),
            "--job",old_job["job_id"],"--deadline",str(time.time()+90)],cwd=s.SOURCE_ROOT,
            env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"},capture_output=True,text=True,timeout=90)
        assert done.returncode==0,done.stdout+done.stderr
    s.write_json(tmp_path/"parent_inventory.json",dict(root=str(parent)))
    s.write_json(tmp_path/"study.json",dict(jobs=[j]))
    done=subprocess.run([sys.executable,"-B",str(Path(s.__file__)),"worker","--root",str(tmp_path),
        "--job",j["job_id"],"--deadline",str(time.time()+90)],cwd=s.SOURCE_ROOT,
        env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"},capture_output=True,text=True,timeout=90)
    assert done.returncode==0,done.stdout+done.stderr
    assert s.validate_job(tmp_path,j)["updates"]==36
