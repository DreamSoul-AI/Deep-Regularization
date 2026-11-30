"""Remove local-square channels only; reuse the canonical numerical update."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from deep_regularization.models import build_initialized_model
from deep_regularization.training.admm import ADMMRatioNorm
from deep_regularization.runner import configure_runtime, write_json
from deep_regularization.readouts import abs_effective_gate
from experiments.deep_regularization.current_method import _resolved_config
from experiments.deep_regularization.adaptive_worker import audit_run
from experiments.deep_regularization.xor_components_worker import preprocess, order_for_epoch, digest, evaluate


def config(path, output, job):
    values = {k:job[k] for k in ('C','rho','lr','seed','device','epochs','batch_size','hidden_dims','job_id','study_id','protocol_ref')}
    cfg = _resolved_config(path, output, values).to_dict()
    cfg['model']['params']['input_mode'] = 'raw'
    cfg['evaluation']['metrics'] = ['recall_at_k']
    return cfg


def check_initial(raw, square, x):
    """Check shared parameters exactly, and effective gates/logits within float32 rounding."""
    a, b = raw['model']['state_dict'], square['model']['state_dict']
    if set(a) != set(b):
        raise ValueError('Shared parameter names differ')
    for name in a:
        if a[name].ndim == 2 and b[name].ndim == 3:
            torch.testing.assert_close(a[name], b[name][..., 0], rtol=0, atol=0)
            if torch.count_nonzero(b[name][..., 1]):
                raise ValueError('Square channels are not initially zero')
        else:
            torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    # Rebuilding these diagnostic models resets RNG. Each training epoch has
    # its independently frozen sampler seed; no diagnostic model is trained.
    models=[]
    for snap in (raw, square):
        model,_ = build_initialized_model(snap['model']['spec'], x.shape[1], device='cpu')
        model.load_state_dict(snap['model']['state_dict'])
        models.append(model)
    with torch.no_grad():
        r=models[0](x); s=models[1](torch.stack((x,x*x),dim=2))
    torch.testing.assert_close(r,s,rtol=1e-5,atol=1e-6)
    # ADMM's initial z equals the effective gate in both representations.
    az=raw['algorithm_state']['payload']['z'];bz=square['algorithm_state']['payload']['z']
    torch.testing.assert_close(az,bz,rtol=1e-6,atol=1e-7)
    return dict(shared_parameters_exact=True, square_channels_initially_zero=True,
                max_logit_difference=float((r-s).abs().max()),logit_rtol=1e-5,logit_atol=1e-6,
                max_initial_gate_difference=float((az-bz).abs().max()))


def run_job(path, output, job, deadline, reference):
    output,reference=Path(output),Path(reference)
    output.mkdir(parents=True,exist_ok=False)
    start=time.time();epoch=-1;algorithm=None
    def status(state,**extra):
        return dict(status=state,pid=os.getpid(),job_id=job['job_id'],completed_epochs=epoch+1,
                    elapsed_seconds=time.time()-start,**extra)
    try:
        configure_runtime(dict(device=job['device'],profile='cpu_reference_v1' if job['device']=='cpu' else 'cuda_reference_v1'))
        x,y,ids,support,scale=preprocess(path,'affine',False)
        if len(y)!=job['n_train'] or len(ids)!=job['p']:
            raise ValueError('Input dimensions differ')
        cfg=config(path,output,job)
        model,init=build_initialized_model(cfg['model'],len(ids),device=job['device'])
        algorithm=ADMMRatioNorm(model,cfg['algorithm'],cfg['training'])
        initial=algorithm.snapshot()
        pairing=check_initial(initial,torch.load(reference/'initial.pt',map_location='cpu',weights_only=False),x)
        write_json(output/'worker_config.json',dict(job=job,preprocessing=scale))
        write_json(output/'package_config.json',cfg)
        write_json(output/'initialization.json',init)
        write_json(output/'initial_pairing.json',pairing)
        torch.save(initial,output/'initial.pt')
        expected_orders=json.loads((reference/'batch_orders.json').read_text())
        if len(expected_orders)!=job['epochs']:raise ValueError('Reference epoch coverage differs')
        rows=[];orders=[]
        for epoch in range(job['epochs']):
            if time.time()>=deadline:raise TimeoutError('Frozen training deadline reached')
            seed=job['sampler_seed']+epoch
            order,after=order_for_epoch(len(y),job['batch_size'],seed)
            order_hash=digest(order)
            if order_hash!=expected_orders[epoch]:raise ValueError('Paired minibatch order differs')
            torch.manual_seed(seed)
            row=algorithm.run_epoch(x,y);row['center']=row['prox']['center'];rows.append(row)
            with (output/'history.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row,allow_nan=False)+'\n')
            if digest(torch.get_rng_state())!=after:raise ValueError('Unexpected CPU randomness')
            orders.append(order_hash)
            write_json(output/'run_status.json',status('running'))
        final=algorithm.snapshot();torch.save(final,output/'final.pt')
        audit=audit_run(initial,final,rows,cfg,{**job,'multiplier':0})
        scores=abs_effective_gate(model,tuple(map(int,ids))).values
        write_json(output/'batch_orders.json',orders)
        result=status('complete_audited',input_sha256=job['input_sha256'],scores=np.asarray(scores).tolist(),
                      original_feature_ids=ids.tolist(),updates=job['updates'],audit=audit,
                      readout='final_abs_effective_gate',evaluation=evaluate(scores,ids,support,current=True))
        write_json(output/'result.json',result)
        write_json(output/'completion.json',dict(job_id=job['job_id'],files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in output.iterdir() if p.is_file() and p.name!='run_status.json'}))
        write_json(output/'run_status.json',result)
        return result
    except BaseException as error:
        write_json(output/'run_status.json',status('failed',error=str(error),automatic_retry=False))
        (output/'failure_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        if algorithm is not None:torch.save(algorithm.snapshot(),output/'failure_state.pt')
        raise
