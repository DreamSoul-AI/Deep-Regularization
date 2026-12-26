"""512-D paired GPU study. Default prepares data; --execute requires a real reservation."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch  # Native runtime before numpy.
import numpy as np
from torch import nn

from studies.feature_ranking import admm_lr_flow_core as core
from studies.feature_ranking import compare_discrete_label_gpu as shared
from .bootstrap_xy_cpu import RetainedX
from studies.feature_ranking.check_flow_fisher_init import flow_penalties
from studies.feature_ranking.ranking_seed_sweep import generate_cases
from studies.feature_ranking.prepare_discrete_label_comparison import fingerprint
from src.deep_regularization.discrete_label_flow import CategoricalLabelEndpoint

ARMS = ('original', 'real_control', 'bootstrap')
OWNER = 'deep-regularization-study'
BATCH = 'deep-xy-ranking512-20261224-v7'
STEPS, ROUNDS, X_STEPS, POOL = 6000, 3, 500, 512
SOURCE_FILES = [Path(__file__), Path(core.__file__), Path(shared.__file__),
                Path('deprecated/semi_supervised_learning/bootstrap_xy_cpu.py'),
                Path('studies/feature_ranking/check_flow_fisher_init.py'),
                Path('studies/feature_ranking/ranking_seed_sweep.py'),
                Path('src/deep_regularization/feature_selection.py'),
                Path('src/deep_regularization/feature_scores.py'),
                Path('src/deep_regularization/feature_selection_data.py'),
                Path('src/deep_regularization/discrete_label_flow.py')]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, data):
    path = Path(path)
    # Telemetry is not a commit record. In-place writing avoids Windows delete-sharing
    # conflicts when a monitor reads the current status; immutable results remain atomic.
    telemetry = {'waiting.json', 'readiness.json', 'device.json', 'lease.json',
                 'reservation.json', 'exit.json', 'failure.json'}
    if path.name in telemetry:
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                with path.open('w', encoding='utf-8') as stream:
                    json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.flush(); os.fsync(stream.fileno())
                return
            except PermissionError:
                if attempt == 3:raise
                time.sleep(.1*(attempt+1))
    if path.exists():
        if read(path) == data:return
        raise FileExistsError(f'Immutable result already exists: {path}')
    shared.write_json(path, data)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parameter_hash(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_state(path, data):
    tmp = path.with_suffix('.partial')
    torch.save(data, tmp); tmp.replace(path)


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {str(p): file_hash(p) for p in SOURCE_FILES}
    contract = dict(version=1, dimension=512, tasks=['ring', 'xor'], seeds=[0, 1, 2],
                    folds=list(range(6)), arms=ARMS, x_warmup=1500, y_warmup=3000,
                    y_steps=STEPS, rounds=ROUNDS, x_steps_per_round=X_STEPS,
                    pool=POOL, sample_steps=32, aux_weight=.25, batch=256,
                    rho=core.RHO, prox_interval=32, sources=sources,
                    selection='final real inner validation per arm', score='A*abs(g)',
                    extra_observed_x=0, seed0_source=str(args.cases.resolve()))
    contract = json.loads(json.dumps(contract))
    path = args.output/'contract.json'
    if path.exists():
        assert read(path) == contract, 'Contract/source changed: use a new output'
    else:
        write(path, contract)
    cells = []
    folder = args.output/'cases'; folder.mkdir(exist_ok=True)
    for seed in range(3):
        for task in ('ring', 'xor'):
            if seed == 0:
                data = []
                for fold in range(6):
                    with np.load(args.cases/f'{task}-fold{fold}.npz', allow_pickle=False) as item:
                        data.append({k: item[k].copy() for k in item.files})
            else:
                data = list(generate_cases(seed, task, 512))
            for fold, item in enumerate(data):
                name = f'{task}-seed{seed}-fold{fold}'
                dest = folder/(name+'.npz')
                if dest.exists():
                    with np.load(dest, allow_pickle=False) as old:
                        assert all(np.array_equal(old[k], v) for k, v in item.items())
                else:
                    np.savez_compressed(dest, **item)
                order = np.random.default_rng(15).permutation(item['train'])
                fit, valid, test = order[128:], order[:128], item['test']
                assert not set(fit)&set(valid) and not set(fit)&set(test) and not set(valid)&set(test)
                cells.append(dict(name=name, task=task, seed=seed, fold=fold, path=str(dest),
                                  sha256=file_hash(dest), fit=fit.tolist(), valid=valid.tolist(),
                                  rows=[len(fit), len(valid), len(test)],
                                  x=fingerprint(item['x']), y=fingerprint(item['y']),
                                  permutation=fingerprint(item['permutation'])))
    write(args.output/'cells.json', cells)
    write(args.output/'readiness.json', dict(status='prepared', cells=36, candidates=324,
                                            extra_observed_x=0, training_started=False,
                                            needs='reserved local GPU and CUDA conformance'))
    return contract, cells


def ledger(args, *command, queue_ok=False):
    result = subprocess.run([sys.executable, '-I', '-B', '.workspace/算力/agent-task-manager.pyz',
                             '--workspace', '.', *command], cwd=args.workspace, capture_output=True)
    text = result.stdout.decode('utf-8-sig')
    value = json.loads(text) if text.strip() else {}
    if result.returncode:
        if queue_ok and value.get('decision') == 'queue':
            return value
        raise RuntimeError(f'Compute coordination refused: {value}')
    return value


def wait_for_resource(args, contract):
    """One bounded-purpose local worker, not a timer/service; does not own the pool while waiting."""
    import shutil
    import ctypes
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)]+[
            (name, ctypes.c_ulonglong) for name in ('total', 'available', 'page_total', 'page_available',
                                                   'virtual_total', 'virtual_available', 'extended')]
    stable = 0
    while True:
        if (args.output/'STOP').exists():
            raise RuntimeError('Stopped by project STOP marker before GPU allocation')
        for source, expected in contract['sources'].items():
            assert file_hash(source) == expected, 'Source changed while queued; use a new contract'
        data = ledger(args, 'ledger', 'status')
        active = data.get('active', [])
        if any(r['batch'] == BATCH for r in active):
            raise RuntimeError('This batch already has a registration; do not duplicate it')
        decision = dict(status='waiting_for_GPU', pid=os.getpid(), active_batches=[r['batch'] for r in active])
        if not active:
            query = subprocess.run(['nvidia-smi', '--query-gpu=memory.free,utilization.gpu',
                                     '--format=csv,noheader,nounits'], capture_output=True, check=True)
            rows = query.stdout.decode().strip().splitlines()
            assert len(rows)==1, 'Only the originally approved local single GPU is supported'
            free, utilization = [float(v.strip()) for v in rows[0].split(',')]
            disk_free = shutil.disk_usage(args.output).free
            memory = MemoryStatus(); memory.length = ctypes.sizeof(memory)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
                raise OSError('Cannot verify available physical RAM')
            stable = stable+1 if (free>=14000 and utilization<=10 and disk_free>=40*2**30
                                  and memory.available>=8*2**30) else 0
            decision.update(free_MiB=free, utilization=utilization, stable_checks=stable,
                            disk_free_GiB=disk_free/2**30, ram_free_GiB=memory.available/2**30)
            if stable >= 3:
                reserved = ledger(args, 'ledger', 'reserve', '--pool', 'local', '--batch', BATCH,
                                  '--owner', OWNER, '--note', 'User-authorized 512D XY paired ranking; single worker',
                                  queue_ok=True)
                if reserved.get('decision') == 'reserved':
                    write(args.output/'reservation.json', reserved)
                    return
                stable=0
        else:
            stable=0
        write(args.output/'waiting.json', decision)
        print(json.dumps(decision), flush=True)
        time.sleep(8 if not active else 20)


def require_reservation(args):
    data = ledger(args, 'ledger', 'status')
    matches = [r for r in data.get('active', []) if r['batch'] == BATCH and r['owner'] == OWNER]
    if len(matches) != 1 or matches[0]['state'] != 'reserved':
        raise RuntimeError('This batch needs an exclusive reserved GPU pool; no CUDA initialized')
    info = ledger(args, 'inspect', '--pid', str(os.getpid()))
    key = info['process']['key']
    assert key.startswith(f'pid:{os.getpid()}@')
    receipt = ledger(args, 'ledger', 'start', '--batch', BATCH, '--owner', OWNER, '--job', key)
    value = dict(job=key, start=receipt, inspect=info)
    write(args.output/f'lease-{os.getpid()}.json', value)
    write(args.output/'lease.json', value)
    return key


def graph_updates(backward, optimizer, steps, after):
    stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            loss = backward(0)
    torch.cuda.current_stream().wait_stream(stream)
    index = torch.zeros(1, device='cuda', dtype=torch.long)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = backward(index)
    for step in range(steps):
        index.fill_(step); graph.replay(); optimizer.step(); after(step+1)
    torch.cuda.synchronize()
    value = float(loss.detach())
    if not np.isfinite(value):
        raise FloatingPointError('Non-finite GPU objective')
    return value


def train_y(model, optimizer, paths, x, z, u, c, offset, pool=None):
    rows, times, target, epsilon, state, mask = [v[offset:offset+2000] for v in paths]
    spatial = shared.spatial(x); temporal = core.temporal_basis(times)
    if pool is not None:
        sx, sy = pool
        auxiliary = shared.draw_paths(sy, 2000, x.shape[1], 193+offset//2000, 0.)
        ar, at, ay, ae, ast, am = auxiliary
        asp, atm = shared.spatial(sx), core.temporal_basis(at)
    def backward(index):
        ids = rows[index].reshape(256)
        t = times[index].reshape(256, 1)
        basis = (spatial[ids, ..., None]*temporal[index].reshape(256, 1, 1, 4)).flatten(-2)
        loss = shared.endpoint_loss(model, 'discrete_posterior_ce', basis, t,
                                    target[index].reshape(256), epsilon[index].reshape(256, 1),
                                    state[index].reshape(256), mask[index].reshape(512))
        if pool is not None:
            ids = ar[index].reshape(256)
            ab = (asp[ids, ..., None]*atm[index].reshape(256, 1, 1, 4)).flatten(-2)
            loss = loss+.25*shared.endpoint_loss(model, 'discrete_posterior_ce', ab,
                    at[index].reshape(256, 1), ay[index].reshape(256), ae[index].reshape(256, 1),
                    ast[index].reshape(256), am[index].reshape(512))
        loss = loss+.5*core.RHO*(model.gate-z+u).square().sum()
        optimizer.zero_grad(set_to_none=False); loss.backward(); return loss
    updates = [0]
    def after(step):
        global_step = offset+step
        if global_step % 32 == 0 or global_step == STEPS:
            core.update_ratio_admm(model, z, u, c)
            updates[0] += 1
    loss = graph_updates(backward, optimizer, 2000, after)
    return loss, updates[0]


def graph_x_prediction(model, noisy, t, condition, spatial_knots, temporal_knots):
    """RetainedX.forward with device constants allocated before CUDA capture."""
    spatial = (-(noisy.unsqueeze(-1)-spatial_knots).square()/.65).exp()
    spatial = torch.cat((spatial, noisy.unsqueeze(-1)), -1)
    temporal = (-(t-temporal_knots).square()/.10).exp()
    basis = (spatial.unsqueeze(-1)*temporal[:, None, None, :]).flatten(-2)
    pack = torch.cat((basis.flatten(1), model.network.time(t),
                      condition.reshape(-1,1).to(noisy), torch.ones_like(t)), 1)
    scale2 = model.variance*t.square()+(1-t).square()
    return model.variance*t*noisy/scale2+(1-t)*model.network.endpoint(pack)/scale2.sqrt()


def train_x(model, optimizer, x, y, pool, seed):
    rng = torch.Generator(device='cuda').manual_seed(seed)
    rows = torch.randint(len(x), (X_STEPS, 256), generator=rng, device='cuda')
    prow = torch.randint(len(pool[0]), (X_STEPS, 256), generator=rng, device='cuda')
    times = torch.rand((X_STEPS, 256, 1), generator=rng, device='cuda')
    noises = torch.randn((X_STEPS, 256, 512), generator=rng, device='cuda')
    sx, sy = pool
    spatial_knots = x.new_tensor([-2.5,-1.5,-.65,0.,.65,1.5,2.5])
    temporal_knots = x.new_tensor([0.,1/3,2/3,1.])
    def backward(index):
        ids, pi = rows[index].reshape(256), prow[index].reshape(256)
        t, noise = times[index].reshape(256, 1), noises[index].reshape(256, 512)
        target, synthetic = x[ids], sx[pi]
        loss = (graph_x_prediction(model, torch.lerp(noise, target, t), t,
                y[ids].float()*2-1, spatial_knots, temporal_knots)-target).square().mean()
        loss = loss+.25*(graph_x_prediction(model, torch.lerp(noise, synthetic, t), t,
                sy[pi].float()*2-1, spatial_knots, temporal_knots)-synthetic).square().mean()
        optimizer.zero_grad(set_to_none=False); loss.backward(); return loss
    return graph_updates(backward, optimizer, X_STEPS, lambda _: None)


@torch.no_grad()
def generate_x(model, seed, condition=None):
    rng = torch.Generator(device='cuda').manual_seed(seed)
    state = torch.randn((POOL, 512), generator=rng, device='cuda')
    for k in range(32):
        t = state.new_full((POOL, 1), k/32)
        clean = model(state, t, None if condition is None else condition.float()*2-1)
        state = state+(clean-state)/(32-k)
    if not torch.isfinite(state).all():
        raise FloatingPointError('Invalid X samples')
    return state


@torch.no_grad()
def generate_y(model, x, seed):
    rng = torch.Generator(device='cuda').manual_seed(seed)
    state = torch.randint(2, (len(x),), generator=rng, device='cuda')
    for k in range(32):
        t = x.new_full((len(x), 1), k/32)
        p = model(x, state, t).softmax(-1)[:, 1]
        p = (1-1/(32-k))*state.float()+p/(32-k)
        state = (torch.rand(p.shape, generator=rng, device='cuda') < p).long()
    return state


def retained_pretrain(base, x, valid):
    captured = {}
    def keep(module, _):
        if module[-1].out_features == 512:
            captured['head'] = module[-1]
    handle = base.endpoint.register_forward_pre_hook(keep)
    try:
        report = core.pretrain_x(base, x, valid)
    finally:
        handle.remove()
    assert 'head' in captured
    xm = RetainedX(base, x.var(unbiased=False)).cuda()
    xm.network.endpoint[-1] = deepcopy(captured['head'])
    return xm, report


def gpu_conformance(args, cell):
    """Actual CUDA gate: retained warmup and round splitting versus original functions."""
    dest = args.output/'cuda-conformance.json'
    if dest.exists() and read(dest).get('passed'):
        return
    with np.load(cell['path'], allow_pickle=False) as data:
        x = torch.tensor(data['x'][:, data['permutation']], device='cuda', dtype=torch.float32)
        y = torch.tensor(data['y'], device='cuda', dtype=torch.long)
    x, vx, y = x[cell['fit']], x[cell['valid']], y[cell['fit']]
    torch.manual_seed(81)
    initial = core.ConditionalLabelEndpoint(512).cuda()
    reference, candidate = deepcopy(initial), deepcopy(initial)
    core.pretrain_x(reference, x, vx)
    retained, _ = retained_pretrain(candidate, x, vx)
    warm_delta = max(float((v-candidate.state_dict()[k]).abs().max()) for k,v in reference.state_dict().items())
    assert warm_delta == 0, 'Retaining the X head changed original warm-up'
    original = CategoricalLabelEndpoint(reference, 2).cuda()
    split = deepcopy(original)
    old_opt, new_opt = core.cuda_optimizer(original.parameters()), core.cuda_optimizer(split.parameters())
    _, rz, ru = shared.train_segment(original, 'discrete_posterior_ce', x, y, old_opt, STEPS, seed=93, c=.001)
    z, u = split.gate.detach().clone(), torch.zeros_like(split.gate)
    paths = shared.draw_paths(y, STEPS, 512, 93, 0.)
    counts=[]
    for offset in (0,2000,4000):
        _, count = train_y(split, new_opt, paths, x, z, u, .001, offset)
        counts.append(count)
    delta = max(float((v-split.state_dict()[k]).abs().max()) for k,v in original.state_dict().items())
    proof = dict(warmup_max_abs=warm_delta, split_max_abs=delta, segment_updates=counts,
                 z_max_abs=float((rz-z).abs().max()), u_max_abs=float((ru-u).abs().max()),
                 passed=False, data=cell['name'], steps=STEPS,
                 scope='actual 512D CUDA functions; not a ranking improvement')
    try:
        assert sum(counts)==188
        for k,v in original.state_dict().items():
            torch.testing.assert_close(v, split.state_dict()[k], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(rz,z,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(ru,u,rtol=1e-5,atol=1e-6)
        proof['passed']=True
    finally:
        write(dest,proof)


def run_cell(args, cell):
    args.current_phase = dict(cell=cell['name'], phase='warmup')
    folder = args.output/cell['name']; folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        return read(folder/'complete.json')
    assert file_hash(cell['path']) == cell['sha256']
    with np.load(cell['path'], allow_pickle=False) as case:
        raw = torch.tensor(case['x'][:, case['permutation']], device='cuda', dtype=torch.float32)
        labels = torch.tensor(case['y'], device='cuda', dtype=torch.long)
        support = torch.tensor(case['support'], device='cuda', dtype=torch.long)
    x, y = raw[cell['fit']], labels[cell['fit']]
    vx, vy = raw[cell['valid']], labels[cell['valid']]
    input_hashes = [fingerprint(t.cpu().numpy()) for t in (x, y, vx, vy)]
    torch.manual_seed(cell['seed'])
    base = core.ConditionalLabelEndpoint(512).cuda()
    if (folder/'warm.json').exists():
        old = read(folder/'warm.json')
        assert file_hash(folder/'warm.pt') == old['state_sha256']
        cached = torch.load(folder/'warm.pt', map_location='cuda', weights_only=False)
        xm = RetainedX(base, x.var(unbiased=False)).cuda(); xm.load_state_dict(cached['x'])
        model = CategoricalLabelEndpoint(base, 2, head_seed=177+cell['seed']).cuda()
        model.load_state_dict(cached['y'])
        optimizer = core.cuda_optimizer(model.parameters()); optimizer.load_state_dict(cached['optimizer'])
        x_report, warm, grid = old['x_pretrain'], old['warm'], old['c_grid']
    else:
        xm, x_report = retained_pretrain(base, x, vx)
        model = CategoricalLabelEndpoint(base, 2, head_seed=177+cell['seed']).cuda()
        optimizer = core.cuda_optimizer(model.parameters())
        shared.train_segment(model, 'discrete_posterior_ce', x, y, optimizer, 3000, seed=17, dropout=.5)
        warm = shared.readout(model, support)
        with torch.no_grad():
            grid = flow_penalties(model).tolist()
        save_state(folder/'warm.pt', dict(y=model.state_dict(), optimizer=optimizer.state_dict(), x=xm.state_dict()))
        write(folder/'warm.json', dict(cell=cell, x_pretrain=x_report, warm=warm, c_grid=grid,
                                       state_sha256=file_hash(folder/'warm.pt')))
    warm_state, warm_opt, x_state = deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()), deepcopy(xm.state_dict())
    paths = shared.draw_paths(y, STEPS, 512, 93, 0.)
    summaries = []
    for arm in ARMS:
        records = []
        for ci, c in enumerate(grid):
            args.current_phase = dict(cell=cell['name'], arm=arm, c_index=ci, phase='candidate')
            dest = folder/f'{arm}-c{ci}.json'
            if dest.exists():
                previous = read(dest)
                assert file_hash(folder/previous['final_checkpoint']) == previous['final_checkpoint_sha256']
                records.append(previous); continue
            attempt = 1
            while any(folder.glob(f'{arm}-c{ci}-a{attempt}-*')):
                attempt += 1
            prefix = f'{arm}-c{ci}-a{attempt}'
            start = time.perf_counter()
            model.load_state_dict(warm_state); optimizer.load_state_dict(deepcopy(warm_opt))
            xm.load_state_dict(x_state)
            xo = core.cuda_optimizer(xm.parameters())
            z, u = model.gate.detach().clone(), torch.zeros_like(model.gate)
            if arm != 'original':
                initial_x = generate_x(xm, 810)
                initial_y = generate_y(model, initial_x, 811)
                if arm == 'real_control':
                    ids = torch.randint(len(x), (POOL,), generator=torch.Generator().manual_seed(812)).cuda()
                    initial_x, initial_y = x[ids], y[ids]
                pool = initial_x, initial_y
            rounds = [dict(round=0, y_steps=0, **warm)]
            for k in range(ROUNDS):
                args.current_phase.update(round=k+1, phase='round')
                if (args.output/'STOP').exists():
                    raise RuntimeError('Stopped at a saved round boundary')
                pool_meta = None
                if arm != 'original':
                    consumed = dict(x=fingerprint(pool[0].detach().cpu().numpy()),
                                    y=fingerprint(pool[1].detach().cpu().numpy()))
                    train_x(xm, xo, x, y, pool, 901+k)
                    conditioning_y = pool[1].detach().clone()
                    synthetic_x = generate_x(xm, 910+k, conditioning_y)
                    next_x = synthetic_x
                    if arm == 'real_control':
                        # Strong real-data control: resample observed rows matching the condition label.
                        ids = torch.empty(POOL, dtype=torch.long, device='cuda')
                        rg = torch.Generator(device='cuda').manual_seed(920+k)
                        for label in (0, 1):
                            target_rows = (conditioning_y == label).nonzero().flatten()
                            candidates = (y == label).nonzero().flatten()
                            if len(target_rows):
                                if not len(candidates):
                                    raise ValueError('Training split lacks a requested class')
                                ids[target_rows] = candidates[torch.randint(len(candidates), (len(target_rows),),
                                                                          generator=rg, device='cuda')]
                        next_x = x[ids]
                    new_y = generate_y(model, next_x, 930+k)
                    auxiliary = next_x.detach(), conditioning_y
                    pool_meta = dict(consumed=consumed, generated_x=fingerprint(next_x.cpu().numpy()),
                                     regenerated_y=fingerprint(new_y.cpu().numpy()),
                                     condition_y=fingerprint(conditioning_y.cpu().numpy()), source=arm,
                                     generated_range=[float(synthetic_x.min()), float(synthetic_x.max())],
                                     fraction_outside_training_box=float(((synthetic_x < x.min(0).values) |
                                                                          (synthetic_x > x.max(0).values)).float().mean()),
                                     regenerated_class_counts=torch.bincount(new_y, minlength=2).tolist())
                    save_state(folder/f'{prefix}-round{k+1}-pool.pt',
                               dict(x=next_x, condition_y=conditioning_y, regenerated_y=new_y))
                    pool = next_x.detach(), new_y.detach() if arm == 'bootstrap' else conditioning_y
                else:
                    auxiliary = None
                x_hash_before = parameter_hash(xm) if arm != 'original' else None
                objective, segment_updates = train_y(model, optimizer, paths, x, z, u, c, k*2000, auxiliary)
                assert x_hash_before is None or parameter_hash(xm) == x_hash_before
                row = dict(round=k+1, y_steps=(k+1)*2000, x_steps=0 if arm == 'original' else (k+1)*X_STEPS,
                           objective=objective, segment_z_updates=segment_updates,
                           pool=pool_meta, **shared.readout(model, support, z, u))
                row['validation_loss'] = shared.validation(model, 'discrete_posterior_ce', vx, vy)
                rounds.append(row)
                checkpoint = folder/f'{prefix}-round{k+1}.pt'
                save_state(checkpoint,
                           dict(y=model.state_dict(), x=None if arm == 'original' else xm.state_dict(),
                                z=z, u=u, y_steps=(k+1)*2000))
                row['checkpoint'] = checkpoint.name
                row['checkpoint_sha256'] = file_hash(checkpoint)
                write(folder/f'{prefix}-round{k+1}-progress.json', dict(rounds=rounds))
            actual_updates = sum(row.get('segment_z_updates', 0) for row in rounds)
            assert actual_updates == 188
            record = dict(arm=arm, c_index=ci, c=c, rounds=rounds, seconds=time.perf_counter()-start,
                          validation_loss=rounds[-1]['validation_loss'], z_updates=actual_updates,
                          final_checkpoint=checkpoint.name, final_checkpoint_sha256=file_hash(checkpoint),
                          attempt=attempt,
                          final_y_hash=parameter_hash(model), extra_observed_x=0)
            save_state(folder/f'{prefix}-final-optimizers.pt',
                       dict(y_optimizer=optimizer.state_dict(), x_optimizer=None if arm=='original' else xo.state_dict()))
            write(dest, record); records.append(record)
            print(json.dumps(dict(cell=cell['name'], arm=arm, c=ci, seconds=record['seconds'],
                                  ranks=rounds[-1]['truth_ranks'])), flush=True)
        best = min(records, key=lambda row: row['validation_loss'])
        summaries.append(dict(arm=arm, c_index=best['c_index'], selected_c=best['c'], rounds=best['rounds']))
    result = dict(cell=cell, arms=summaries)
    assert input_hashes == [fingerprint(t.cpu().numpy()) for t in (x, y, vx, vy)]
    write(folder/'complete.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', type=Path, default=Path('.tmp/all-baselines-512-20261128/cases'))
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--wait-for-resource', action='store_true',
                        help='Wait locally without CUDA; reserve only after ledger/physical GPU checks allow')
    args = parser.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    contract, cells = prepare(args)
    if not args.execute:
        print(json.dumps(dict(status='prepared_only', cells=len(cells), GPU_started=False))); return
    if args.workspace is None:
        raise ValueError('Pass the actual compute-ledger workspace; no CUDA initialized')
    if args.wait_for_resource:
        wait_for_resource(args, contract)
    job = require_reservation(args)
    status = 'failed'
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; no CPU fallback')
        torch.cuda.set_per_process_memory_fraction(.5)
        device = dict(name=torch.cuda.get_device_name(), torch=str(torch.__version__), pid=os.getpid(), job=job)
        write(args.output/f'device-{os.getpid()}.json', device)
        write(args.output/'device.json', device)
        args.current_phase = dict(phase='CUDA_conformance', cell=cells[0]['name'])
        gpu_conformance(args, cells[0])
        results = [run_cell(args, cell) for cell in cells]
        write(args.output/'complete.json', dict(status='complete', cells=results))
        status = 'complete'
    except Exception as exc:
        failure = dict(type=type(exc).__name__, detail=str(exc), pid=os.getpid(),
                       context=getattr(args, 'current_phase', None))
        write(args.output/f'failure-{os.getpid()}.json', failure)
        write(args.output/'failure.json', failure)
        raise
    finally:
        torch.cuda.empty_cache()
        ending = dict(status=status, job=job, pid=os.getpid())
        write(args.output/f'exit-{os.getpid()}.json', ending)
        write(args.output/'exit.json', ending)
        print(json.dumps(dict(status=status, job=job,
                              release='coordinator must verify actual process exit then release')), flush=True)


if __name__ == '__main__':
    main()
