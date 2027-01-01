"""Model and CUDA loop for the 512-feature conditional-Y learning-rate study."""

import math

import torch
from torch import nn

from src.deep_regularization.feature_selection import cubic_scale


WARMUP = 3000
STEPS_PER_CANDIDATE = 6000
X_STEPS = 1500
RHO = 0.03
PROX_INTERVAL = 32
SOFT_PENALTY_BOUNDS = (1e-8, 0.5)


# Time embedding retained from DreamSoul-AI/diffusion at 91ee5f6.
class FourierEmbedding(nn.Module):
    def __init__(self, input_size, output_size, max_period=10000.):
        super().__init__()
        assert output_size % 2 == 0, "Output size must be even"
        self.input_size = input_size
        self.output_size = output_size
        self.max_period = max_period

        half_dim = output_size // 2
        freq_indices = torch.arange(half_dim, dtype=torch.float32) / half_dim
        self.register_buffer('freqs', torch.exp(-math.log(max_period) * freq_indices))

    def forward(self, input):
        args = input @ self.freqs.unsqueeze(0) * 2 * math.pi
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def features(x, t):
    # Shared smooth velocity features, evaluated independently at each coordinate.
    spatial_knots = x.new_tensor([-2.5, -1.5, -0.65, 0.0, 0.65, 1.5, 2.5])
    temporal_knots = x.new_tensor([0.0, 1 / 3, 2 / 3, 1.0])
    spatial = (-(x.unsqueeze(-1) - spatial_knots).square() / 0.65).exp()
    spatial = torch.cat((spatial, x.unsqueeze(-1)), dim=-1)
    temporal = (-(t - temporal_knots).square() / 0.10).exp()
    return (spatial.unsqueeze(-1) * temporal[:, None, None, :]).flatten(-2)


def load_basis32():
    return features


def load_time_embedding():
    return FourierEmbedding(1,16)


class ConditionalLabelEndpoint(nn.Module):
    def __init__(self, dimension, *, hidden_width=128):
        super().__init__()
        self.dimension = dimension
        self.gate = nn.Parameter(torch.ones(dimension))
        self.basis32 = load_basis32()
        self.time = load_time_embedding()
        self.endpoint = nn.Sequential(
            nn.Linear(dimension * 32 + 17, hidden_width), nn.SiLU(),
            nn.Linear(hidden_width, hidden_width), nn.SiLU(),
            nn.Linear(hidden_width, hidden_width), nn.SiLU(),
            nn.Linear(hidden_width, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 1),
        )

    def column_norm(self):
        expanded = self.endpoint[0].weight[:, :self.dimension * 32]
        return expanded.reshape(-1, self.dimension, 32).norm(dim=(0, 2))

    def predict_from_basis(self, basis, y_t, time, *, gate=None):
        noise_weight = 1 - time
        scale = (time.square() + noise_weight.square()).sqrt()
        gate = self.gate if gate is None else gate
        x_condition = (basis * gate[:, None]).flatten(1)
        correction = self.endpoint(torch.cat((x_condition, self.time(time), y_t / scale), dim=1))
        return time * y_t / scale.square() + noise_weight * correction / scale

    def forward(self, x, y_t, time):
        return self.predict_from_basis(self.basis32(x, time), y_t, time)


def clean_y_objective(model, x, y, rng):
    rows = torch.randint(len(x), (256,), generator=rng).to(x.device)
    clean_y = y[rows]
    time = torch.rand(clean_y.shape, generator=rng).to(x.device)
    noise = torch.randn(clean_y.shape, generator=rng).to(x.device)
    y_t = torch.lerp(noise, clean_y, time)
    return (model(x[rows], y_t, time) - clean_y).square().mean()


class ResidualBlock(nn.Module):
    def __init__(self, first, activation, second):
        super().__init__()
        self.branch = nn.Sequential(first, activation, second)

    def forward(self, x):
        return x + self.branch(x)


def make_model(dimension, backbone, width):
    if backbone != "resnet":
        raise ValueError("The learning-rate study uses the residual MLP")
    torch.manual_seed(0)
    model = ConditionalLabelEndpoint(dimension, hidden_width=width)
    stem, act1, layer2, act2, layer3, act3, layer4, act4, head = model.endpoint
    model.endpoint = nn.Sequential(stem, act1, ResidualBlock(layer2, act2, layer3),
                                   act3, layer4, act4, head)
    return model


@torch.no_grad()
def update_ratio_admm(model, z, dual, c, *, soft_threshold=True):
    v = model.gate + dual
    if soft_threshold:
        scale = model.column_norm() + 1e-8
        thresholds = (c / scale).clamp(*SOFT_PENALTY_BOUNDS) / RHO
        shrunk = v.sign() * (v.abs() - thresholds).clamp_min(0)
    else:
        shrunk = v
    l1 = shrunk.abs().sum()
    coefficient = (c / RHO) * l1 / (shrunk.norm() + 1e-8).pow(3).clamp_min(1e-10)
    z.copy_(shrunk * cubic_scale(coefficient))
    dual.add_(model.gate - z)


def cuda_optimizer(parameters, *, learning_rate=0.001):
    lr = torch.tensor(learning_rate, device="cuda", dtype=torch.float32)
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0001, fused=True, capturable=True)


def temporal_basis(times):
    knots = times.new_tensor([0., 1/3, 2/3, 1.])
    return (-(times-knots).square()/.10).exp()


def cached_training_paths(x, y, rng, steps):
    rows, times, noises = [], [], []
    for _ in range(steps):
        rows.append(torch.randint(len(x), (256,), generator=rng))
        times.append(torch.rand((256, 1), generator=rng))
        noises.append(torch.randn((256, 1), generator=rng))
    row_ids, times, noises = (torch.stack(values).to(x.device) for values in (rows, times, noises))
    clean_y = y[row_ids]
    return row_ids, times, torch.lerp(noises, clean_y, times), clean_y


def fit_label_segment_cuda(model, x, y, optimizer, scheduler, rng, steps, c=0, *, objective,
                           supervised=False, observe=None, observed_steps=(), raw_features=False,
                           linear_spatial=False, soft_threshold_after=0, initial_aux=None,
                           feature_dropout=0., dropout_rng=None, admm_update_ready=None,
                           observe_updates=False, gate_trace=None,
                           gate_noise=None, relative_gate_noise=False):
    model.train()
    if initial_aux is None:
        z = model.gate.detach().clone()
        dual = torch.zeros_like(z)
    else:
        z, dual = (value.detach().clone() for value in initial_aux)
    row_ids, times, noisy_y, clean_y = cached_training_paths(x, y, rng, steps)
    if feature_dropout:
        if dropout_rng is None:
            raise ValueError("Feature dropout requires a separate random stream")
        feature_keep = (torch.rand(steps, x.shape[1], generator=dropout_rng) > feature_dropout).to(
            x.device, dtype=x.dtype)
        feature_keep.div_(1 - feature_dropout + 1e-8)
    if gate_noise is not None and (
        gate_noise.shape != (steps, x.shape[1]) or gate_noise.device != x.device or gate_noise.dtype != x.dtype
    ):
        raise ValueError("Gate noise must match the step count, feature count, dtype and device")
    if supervised:
        # Share the sampled row sequence with the corresponding diffusion run.
        times.zero_()
        noisy_y.zero_()
    if linear_spatial:
        spatial = torch.cat((x.new_zeros((*x.shape, 7)), x.unsqueeze(-1)), dim=-1)
        temporal = temporal_basis(times)
    elif not raw_features:
        spatial_knots = x.new_tensor([-2.5, -1.5, -.65, 0., .65, 1.5, 2.5])
        spatial = torch.cat(((-(x.unsqueeze(-1)-spatial_knots).square()/.65).exp(), x.unsqueeze(-1)), dim=-1)
        temporal = temporal_basis(times)
    index = torch.zeros(1, dtype=torch.long, device=x.device)

    def optimizer_step():
        ids = row_ids.index_select(0, index).squeeze(0)
        t = times.index_select(0, index).squeeze(0)
        yt = noisy_y.index_select(0, index).squeeze(0)
        target = clean_y.index_select(0, index).squeeze(0)
        if raw_features:
            basis = x.index_select(0, ids)
        else:
            spatial_batch = spatial.index_select(0, ids).unsqueeze(-1)
            temporal_batch = temporal.index_select(0, index).reshape(256, 1, 1, 4)
            basis = (spatial_batch * temporal_batch).flatten(-2)
        if feature_dropout:
            mask = feature_keep.index_select(0, index)
            basis = basis * (mask if raw_features else mask.unsqueeze(-1))
        if gate_noise is None:
            prediction = model.predict_from_basis(basis, yt, t)
        else:
            noise = gate_noise.index_select(0, index).squeeze(0)
            offset = model.gate * noise if relative_gate_noise else noise
            prediction = model.predict_from_basis(basis, yt, t, gate=model.gate + offset)
        loss = (prediction-target).square().mean()
        if c:
            loss = loss + .5 * RHO * (model.gate-z+dual).square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if gate_trace is not None:
            with torch.no_grad():
                total = model.gate.grad
                task = total - RHO * (model.gate-z+dual) if c else total
                gate_trace["task_grad"].index_copy_(0, index, task.unsqueeze(0))
                gate_trace["total_grad"].index_copy_(0, index, total.unsqueeze(0))
                gate_trace["lr"].index_copy_(0, index, optimizer.param_groups[0]["lr"].reshape(1))
        optimizer.step()
        if gate_trace is not None:
            with torch.no_grad():
                gate_trace["gate"].index_copy_(0, index, model.gate.unsqueeze(0))
        return loss

    graph = torch.cuda.CUDAGraph()
    warmup = min(2, steps)
    warm_stream = torch.cuda.Stream()
    if observe is not None and 0 in observed_steps:
        observe(0, z, dual, None, None)
    warm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm_stream):
        for step in range(warmup):
            index.fill_(step)
            loss = optimizer_step()
            scheduler.step()
    torch.cuda.current_stream().wait_stream(warm_stream)
    if steps > warmup:
        with torch.cuda.graph(graph):
            loss = optimizer_step()
        for step in range(warmup, steps):
            index.fill_(step)
            graph.replay()
            scheduler.step()
            completed = step + 1
            if c and admm_update_ready is not None:
                updates = admm_update_ready(completed, z, dual)
            else:
                updates = c and (completed % PROX_INTERVAL == 0 or completed == steps)
            capture = observe is not None and (completed in observed_steps or (updates and observe_updates))
            z_before = z.clone() if updates and capture else None
            dual_before = dual.clone() if updates and capture else None
            if updates:
                update_ratio_admm(model, z, dual, c, soft_threshold=completed > soft_threshold_after)
            if capture:
                observe(completed, z, dual, z_before, dual_before)
            if completed % 3000 == 0:
                print(f"C={c:.8g} step={completed}/{steps} objective={loss.item():.6f}", flush=True)
    elif c:
        update_ratio_admm(model, z, dual, c, soft_threshold=steps > soft_threshold_after)
    final = float(loss.detach())
    if not math.isfinite(final):
        raise FloatingPointError(f"Non-finite CUDA graph objective at C={c:.8g}")
    if steps % 3000:
        print(f"C={c:.8g} step={steps}/{steps} objective={final:.6f}", flush=True)
    return z, dual


@torch.no_grad()
def measure(model, z, step):
    score = model.column_norm() * model.gate.detach().abs()
    order = score.argsort(descending=True, stable=True)
    ranks = (order.argsort()[:2] + 1).tolist()
    return dict(step=step, truth_ranks=ranks, top2_hits=sum(rank <= 2 for rank in ranks),
                top_two_zero_based=order[:2].tolist(), active_z=int(z.count_nonzero()),
                truth_in_z=z[:2].ne(0).tolist(), scores=score.tolist())


@torch.inference_mode()
def probe(model, x, y, seed):
    """Reuse each row's pure label noise for the original and permuted inputs."""
    rng = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(x), generator=rng).to(x.device)
    noise_pairs = torch.randperm(x.shape[1]-2, generator=rng)[:8].reshape(4, 2) + 2
    noise = torch.randn((4, len(x), 1), generator=rng).to(x.device)
    t = torch.zeros_like(y)
    basis = model.basis32(x, t)

    def errors(inputs):
        predictions = torch.stack([model.predict_from_basis(inputs, path, t) for path in noise])
        mse = (predictions - y).square().mean().item()
        accuracy = ((predictions >= 0) == (y >= 0)).float().mean().item()
        return mse, accuracy

    def permuted_mse(columns):
        replacement = basis.clone()
        replacement[:, columns] = basis[permutation][:, columns]
        return errors(replacement)[0]

    mse, accuracy = errors(basis)
    return dict(mse=mse, accuracy=accuracy,
                permute_true_single_mse_delta=[permuted_mse([j])-mse for j in (0, 1)],
                permute_true_pair_mse_delta=permuted_mse([0, 1])-mse,
                permute_noise_pair_mse_deltas=[permuted_mse(pair)-mse for pair in noise_pairs.tolist()],
                noise_pairs=noise_pairs.tolist())


def pretrain_x(model, x, heldout):
    model.gate.requires_grad_(False)
    with torch.no_grad():
        disconnected_label_weight = model.endpoint[0].weight[:, -1].clone()
    clean_y_head = model.endpoint[-1]
    torch.manual_seed(30)
    model.endpoint[-1] = nn.Linear(clean_y_head.in_features, x.shape[1], device=x.device)
    optimizer = torch.optim.AdamW(model.endpoint.parameters(), lr=.001, weight_decay=.0001, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, X_STEPS, eta_min=.00003)
    rng = torch.Generator(device=x.device).manual_seed(71)
    holdout_rng = torch.Generator(device=x.device).manual_seed(72)
    variance = x.var(unbiased=False)

    def predict(batch, t, noise):
        noisy = torch.lerp(noise, batch, t)
        std = (variance*t.square()+(1-t).square()).sqrt()
        skip = variance*t*noisy/std.square()
        mapped = model.basis32(noisy, t).flatten(1)
        correction = model.endpoint(torch.cat((mapped, model.time(t), torch.zeros_like(t)), dim=1))
        prediction = skip + (1-t)*correction/std
        return prediction, skip

    times = torch.rand((len(heldout),1), device=x.device, generator=holdout_rng)
    noises = torch.randn(heldout.shape, device=x.device, generator=holdout_rng)

    @torch.no_grad()
    def evaluate():
        prediction, skip = predict(heldout,times,noises)
        return dict(mse=float((prediction-heldout).square().mean()),
                    skip_mse=float((skip-heldout).square().mean()))

    initial = evaluate()
    samples = []
    for step in range(1, X_STEPS+1):
        rows = torch.randint(len(x), (256,), device=x.device, generator=rng)
        target = x[rows]
        time = torch.rand((len(target),1),device=x.device,generator=rng)
        noise = torch.randn(target.shape,device=x.device,generator=rng)
        prediction, _ = predict(target,time,noise)
        loss = (prediction-target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step in (250,750,X_STEPS):
            samples.append(dict(step=step, last_batch_mse=float(loss.detach()), **evaluate()))
    with torch.no_grad():
        assert torch.equal(model.gate, torch.ones_like(model.gate))
        model.endpoint[0].weight[:, -1].copy_(disconnected_label_weight)
    model.gate.requires_grad_(True)
    model.endpoint[-1] = clean_y_head
    return dict(initial=initial, samples=samples)
