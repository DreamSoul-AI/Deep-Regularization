"""Categorical label paths and adapters for the existing gated Flow backbone.

The training target is the clean class, with a uniformly sampled source class.
This candidate uses posterior cross-entropy, not the generalized-KL objective.
"""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def simplex_codes(classes):
    """Return the project's scaled Helmert codes, with K I - 11' as Gram matrix."""
    if classes < 2:
        raise ValueError("At least two classes are required")
    column = torch.arange(1, classes, dtype=torch.float64)
    row = torch.arange(classes)[:, None]
    values = torch.where(row < column, -1., torch.where(row == column, column, 0.))
    return (values * (classes / (column * (column + 1))).sqrt()).float()


def validate_classes(labels, classes):
    if labels.ndim != 1 or labels.dtype != torch.long:
        raise ValueError("Class states must be a one-dimensional int64 tensor")
    if bool(((labels < 0) | (labels >= classes)).any()):
        raise ValueError("Class state outside the configured vocabulary")


def sample_label_path(labels, times, classes, *, source_rng, path_rng):
    """Sample (1-t) delta_source + t delta_label with independent CPU streams.

    States remain class IDs. This sample describes a marginal probability path,
    rather than a floating-point interpolation of the two class IDs.
    """
    validate_classes(labels, classes)
    if times.shape != (len(labels), 1) or not torch.isfinite(times).all():
        raise ValueError("Expected one finite time per row")
    if bool(((times < 0) | (times > 1)).any()):
        raise ValueError("Times must lie in [0,1]")
    source = torch.randint(classes, labels.shape, generator=source_rng).to(labels.device)
    uniform = torch.rand(labels.shape, generator=path_rng).to(times.device)
    state = torch.where(uniform < times[:, 0], labels, source)
    return source, state


class CategoricalLabelEndpoint(nn.Module):
    """Keep feature gates and the hidden network, replacing the label output head.

    The supplied backbone has 32 channels per X column, a 16-dimensional time
    embedding and K-1 numeric label inputs. It supplies basis32, time, endpoint,
    gate and column_norm. Copying it protects the Gaussian comparison model.
    """

    def __init__(self, backbone, classes, *, head_seed=177):
        super().__init__()
        codes = simplex_codes(classes)
        first, last = backbone.endpoint[0], backbone.endpoint[-1]
        expected = backbone.dimension * 32 + 16 + classes - 1
        if first.in_features != expected or last.out_features != classes - 1:
            raise ValueError("Backbone label input and output must have K-1 coordinates")
        self.backbone = deepcopy(backbone)
        self.classes = classes
        self.register_buffer("label_codes", codes.to(first.weight))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(head_seed)
            head = nn.Linear(last.in_features, classes, bias=last.bias is not None)
        self.backbone.endpoint[-1] = head.to(last.weight)

    @property
    def gate(self):
        return self.backbone.gate

    def column_norm(self):
        return self.backbone.column_norm()

    def predict_from_basis(self, basis, state, times, *, gate=None):
        validate_classes(state, self.classes)
        gate = self.gate if gate is None else gate
        condition = (basis * gate[:, None]).flatten(1)
        packed = torch.cat((condition, self.backbone.time(times), self.label_codes[state]), dim=1)
        return self.backbone.endpoint(packed)

    def forward(self, x, state, times, *, gate=None):
        return self.predict_from_basis(self.backbone.basis32(x, times), state, times, gate=gate)

    def direct_logits(self, x, times=None):
        """Classification control with no label observation and matched time features."""
        if times is None:
            times = x.new_zeros((len(x), 1))
        condition = (self.backbone.basis32(x, times) * self.gate[:, None]).flatten(1)
        empty = x.new_zeros((len(x), self.classes - 1))
        return self.backbone.endpoint(torch.cat((condition, self.backbone.time(times), empty), dim=1))

    def feature_scores(self):
        return self.gate.abs() * self.column_norm()


def categorical_objective(model, x, labels, times, *, source_rng, path_rng, feature_mask=None):
    """Unweighted clean-class posterior CE, averaged over the batch and time."""
    _, state = sample_label_path(labels, times, model.classes,
                                 source_rng=source_rng, path_rng=path_rng)
    gate = None
    if feature_mask is not None:
        if feature_mask.shape != model.gate.shape:
            raise ValueError("Feature mask must have one value per original column")
        gate = model.gate * feature_mask
    return F.cross_entropy(model(x, state, times, gate=gate), labels)


def model_subproblem_loss(task_loss, model, z, dual, rho):
    """The existing ADMM model step, with Z and u held fixed."""
    if rho <= 0 or z.shape != model.gate.shape or dual.shape != model.gate.shape:
        raise ValueError("Expected positive rho and one Z/u value per input feature")
    return task_loss + .5 * rho * (model.gate - z.detach() + dual.detach()).square().sum()


@torch.no_grad()
def generate_classes(model, x, *, rng, steps=32):
    """Euler sampling with the linear mixture-path rates, conditioned only on X.

    The off-diagonal rate is p(clean_class | state, X, t)/(1-t). On a uniform
    grid, dt/(1-t) <= 1, so each Euler transition is a categorical distribution.
    Ranking does not need this sampler.
    """
    if steps < 1:
        raise ValueError("At least one generation step is required")
    state = torch.randint(model.classes, (len(x),), generator=rng).to(x.device)
    training = model.training
    model.eval()
    try:
        for index in range(steps):
            times = x.new_full((len(x), 1), index / steps)
            probability = model(x, state, times).softmax(dim=-1)
            fraction = 1 / (steps - index)
            transition = (1 - fraction) * F.one_hot(state, model.classes) + fraction * probability
            state = torch.multinomial(transition.cpu(), 1, generator=rng).squeeze(1).to(x.device)
    finally:
        model.train(training)
    return state
