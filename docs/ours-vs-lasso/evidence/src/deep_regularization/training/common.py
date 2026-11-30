"""Shared neural block and explicit epoch-boundary state ownership."""
from __future__ import annotations

from copy import deepcopy
from collections import OrderedDict
from collections.abc import Mapping
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..artifacts import capture_rng


def clone_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        result = {k: clone_tree(v) for k, v in value.items()}
        if isinstance(value, OrderedDict):
            result = OrderedDict(result)
            if hasattr(value, "_metadata"):
                result._metadata = clone_tree(value._metadata)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(clone_tree(v) for v in value)
    return deepcopy(value)


def parameter_groups(model, weight_decay):
    named = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    groups, layout = [], []
    for role in ("network", "gate"):
        members = [(name, p) for name, p in named
                   if (name == "gate" or name.endswith(".gate")) == (role == "gate")]
        if members:
            groups.append({"params": [p for _, p in members], "weight_decay": float(weight_decay[role])})
            layout.append({"role": role, "parameters": [
                {"name": name, "shape": list(p.shape), "dtype": str(p.dtype)} for name, p in members]})
    if sum(len(group["params"]) for group in groups) != len(named) or not named:
        raise ValueError("invalid optimizer parameter ownership")
    return groups, layout


class NeuralAlgorithm:
    algorithm_id = "supervised_bce"
    target_identity = None
    regularizer_identity = None
    solver_identity = None

    def __init__(self, model, algorithm_config, training_config):
        self.model = model
        self.algorithm_config = clone_tree(algorithm_config)
        self.training_config = clone_tree(training_config)
        self.completed_epochs = 0
        self.global_step = 0
        self.in_epoch = False
        self.optimizer_config = deepcopy(self.training_config["optimizers"]["neural"])
        cfg = self.optimizer_config
        groups, self.parameter_layout = parameter_groups(model, cfg["weight_decay_by_role"])
        self.optimizer = torch.optim.Adam(groups, lr=cfg["lr"], betas=tuple(cfg["betas"]),
                                          eps=cfg["eps"], amsgrad=cfg["amsgrad"],
                                          maximize=cfg["maximize"], foreach=cfg["foreach"],
                                          capturable=cfg["capturable"], differentiable=cfg["differentiable"],
                                          fused=cfg["fused"])
        self.initial_optimizer_groups = deepcopy(self.optimizer.state_dict()["param_groups"])
        self.criterion = nn.BCEWithLogitsLoss(reduction="mean")

    def _penalty(self):
        return None

    def _after_neural_block(self):
        return {}

    def _payload(self):
        return {}

    def _validate_payload(self, payload, model_state, completed):
        if payload != {}:
            raise ValueError("supervised algorithm must have an empty payload")

    def _restore_payload(self, payload):
        pass

    def _counts_for_progress(self, completed, steps):
        return {"neural": steps}

    def _update_counts(self):
        return self._counts_for_progress(self.completed_epochs, self.global_step)

    @staticmethod
    def _data_order_state():
        return {"sampler": "torch_random_sampler_v1", "rng": "torch_cpu",
                "num_workers": 0, "shuffle": True, "drop_last": False}

    def run_epoch(self, x: torch.Tensor, y: torch.Tensor) -> dict:
        if self.in_epoch:
            raise RuntimeError("previous epoch did not finish; restore a committed checkpoint")
        if self.completed_epochs >= self.training_config["epochs"]:
            raise ValueError("declared training budget is complete")
        if (not len(x) or y.shape != (len(x),) or not torch.isfinite(x).all()
                or not torch.all((y == 0) | (y == 1))):
            raise ValueError("training needs finite inputs and binary labels")
        if x.device.type != "cpu" or y.device.type != "cpu":
            raise ValueError("training inputs must stay on CPU for the shared sampling protocol")
        device = next(self.model.parameters()).device
        if any(parameter.device != device for parameter in self.model.parameters()):
            raise ValueError("neural training requires model parameters on one device")
        self.in_epoch = True
        self.model.train()
        loader = DataLoader(TensorDataset(x, y), batch_size=self.training_config["batch_size"],
                            shuffle=True, num_workers=0, drop_last=False)
        total_loss, n_seen = 0., 0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            self.optimizer.zero_grad()
            logits = self.model(batch_x).squeeze(-1)
            if logits.shape != batch_y.shape:
                raise ValueError("binary model must return logits with shape [batch, 1]")
            loss = self.criterion(logits, batch_y.float())
            total_loss += float(loss.detach()) * len(batch_y)
            n_seen += len(batch_y)
            penalty = self._penalty()
            objective = loss if penalty is None else loss + penalty
            if not torch.isfinite(objective):
                raise FloatingPointError("nonfinite training objective")
            objective.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise FloatingPointError("nonfinite training gradient")
            self.optimizer.step()
            self.global_step += 1
        if any(not torch.isfinite(p).all() for p in self.model.parameters()):
            raise FloatingPointError("nonfinite model parameters")
        extra = self._after_neural_block()
        self.completed_epochs += 1
        self.in_epoch = False
        return {"epoch": self.completed_epochs - 1, "completed_epochs": self.completed_epochs,
                "global_step": self.global_step, "supervised_loss": total_loss / n_seen, **extra}

    def _algorithm_state(self):
        return {"algorithm_id": self.algorithm_id, "implementation_version": 1,
                "state_schema_version": 1, "target": self.target_identity,
                "regularizer": self.regularizer_identity, "solver": self.solver_identity,
                "payload": self._payload()}

    def snapshot(self) -> dict:
        if self.in_epoch:
            raise RuntimeError("checkpoint is only valid at a complete epoch boundary")
        return clone_tree({"model": {"spec": self.model.spec, "state_dict": self.model.state_dict()},
                           "optimizers": {"neural": {"type": "Adam", "state_dict": self.optimizer.state_dict(),
                                                     "parameter_groups": self.parameter_layout}},
                           "algorithm_state": self._algorithm_state(), "components": {},
                           "progress": {"completed_epochs": self.completed_epochs, "update_counts": self._update_counts(),
                                        "boundary": "before_training" if self.completed_epochs == 0 else "epoch_end_after_all_updates"},
                           "randomness": capture_rng(),
                           "data_order": self._data_order_state()})

    def restore(self, state: dict) -> None:
        """Restore owned state; the caller restores RNG LAST, after all checks."""
        required = {"model", "optimizers", "algorithm_state", "components", "progress", "randomness", "data_order"}
        if not isinstance(state, dict) or not required <= set(state):
            raise ValueError("checkpoint is missing required training state")
        expected = self._algorithm_state()
        algorithm_state = state["algorithm_state"]
        if not isinstance(algorithm_state, dict) or set(algorithm_state) != set(expected) or any(
                algorithm_state[key] != expected[key] for key in expected if key != "payload"):
            raise ValueError("checkpoint algorithm identity or state version does not match")
        if (state["components"] != {} or not isinstance(state["model"], dict)
                or set(state["model"]) != {"spec", "state_dict"} or state["model"]["spec"] != self.model.spec):
            raise ValueError("checkpoint model spec/components do not match")
        if state["data_order"] != self._data_order_state():
            raise ValueError("checkpoint sampler configuration does not match")
        if not isinstance(state["optimizers"], dict) or set(state["optimizers"]) != {"neural"}:
            raise ValueError("checkpoint optimizer names do not match")
        optimizer = state["optimizers"]["neural"]
        if (not isinstance(optimizer, dict) or set(optimizer) != {"type", "state_dict", "parameter_groups"}
                or optimizer["type"] != "Adam" or optimizer["parameter_groups"] != self.parameter_layout):
            raise ValueError("checkpoint optimizer parameter order/layout does not match")
        if not isinstance(optimizer["state_dict"], dict) or set(optimizer["state_dict"]) != {"state", "param_groups"}:
            raise ValueError("invalid optimizer state fields")
        if optimizer["state_dict"]["param_groups"] != self.initial_optimizer_groups:
            raise ValueError("checkpoint optimizer hyperparameters do not match this fixed recipe")
        current = self.model.state_dict()
        saved = state["model"]["state_dict"]
        if not isinstance(saved, dict) or saved.keys() != current.keys() or any(
                not torch.is_tensor(saved[name]) or saved[name].shape != value.shape or saved[name].dtype != value.dtype
                or not torch.isfinite(saved[name]).all() for name, value in current.items()):
            raise ValueError("checkpoint model parameter shapes/dtypes/values do not match")
        progress = state["progress"]
        if (not isinstance(progress, dict) or set(progress) != {"completed_epochs", "update_counts", "boundary"}
                or not isinstance(progress["update_counts"], dict)
                or any(type(v) is not int or v < 0 for v in progress["update_counts"].values())):
            raise ValueError("invalid checkpoint progress fields")
        completed = progress["completed_epochs"]
        steps = progress["update_counts"].get("neural")
        if (type(completed) is not int or not 0 <= completed <= self.training_config["epochs"]
                or type(steps) is not int or steps < 0
                or (completed == 0) != (steps == 0)
                or progress["boundary"] != ("before_training" if completed == 0 else "epoch_end_after_all_updates")):
            raise ValueError("invalid checkpoint progress/boundary")
        if progress["update_counts"] != self._counts_for_progress(completed, steps):
            raise ValueError("algorithm update counts do not match")
        flat = [p for group in self.optimizer.param_groups for p in group["params"]]
        slots = optimizer["state_dict"]["state"]
        expected_ids = set(range(len(flat))) if steps else set()
        if not isinstance(slots, dict) or set(slots) != expected_ids or any(type(k) is not int for k in slots):
            raise ValueError("optimizer state slots are incomplete")
        moment_names = ("exp_avg", "exp_avg_sq") + (("max_exp_avg_sq",) if self.optimizer_config["amsgrad"] else ())
        for index, slot in slots.items():
            if not isinstance(slot, dict) or set(slot) != {"step", *moment_names}:
                raise ValueError("unexpected optimizer slot fields")
            step = slot["step"]
            if (not torch.is_tensor(step) or step.ndim != 0 or not step.is_floating_point()
                    or not torch.isfinite(step) or step.item() != steps):
                raise ValueError("optimizer step count disagrees with progress")
            for name in moment_names:
                value = slot[name]
                if (not torch.is_tensor(value) or value.shape != flat[index].shape
                        or value.dtype != flat[index].dtype or not torch.isfinite(value).all()
                        or (name != "exp_avg" and torch.any(value < 0))):
                    raise ValueError("invalid optimizer moments")
        self._validate_payload(algorithm_state["payload"], saved, completed)
        # Validation completes before changing any live owned state or counters.
        self._restore_payload(algorithm_state["payload"])
        self.model.load_state_dict(saved, strict=True)
        self.optimizer.load_state_dict(optimizer["state_dict"])
        self.completed_epochs, self.global_step = completed, steps
        self.in_epoch = False

    def validate_data_progress(self, n_train: int) -> None:
        expected = self.completed_epochs * math.ceil(n_train / self.training_config["batch_size"])
        if expected != self.global_step:
            raise ValueError("training rows/batch size disagree with checkpoint update count")
