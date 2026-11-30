"""Strict, torch-free configuration for one explicitly specified selector job.

This module neither opens input datasets nor runs experiments. It resolves the
author's choices and versioned defaults, then seals identities supplied by the
input/runtime preparation layer. Synthetic generation and search controllers
are intentionally outside the first implementation.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any


class ConfigError(ValueError):
    """An unsupported, conflicting, or incomplete configuration."""


def _json_copy(value: Any, path: str = "config") -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ConfigError(f"{path}: numbers must be finite")
        return value
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ConfigError(f"{path}: JSON object keys must be strings")
        return {key: _json_copy(item, f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_copy(item, f"{path}[{index}]") for index, item in enumerate(value)]
    raise ConfigError(f"{path}: expected a JSON value, got {type(value).__name__}")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _digest(value: Any) -> str:
    encoded = json.dumps(_json_copy(value), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ValidatedConfig(Mapping[str, Any]):
    """Deeply immutable resolved choices, before input/environment sealing."""

    _config: Mapping[str, Any]
    provenance: Mapping[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self._config[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._config)

    def __len__(self) -> int:
        return len(self._config)

    def to_dict(self) -> dict[str, Any]:
        return _json_copy(self._config)


@dataclass(frozen=True)
class ResolvedJobConfig(Mapping[str, Any]):
    """One sealed job. Progress and mutable algorithm state belong elsewhere."""

    _config: Mapping[str, Any]
    generated: Mapping[str, Any]
    provenance: Mapping[str, Any]
    training_hash: str
    config_hash: str

    def __getitem__(self, key: str) -> Any:
        return self._config[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._config)

    def __len__(self) -> int:
        return len(self._config)

    @property
    def job_id(self) -> str:
        return self.generated["job_id"]

    def config_dict(self) -> dict[str, Any]:
        return _json_copy(self._config)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config_dict(), "generated": _json_copy(self.generated),
            "provenance": _json_copy(self.provenance),
            "training_hash": self.training_hash, "config_hash": self.config_hash,
        }


def _object(value: Any, path: str, required=(), optional=()) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: expected an object")
    unknown = set(value) - set(required) - set(optional)
    if unknown:
        raise ConfigError(f"{path}: unknown or inapplicable fields {sorted(unknown)}")
    missing = set(required) - set(value)
    if missing:
        raise ConfigError(f"{path}: missing required fields {sorted(missing)}")
    return value


def _string(value: Any, path: str) -> str:
    if type(value) is not str or not value.strip():
        raise ConfigError(f"{path}: expected a nonempty string")
    return value


def _integer(value: Any, path: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{path}: expected an integer >= {minimum}, not a boolean")
    return value


def _number(value: Any, path: str, *, positive: bool = False) -> float:
    try:
        numeric = float(value) if type(value) in (int, float) else float("nan")
    except OverflowError:
        numeric = float("nan")
    if not math.isfinite(numeric):
        raise ConfigError(f"{path}: expected a finite number")
    if value < 0 or (positive and value == 0):
        raise ConfigError(f"{path}: expected a {'positive' if positive else 'nonnegative'} number")
    return numeric


def _equal(value: Any, expected: Any, path: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise ConfigError(f"{path}: unsupported value; this version requires {expected!r}")


def _hash(value: Any, path: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ConfigError(f"{path}: expected a lowercase SHA256 hex digest")
    return value


def _component(value: Any, path: str, identifier: str, *, params: bool = True) -> None:
    required = ("id", "version", "params") if params else ("id", "version")
    _object(value, path, required)
    _equal(value["id"], identifier, f"{path}.id")
    _equal(value["version"], 1, f"{path}.version")
    if params:
        _object(value["params"], f"{path}.params")


def _leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    if prefix == "reference_values":
        return {prefix: value}
    if isinstance(value, Mapping) and value:
        result = {}
        for key, item in value.items():
            result.update(_leaves(item, f"{prefix}.{key}" if prefix else key))
        return result
    return {prefix: value} if prefix else {}


def _lookup(value: Mapping[str, Any], path: str) -> Any:
    item: Any = value
    for part in path.split("."):
        if not isinstance(item, Mapping) or part not in item:
            raise ConfigError(f"{path}: declared field does not exist")
        item = item[part]
    return item


def _assign(value: dict[str, Any], path: str, item: Any) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        child = value.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"{path}: cannot replace a scalar with a nested field")
        value = child
    value[parts[-1]] = _json_copy(item)


def _field_names(value: Any, path: str) -> set[str]:
    if not isinstance(value, list) or any(type(item) is not str for item in value):
        raise ConfigError(f"{path}: expected a list of dotted field names")
    if len(set(value)) != len(value):
        raise ConfigError(f"{path}: duplicate field declarations")
    if any(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*(\.[A-Za-z_][A-Za-z_0-9]*)+", item) is None for item in value):
        raise ConfigError(f"{path}: expected explicit dotted leaf paths")
    return set(value)


def _author_keys(value: Mapping[str, Any], prefix: str = "") -> None:
    """Literal JSON property names cannot masquerade as dotted assignment paths."""
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else key
        if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key) is None:
            raise ConfigError(f"{path}: unsupported literal field name")
        if isinstance(item, Mapping) and path != "reference_values":
            _author_keys(item, path)


def preset_content_hash(preset: Mapping[str, Any]) -> str:
    """Hash the complete preset document; no self-referential hash field."""
    return _digest(preset)


def _expand_sources(author: dict[str, Any], preset: Mapping[str, Any] | None,
                    search_assignment: Mapping[str, Any] | None):
    author = _json_copy(author)
    _author_keys(author)
    reference = author.pop("preset", None)
    declared = _field_names(author.pop("search_fields", []), "search_fields")
    base: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    editable: set[str] = set()
    locked: set[str] = set()
    preset_fields: dict[str, Any] = {}
    if (reference is None) != (preset is None):
        raise ConfigError("preset: both an explicit author reference and a supplied preset are required")
    if preset is not None:
        reference = _object(reference, "preset", ("id", "version", "sha256"))
        body = _json_copy(preset, "preset_document")
        _object(body, "preset_document", ("id", "version", "config", "editable_fields"), ("locked_fields",))
        _string(body["id"], "preset_document.id")
        _integer(body["version"], "preset_document.version")
        if reference["id"] != body["id"] or type(reference["version"]) is not int or reference["version"] != body["version"]:
            raise ConfigError("preset: id/version do not match supplied preset")
        if _hash(reference["sha256"], "preset.sha256") != preset_content_hash(body):
            raise ConfigError("preset: content hash mismatch")
        if not isinstance(body["config"], dict) or "preset" in body["config"] or "search_fields" in body["config"]:
            raise ConfigError("preset.config: expected one layer, without nested preset/search_fields")
        _author_keys(body["config"])
        editable = _field_names(body["editable_fields"], "preset.editable_fields")
        locked = _field_names(body.get("locked_fields", []), "preset.locked_fields")
        if editable & locked:
            raise ConfigError("preset: a field cannot be both editable and locked")
        base = _json_copy(body["config"])
        preset_fields = _leaves(base)
        provenance = {path: {"source": "preset", **reference} for path in preset_fields}
    author_fields = _leaves(author)
    for path, item in author_fields.items():
        previous = preset_fields.get(path)
        if path in preset_fields and item != previous and (path not in editable or path in locked):
            raise ConfigError(f"{path}: preset field is locked")
        _assign(base, path, item)
        provenance[path] = {"source": "author"}
        if path in preset_fields and item != previous:
            provenance[path]["previous_value"] = _json_copy(previous)
    assignments = _json_copy({} if search_assignment is None else search_assignment, "search_assignment")
    if not isinstance(assignments, dict):
        raise ConfigError("search_assignment: expected a mapping of declared field paths")
    if set(assignments) != declared:
        raise ConfigError("search_assignment: exactly the declared search_fields must be assigned")
    allowed = {"algorithm.params.C", "algorithm.params.rho_init", "training.optimizers.neural.lr"}
    for path, item in assignments.items():
        if path not in allowed:
            raise ConfigError(f"{path}: unsupported search-controlled field in this version")
        if path in author_fields:
            raise ConfigError(f"{path}: author/search_assignment ownership conflict")
        if path in locked or (path in preset_fields and path not in editable):
            raise ConfigError(f"{path}: preset field is locked against search assignment")
        previous = preset_fields.get(path)
        _assign(base, path, item)
        provenance[path] = {"source": "search_assignment"}
        if path in preset_fields:
            provenance[path]["previous_value"] = _json_copy(previous)
    return base, provenance, editable | locked | declared


def _default(node: dict[str, Any], key: str, value: Any, path: str,
             provenance: dict[str, Any], rule: str) -> None:
    if key not in node:
        node[key] = _json_copy(value)
        for leaf in _leaves(value, f"{path}.{key}"):
            provenance[leaf] = {"source": "versioned_default", "rule": rule}


def _validate_data(data: dict[str, Any]) -> None:
    _object(data, "data", ("source", "transform"))
    source = _object(data["source"], "data.source", ("kind", "path"), ("expected_sha256",))
    _equal(source["kind"], "manifest", "data.source.kind")
    _string(source["path"], "data.source.path")
    if "expected_sha256" in source:
        _hash(source["expected_sha256"], "data.source.expected_sha256")
    _equal(data["transform"], "affine_2x_minus_1", "data.transform")


def _validate_model(model: dict[str, Any], provenance: dict[str, Any]) -> None:
    _object(model, "model", ("id", "version", "params", "init"))
    _equal(model["id"], "gated_mlp", "model.id")
    _equal(model["version"], 1, "model.version")
    params = _object(model["params"], "model.params", ("input_mode", "hidden_dims", "activation"), ("dropout",))
    if params["input_mode"] not in ("raw", "square") or type(params["input_mode"]) is not str:
        raise ConfigError("model.params.input_mode: expected raw or square")
    if not isinstance(params["hidden_dims"], list) or len(params["hidden_dims"]) != 2:
        raise ConfigError("model.params.hidden_dims: this version requires two hidden widths")
    for index, width in enumerate(params["hidden_dims"]):
        _integer(width, f"model.params.hidden_dims[{index}]")
    if params["hidden_dims"][0] != params["hidden_dims"][1]:
        raise ConfigError("model.params.hidden_dims: this implementation requires equal hidden widths")
    _equal(params["activation"], "relu", "model.params.activation")
    _default(params, "dropout", 0.0, "model.params", provenance, "gated_mlp@1")
    params["dropout"] = _number(params["dropout"], "model.params.dropout")
    if params["dropout"] != 0:
        raise ConfigError("model.params.dropout: nonzero dropout is unsupported in this implementation")
    init = _object(model["init"], "model.init", ("id", "seed"))
    _equal(init["id"], "legacy_default_v1", "model.init.id")
    _integer(init["seed"], "model.init.seed", 0)
    if init["seed"] > 2**32 - 1:
        raise ConfigError("model.init.seed: must fit the current NumPy seed range [0, 2**32-1]")


def _validate_algorithm(config: dict[str, Any], provenance: dict[str, Any]) -> None:
    algorithm = _object(config["algorithm"], "algorithm", ("id", "version", "params"), ("solver",))
    if algorithm["id"] not in ("supervised_bce", "admm_ratio_norm") or type(algorithm["version"]) is not int or algorithm["version"] != 1:
        raise ConfigError("algorithm: unsupported id/version; no fallback to another method")
    if algorithm["id"] == "supervised_bce":
        if "target" in config or "regularizer" in config or "solver" in algorithm:
            raise ConfigError("supervised_bce: target, regularizer and solver must be omitted")
        _object(algorithm["params"], "algorithm.params")
        config["target"], config["regularizer"] = None, None
        for field in ("target", "regularizer"):
            provenance[field] = {"source": "derived", "rule": "supervised_bce@1 has no regularization component"}
        return
    for component, identifier in (("target", "effective_gate"), ("regularizer", "ratio_norm")):
        if component not in config:
            raise ConfigError(f"{component}: required for admm_ratio_norm@1")
        _component(config[component], component, identifier)
    params = _object(algorithm["params"], "algorithm.params", ("C", "rho_init"))
    params["C"] = _number(params["C"], "algorithm.params.C", positive=True)
    params["rho_init"] = _number(params["rho_init"], "algorithm.params.rho_init", positive=True)
    if "solver" not in algorithm:
        raise ConfigError("algorithm.solver: required for admm_ratio_norm@1")
    solver = _object(algorithm["solver"], "algorithm.solver", ("id", "version", "numerical_profile"))
    _equal(solver["id"], "canonical_signed", "algorithm.solver.id")
    _equal(solver["version"], 1, "algorithm.solver.version")
    _equal(solver["numerical_profile"], "canonical_current_v1", "algorithm.solver.numerical_profile")
    _default(solver, "resolved_profile", {
        "root_tol": 1e-7, "certification_tol": 5e-6, "candidate_dtype": "float64",
    }, "algorithm.solver", provenance, "canonical_current_v1")


def _validate_training(training: dict[str, Any], admm: bool, provenance: dict[str, Any]) -> None:
    optional = ("batching", "rng_policy", "warmup_epochs", "lr_scheduler", "early_stopping")
    _object(training, "training", ("epochs", "batch_size", "optimizers"), optional)
    _integer(training["epochs"], "training.epochs")
    _integer(training["batch_size"], "training.batch_size")
    optimizers = _object(training["optimizers"], "training.optimizers", ("neural",))
    defaults = {
        "betas": [0.9, 0.999], "eps": 1e-8, "amsgrad": False,
        "weight_decay_by_role": {"network": 0.0, "gate": 0.0},
        "maximize": False, "foreach": None, "capturable": False,
        "differentiable": False, "fused": None,
    }
    path = "training.optimizers.neural"
    optimizer = _object(optimizers["neural"], path, ("id", "version", "lr"), defaults)
    _equal(optimizer["id"], "adam", f"{path}.id")
    _equal(optimizer["version"], 1, f"{path}.version")
    optimizer["lr"] = _number(optimizer["lr"], f"{path}.lr", positive=True)
    for key, value in defaults.items():
        _default(optimizer, key, value, path, provenance, "adam@1")
    betas = optimizer["betas"]
    if not isinstance(betas, list) or len(betas) != 2:
        raise ConfigError(f"{path}.betas: expected two numbers in [0,1)")
    optimizer["betas"] = [_number(beta, f"{path}.betas") for beta in betas]
    if any(beta >= 1 for beta in optimizer["betas"]):
        raise ConfigError(f"{path}.betas: values must be below 1")
    optimizer["eps"] = _number(optimizer["eps"], f"{path}.eps", positive=True)
    if type(optimizer["amsgrad"]) is not bool:
        raise ConfigError(f"{path}.amsgrad: expected a boolean")
    for key in ("maximize", "capturable", "differentiable"):
        _equal(optimizer[key], False, f"{path}.{key}")
    for key in ("foreach", "fused"):
        if optimizer[key] is not None and optimizer[key] is not False:
            raise ConfigError(f"{path}.{key}: this implementation supports only null or false")
    decay = _object(optimizer["weight_decay_by_role"], f"{path}.weight_decay_by_role", ("network", "gate"))
    for role, value in decay.items():
        amount = _number(value, f"{path}.weight_decay_by_role.{role}")
        decay[role] = amount
        if admm and amount != 0:
            raise ConfigError(f"{path}.weight_decay_by_role.{role}: admm_ratio_norm@1 requires zero weight_decay")
    _default(training, "batching", {}, "training", provenance, "training_v1")
    batching = _object(training["batching"], "training.batching", (), ("shuffle", "drop_last", "num_workers"))
    for key, value in (("shuffle", True), ("drop_last", False), ("num_workers", 0)):
        _default(batching, key, value, "training.batching", provenance, "training_v1")
        _equal(batching[key], value, f"training.batching.{key}")
    for key, value in (("rng_policy", "continue_initialization"), ("warmup_epochs", 0),
                       ("lr_scheduler", "none"), ("early_stopping", False)):
        _default(training, key, value, "training", provenance, "training_v1")
        _equal(training[key], value, f"training.{key}")


def _validate_evaluation(evaluation: dict[str, Any], provenance: dict[str, Any]) -> None:
    _object(evaluation, "evaluation", ("epoch_rule", "metrics"),
            ("readout", "k", "support_ref", "nonzero_only", "tie_break"))
    _equal(evaluation["epoch_rule"], "final", "evaluation.epoch_rule")
    metrics = evaluation["metrics"]
    if not isinstance(metrics, list) or not metrics or any(type(item) is not str for item in metrics):
        raise ConfigError("evaluation.metrics: expected a nonempty list")
    if len(set(metrics)) != len(metrics) or set(metrics) - {"recall_at_k", "binary_accuracy"}:
        raise ConfigError("evaluation.metrics: unsupported or duplicate metrics")
    if "support_ref" in evaluation:
        _string(evaluation["support_ref"], "evaluation.support_ref")
    if "recall_at_k" not in metrics:
        if any(key in evaluation for key in ("k", "nonzero_only", "tie_break", "support_ref")):
            raise ConfigError("evaluation: feature-selection fields are inapplicable to prediction-only metrics")
        if evaluation.get("readout") is not None:
            raise ConfigError("evaluation.readout: prediction-only evaluation must omit the readout")
        _default(evaluation, "readout", None, "evaluation", provenance, "binary_accuracy@1")
        return
    if "readout" not in evaluation or "k" not in evaluation:
        raise ConfigError("evaluation: recall_at_k requires explicit readout and k")
    _component(evaluation["readout"], "evaluation.readout", "abs_effective_gate")
    _integer(evaluation["k"], "evaluation.k")
    for key, value in (("nonzero_only", True), ("tie_break", "original_feature_index")):
        _default(evaluation, key, value, "evaluation", provenance, "abs_effective_gate@1")
        _equal(evaluation[key], value, f"evaluation.{key}")


def _validate_recording(recording: dict[str, Any], provenance: dict[str, Any]) -> None:
    _object(recording, "recording", ("output_dir",), ("checkpoint", "epoch_log"))
    _string(recording["output_dir"], "recording.output_dir")
    _default(recording, "epoch_log", True, "recording", provenance, "recording_v1")
    _equal(recording["epoch_log"], True, "recording.epoch_log")
    _default(recording, "checkpoint", {}, "recording", provenance, "recording_v1")
    checkpoint = _object(recording["checkpoint"], "recording.checkpoint", (),
                         ("every_epochs", "keep_last", "keep_initial", "keep_final"))
    for key, value in (("every_epochs", 5), ("keep_last", 2), ("keep_initial", True), ("keep_final", True)):
        _default(checkpoint, key, value, "recording.checkpoint", provenance, "recording_v1")
        if key == "every_epochs":
            _integer(checkpoint[key], f"recording.checkpoint.{key}")
        else:
            _equal(checkpoint[key], value, f"recording.checkpoint.{key}")


def resolve_config(mapping: Mapping[str, Any], *, preset: Mapping[str, Any] | None = None,
                   search_assignment: Mapping[str, Any] | None = None) -> ValidatedConfig:
    """Resolve one author job, with explicit preset/search ownership only."""
    if not isinstance(mapping, Mapping):
        raise ConfigError("config: expected an object")
    config, provenance, declarations = _expand_sources(_json_copy(mapping), preset, search_assignment)
    required = ("schema_version", "study_id", "question", "phase", "protocol_ref", "data", "model",
                "algorithm", "training", "evaluation", "runtime", "recording")
    _object(config, "config", required, ("target", "regularizer", "reference_values"))
    _equal(config["schema_version"], 1, "schema_version")
    for key in ("study_id", "question", "protocol_ref"):
        _string(config[key], key)
    if type(config["phase"]) is not str or config["phase"] not in ("development", "final", "diagnostic"):
        raise ConfigError("phase: unsupported phase")
    if "reference_values" in config and not isinstance(config["reference_values"], dict):
        raise ConfigError("reference_values: expected an object containing non-executable metadata")
    _validate_data(config["data"])
    _validate_model(config["model"], provenance)
    _validate_algorithm(config, provenance)
    _validate_training(config["training"], config["algorithm"]["id"] == "admm_ratio_norm", provenance)
    _validate_evaluation(config["evaluation"], provenance)
    runtime = _object(config["runtime"], "runtime", ("device", "profile"))
    if (type(runtime["device"]) is not str or type(runtime["profile"]) is not str or
            (runtime["device"], runtime["profile"]) not in (
                ("cpu", "cpu_reference_v1"), ("cuda:0", "cuda_reference_v1"))):
        raise ConfigError("runtime: unsupported device/profile pair; no auto selection or fallback")
    _validate_recording(config["recording"], provenance)
    leaves = _leaves(config)
    for declaration in declarations:
        _lookup(config, declaration)
        if declaration not in leaves:
            raise ConfigError(f"{declaration}: declarations must identify a leaf, not a whole component")
    provenance = {path: provenance[path] for path in leaves}
    return ValidatedConfig(_freeze(config), _freeze(provenance))


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"JSON duplicate key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ConfigError(f"JSON numbers must be finite: {value}")


def load_config(path: str | Path, *, preset: Mapping[str, Any] | None = None,
                search_assignment: Mapping[str, Any] | None = None) -> ValidatedConfig:
    """Read JSON, rejecting repeated keys before ordinary schema validation."""
    try:
        mapping = json.loads(Path(path).read_text(encoding="utf-8-sig"),
                             object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ConfigError(f"Cannot read configuration {path}: {error}") from error
    return resolve_config(mapping, preset=preset, search_assignment=search_assignment)


def seal_config(validated: ValidatedConfig, input_identity: Mapping[str, Any],
                actual_environment: Mapping[str, Any], *,
                implementation_identity: Mapping[str, Any] | None = None,
                job_identity: Mapping[str, Any] | None = None) -> ResolvedJobConfig:
    """Seal verified preparation records; does not claim to inspect their files.

    The caller must compute input/source hashes from the files actually loaded.
    Their syntactic validity, expected identity, and configuration compatibility
    are checked here. Saving the resulting object is the writer's responsibility.
    """
    if not isinstance(validated, ValidatedConfig):
        raise ConfigError("seal_config requires the result of resolve_config/load_config")
    config = validated.to_dict()
    inputs = _json_copy(input_identity, "input_identity")
    environment = _json_copy(actual_environment, "actual_environment")
    if not isinstance(inputs, dict) or "n_features" not in inputs or "input_sha256" not in inputs:
        raise ConfigError("input_identity requires n_features and input_sha256")
    p = _integer(inputs["n_features"], "input_identity.n_features")
    _hash(inputs["input_sha256"], "input_identity.input_sha256")
    if "train_sha256" in inputs:
        _hash(inputs["train_sha256"], "input_identity.train_sha256")
    expected = config["data"]["source"].get("expected_sha256")
    manifest = inputs.get("manifest")
    if manifest is not None:
        _object(manifest, "input_identity.manifest", ("sha256",), ("path",))
        _hash(manifest["sha256"], "input_identity.manifest.sha256")
    declared_input_hash = inputs["input_sha256"] if manifest is None else manifest["sha256"]
    if expected is not None and declared_input_hash != expected:
        raise ConfigError("input_identity: expected source hash does not match verified input")
    if "k" in config["evaluation"] and config["evaluation"]["k"] > p:
        raise ConfigError("evaluation.k must be <= input_identity.n_features")
    if not isinstance(environment, dict) or "device" not in environment:
        raise ConfigError("actual_environment.device: verified runtime device is required")
    if environment["device"] != config["runtime"]["device"]:
        raise ConfigError("actual_environment.device does not match requested device")
    if "train_dtype" in environment and environment["train_dtype"] != "float32":
        raise ConfigError("actual_environment.train_dtype: the selected reference profile requires float32")
    implementation = _json_copy({} if implementation_identity is None else implementation_identity, "implementation_identity")
    job = _json_copy({} if job_identity is None else job_identity, "job_identity")
    if not isinstance(implementation, dict) or not isinstance(job, dict):
        raise ConfigError("implementation_identity and job_identity must be generated objects")
    if "job_id" in job:
        raise ConfigError("job_identity.job_id is generated by seal_config, not supplied")
    mode = config["model"]["params"]["input_mode"]
    spec = {
        "id": config["model"]["id"], "version": config["model"]["version"],
        **config["model"]["params"], "n_features": p, "feature_axis": 1,
        "channels": ["x"] if mode == "raw" else ["x", "x_squared"],
        "input_ndim": 2 if mode == "raw" else 3, "output_shape": ["batch", 1],
        "train_dtype": "float32",
    }
    if "feature_layout" in inputs:
        layout = inputs["feature_layout"]
        if not isinstance(layout, dict):
            raise ConfigError("input_identity.feature_layout: expected an object")
        for key, expected_value in (("n_features", p), ("input_mode", mode), ("mode", mode),
                                     ("feature_axis", 1), ("channels", spec["channels"])):
            if key in layout and layout[key] != expected_value:
                raise ConfigError(f"input_identity.feature_layout.{key}: incompatible with model")
    if "original_feature_ids" in inputs:
        ids = inputs["original_feature_ids"]
        if not isinstance(ids, list) or len(ids) != p or any(type(item) is not int or item < 0 for item in ids) or len(set(ids)) != p:
            raise ConfigError("input_identity.original_feature_ids: expected p unique nonnegative integer IDs")
    computation_inputs = _json_copy(inputs)
    computation_inputs.pop("path", None)
    if computation_inputs.get("manifest") is not None:
        computation_inputs["manifest"].pop("path", None)
    compute = {key: config[key] for key in ("schema_version", "model", "target", "regularizer", "algorithm", "training", "runtime")}
    compute["data_transform"] = config["data"]["transform"]
    compute.update(input_identity=computation_inputs, actual_environment=environment, implementation_identity=implementation)
    training_hash = _digest(compute)
    job_key = {"study_id": config["study_id"], "phase": config["phase"], "training_hash": training_hash,
               "evaluation": config["evaluation"], "job_identity": job}
    generated = {
        "job_id": "job-" + _digest(job_key)[:20], "job_identity": job,
        "input_identity": inputs, "actual_environment": environment,
        "implementation_identity": implementation, "model_spec": spec,
    }
    provenance = _json_copy(validated.provenance)
    for path in _leaves(generated, "generated"):
        provenance[path] = {"source": "derived", "rule": "verified preparation or deterministic job expansion"}
    sealed = {"config": config, "generated": generated, "provenance": provenance, "training_hash": training_hash}
    return ResolvedJobConfig(_freeze(config), _freeze(generated), _freeze(provenance), training_hash, _digest(sealed))
