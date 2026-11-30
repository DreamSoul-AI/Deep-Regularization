"""Explicit dispatch; new algorithms have separate classes and state versions."""
from .admm import ADMMRatioNorm
from .supervised import SupervisedBCE


def build_algorithm(model, algorithm_config, training_config):
    if algorithm_config["version"] != 1:
        raise ValueError("unsupported algorithm version")
    name = algorithm_config["id"]
    if name == "admm_ratio_norm":
        return ADMMRatioNorm(model, algorithm_config, training_config)
    if name == "supervised_bce":
        return SupervisedBCE(model, algorithm_config, training_config)
    raise ValueError(f"unsupported algorithm: {name}")


__all__ = ["build_algorithm", "ADMMRatioNorm", "SupervisedBCE"]
