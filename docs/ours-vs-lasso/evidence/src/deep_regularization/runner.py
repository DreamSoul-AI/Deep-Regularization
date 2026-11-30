"""One declared job: prepare, seal, train, commit, audit, then evaluate."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import time
import uuid

import numpy as np
import scipy
import torch

from .artifacts import CheckpointStore, restore_rng
from .config import load_config, seal_config
from .data import file_sha256, load_input
from .evaluation import binary_accuracy, evaluate_features
from .models import build_initialized_model
from .readouts import abs_effective_gate
from .training import build_algorithm


def write_json(path: Path, value) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    # Windows readers/scanners can briefly deny replacement. Retry publication
    # of this already-synced payload only; never repeat a training update.
    delays = (0.05, 0.1, 0.2, 0.4, 0.8)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(temporary, path)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == len(delays):
                # Preserve the temporary payload and original exception for
                # diagnosis when the bounded publication attempts fail.
                raise
            time.sleep(delays[attempt])


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def implementation_identity():
    root = Path(__file__).parent
    return {"package": "deep_regularization", "version": "0.1.0",
            "sources": {p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(root.rglob("*.py"))}}


def configure_runtime(config: dict) -> dict:
    cpu = config == {"device": "cpu", "profile": "cpu_reference_v1"}
    cuda = config == {"device": "cuda:0", "profile": "cuda_reference_v1"}
    if not cpu and not cuda:
        raise ValueError("device must match an explicit supported runtime profile")
    if cuda:
        workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if workspace != ":4096:8":
            raise ValueError("cuda_reference_v1 requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
        if not torch.cuda.is_available():
            raise ValueError("requested CUDA device is unavailable; no CPU fallback")
        if torch.cuda.mem_get_info(0)[0] < 2048 * 1024**2:
            raise RuntimeError("CUDA device has less than 2048 MiB free; no automatic retry")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    environment = {"device": config["device"], "profile": config["profile"], "train_dtype": "float32",
            "python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "torch": str(torch.__version__),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "num_threads": torch.get_num_threads(), "num_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "float32_matmul_precision": torch.get_float32_matmul_precision()}
    if cuda:
        environment["cuda"] = {"runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                                "device_name": torch.cuda.get_device_name(0),
                                "capability": list(torch.cuda.get_device_capability(0)),
                                "workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                                "matmul_tf32": False, "cudnn_tf32": False,
                                "cudnn_deterministic": True, "cudnn_benchmark": False}
    return environment


@contextmanager
def _run_lock(output: Path):
    path = output / "run.lock"
    token = uuid.uuid4().hex
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "token": token}, stream)
    try:
        yield
    finally:
        if path.exists() and read_json(path).get("token") == token:
            path.unlink()


def _checkpoint_identity(envelope: dict, resolved_path: Path) -> dict:
    return {"training_hash": envelope["training_hash"], "job_id": envelope["generated"]["job_id"],
            "resolved_config_sha256": file_sha256(resolved_path)}


def _evaluate(model, data, evaluation):
    result = {}
    if "recall_at_k" in evaluation["metrics"]:
        scores = abs_effective_gate(model, data.original_feature_ids)
        result.update(evaluate_features(scores, evaluation["k"], data.support))
        result["scores_in_model_order"] = scores.values.tolist()
        result["original_feature_ids"] = list(scores.original_feature_ids)
    if "binary_accuracy" in evaluation["metrics"]:
        result["binary_accuracy"] = binary_accuracy(model, data.x, data.y)
    return result


def run_job(config_path: str | Path, *, resume: str | None = None,
            stop_after: int | None = None, preset: dict | None = None,
            search_assignment: dict | None = None) -> dict:
    """Run one explicit fixed job. stop_after is a controlled epoch boundary pause.

    Existing results require an explicit resume role; no retry or fallback is
    automatic. A process-kill may leave run.lock: verify that its PID has ended
    before explicitly removing that stale lock. This function never clears it.
    """
    config_path = Path(config_path).resolve()
    validated = load_config(config_path, preset=preset, search_assignment=search_assignment)
    config = validated.to_dict()
    environment = configure_runtime(config["runtime"])
    data = load_input(config["data"], input_mode=config["model"]["params"]["input_mode"],
                      base_dir=config_path.parent, support_ref=config["evaluation"].get("support_ref"))
    if "recall_at_k" in config["evaluation"]["metrics"] and data.evaluation.support is None:
        raise ValueError("recall_at_k requires NPZ support or evaluation.support_ref before training")
    if "binary_accuracy" in config["evaluation"]["metrics"] and not len(data.evaluation.y):
        raise ValueError("binary_accuracy requires a test split before training")
    sealed = seal_config(validated, data.identity, environment,
                         implementation_identity=implementation_identity())
    envelope = sealed.to_dict()
    output = (config_path.parent / config["recording"]["output_dir"]).resolve()
    total_epochs = config["training"]["epochs"]
    if stop_after is not None and (type(stop_after) is not int or not 0 < stop_after <= total_epochs):
        raise ValueError("stop_after must be a positive completed epoch within the declared budget")
    if resume not in (None, "latest", "previous", "initial", "final"):
        raise ValueError("unsupported resume checkpoint role")
    resolved_path = output / "resolved_config.json"
    if resume is None:
        output.mkdir(parents=True, exist_ok=False)
    elif not resolved_path.is_file():
        raise ValueError("resume requires an existing resolved configuration")
    with _run_lock(output):
        if resume is None:
            write_json(resolved_path, envelope)
            original = envelope
        else:
            original = read_json(resolved_path)
            if (original["training_hash"] != envelope["training_hash"]
                    or original["generated"]["job_id"] != envelope["generated"]["job_id"]):
                raise ValueError("configuration/input/source/environment identity differs; exact resume refused")
        identity = _checkpoint_identity(original, resolved_path)
        store = CheckpointStore(output, identity, keep_last=config["recording"]["checkpoint"]["keep_last"])
        if resume in ("previous", "initial"):
            pointer = read_json(output / "checkpoints/latest.json")
            if pointer.get("final") is not None:
                raise ValueError("completed run is closed; use latest/final for reporting or declare a new run")
        resume_state = store.load(resume) if resume is not None else None
        if (resume_state is not None and stop_after is not None
                and stop_after <= resume_state["progress"]["completed_epochs"]):
            raise ValueError("stop_after must be later than the loaded checkpoint")
        model, init_record = build_initialized_model(config["model"], data.identity["n_features"],
                                                     device=config["runtime"]["device"])
        algorithm = build_algorithm(model, config["algorithm"], config["training"])
        try:
            if resume is None:
                write_json(output / "initialization.json", init_record)
                store.save(algorithm.snapshot(), 0, kind="initial")
            else:
                state = resume_state
                algorithm.restore(state)
                algorithm.validate_data_progress(data.identity["n_train"])
                restore_rng(state["randomness"])
                # Each attempt records its requested recording settings while
                # the original immutable resolved configuration stays intact.
                attempts = output / "attempts"
                attempts.mkdir(exist_ok=True)
                write_json(attempts / f"{uuid.uuid4().hex}.json", {
                    "resume_role": resume, "completed_epochs": algorithm.completed_epochs,
                    "resolved_config": envelope})
            write_json(output / "run_status.json", {"status": "running", "completed_epochs": algorithm.completed_epochs,
                                                       "total_epochs": total_epochs})
            every = config["recording"]["checkpoint"]["every_epochs"]
            while algorithm.completed_epochs < total_epochs:
                row = algorithm.run_epoch(data.train.x, data.train.y)
                store.append_log(row)
                epoch = algorithm.completed_epochs
                if epoch == total_epochs:
                    store.save(algorithm.snapshot(), epoch, kind="final")
                elif epoch % every == 0 or epoch == stop_after:
                    store.save(algorithm.snapshot(), epoch)
                if epoch == stop_after and epoch < total_epochs:
                    status = {"status": "paused", "completed_epochs": epoch, "total_epochs": total_epochs}
                    write_json(output / "run_status.json", status)
                    return status
                write_json(output / "run_status.json", {"status": "running", "completed_epochs": epoch,
                                                           "total_epochs": total_epochs})
            # A completed final checkpoint can be explicitly reloaded to finish
            # reporting after an interrupted audit, without doing more training.
            final = store.load("final")
            initial_store = CheckpointStore(output, identity, keep_last=2)
            initial = initial_store.load("initial")
            rows = store.history("final")
            from .audit import audit_training
            audit = audit_training(initial, final, rows, config["training"], n_train=data.identity["n_train"],
                                   algorithm_config=config["algorithm"], runtime_device=config["runtime"]["device"])
            algorithm.restore(final)
            restore_rng(final["randomness"])
            evaluation = _evaluate(model, data.evaluation, config["evaluation"])
            result = {"status": "complete_audited", "completed_epochs": total_epochs,
                      "total_epochs": total_epochs, "training_hash": envelope["training_hash"],
                      "evaluation": evaluation, "audit": audit}
            write_json(output / "audit.json", audit)
            write_json(output / "result.json", result)
            pointer = read_json(output / "checkpoints/latest.json")
            write_json(output / "completion.json", {"final_checkpoint_id": pointer["final"]["checkpoint_id"],
                                                     "result_sha256": file_sha256(output / "result.json"),
                                                     "audit_sha256": file_sha256(output / "audit.json")})
            _write_report(output, original, result)
            write_json(output / "run_status.json", result)
            return result
        except Exception as error:
            write_json(output / "run_status.json", {"status": "failed", "completed_epochs": algorithm.completed_epochs,
                                                       "total_epochs": total_epochs, "error_type": type(error).__name__,
                                                       "error": str(error), "automatic_retry": False})
            raise


def _write_report(output: Path, config_envelope: dict, result: dict) -> None:
    config = config_envelope["config"]
    lines = [f"# {config['study_id']}", "", config["question"], "",
             f"- 状态：{result['status']}", f"- 算法：{config['algorithm']['id']} v{config['algorithm']['version']}",
             f"- 完成轮数：{result['completed_epochs']}",
             "- 评价时点：最后一轮；未根据真支撑选择轮数。", "",
             "| 指标 | 值 |", "|---|---|"]
    for key in ("recall_at_k", "binary_accuracy", "selected_count"):
        if key in result["evaluation"]:
            lines.append(f"| {key} | {result['evaluation'][key]} |")
    lines += ["", "配置与输入身份见 [resolved_config.json](resolved_config.json)；",
              "状态审计见 [audit.json](audit.json)，完整读出见 [result.json](result.json)。", "",
              "本文件描述单个任务；结果不代表跨数据集或跨算法的性能结论。", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def report_run(output: str | Path) -> dict:
    """Verify committed final files and regenerate prose from saved results."""
    output = Path(output).resolve()
    if not (output / "result.json").exists():
        raise ValueError("run has no complete audited final result")
    envelope = read_json(output / "resolved_config.json")
    identity = _checkpoint_identity(envelope, output / "resolved_config.json")
    store = CheckpointStore(output, identity, keep_last=2)
    final = store.load("final")
    initial = CheckpointStore(output, identity, keep_last=2).load("initial")
    from .audit import audit_training
    audit = audit_training(initial, final, store.history("final"), envelope["config"]["training"],
                           n_train=envelope["generated"]["input_identity"]["n_train"],
                           algorithm_config=envelope["config"]["algorithm"],
                           runtime_device=envelope["config"]["runtime"]["device"])
    completion = read_json(output / "completion.json")
    pointer = read_json(output / "checkpoints/latest.json")
    if (completion["final_checkpoint_id"] != pointer["final"]["checkpoint_id"]
            or completion["result_sha256"] != file_sha256(output / "result.json")
            or completion["audit_sha256"] != file_sha256(output / "audit.json")):
        raise ValueError("completion/result/audit hashes disagree with committed final state")
    result = read_json(output / "result.json")
    if (result.get("status") != "complete_audited" or result["training_hash"] != envelope["training_hash"]
            or result["completed_epochs"] != final["progress"]["completed_epochs"] or result["audit"] != audit):
        raise ValueError("saved result does not match the complete audited final state")
    _write_report(output, envelope, result)
    return result
