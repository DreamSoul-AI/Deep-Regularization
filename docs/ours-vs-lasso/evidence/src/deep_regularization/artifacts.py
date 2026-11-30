"""Versioned, single-writer checkpoints committed by one atomic pointer.

Only this store's structured dictionaries/tensors are loaded, using PyTorch's
restricted weights-only loader. Algorithm owners validate their own payloads.
Process-interruption consistency is supported; power-loss durability and
multi-writer transactions are not claimed.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
from typing import Any, Mapping
import uuid

import numpy as np
import torch


FORMAT_VERSION = 1
RNG_VERSION = 1
_GENERATION = re.compile(r"epoch_[0-9]{6,}_[0-9a-f]{12}\Z")
_LOG_PATH = re.compile(r"logs/attempt_[0-9a-f]{32}\.jsonl\Z")


class CheckpointError(ValueError):
    """A checkpoint cannot be interpreted safely under the requested identity."""


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clone_tree(value: Any) -> Any:
    """Freeze a passive state without accepting arbitrary executable objects."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if value is None or type(value) in (str, int, float, bool, bytes):
        return value
    if isinstance(value, Mapping):
        if any(type(key) not in (str, int) for key in value):
            raise CheckpointError("unsupported serialized mapping key")
        result = {key: _clone_tree(item) for key, item in value.items()}
        if isinstance(value, OrderedDict):
            result = OrderedDict(result)
            if hasattr(value, "_metadata"):
                result._metadata = _clone_tree(value._metadata)
        return result
    if type(value) in (list, tuple):
        return type(value)(_clone_tree(item) for item in value)
    raise CheckpointError(f"unsupported serialized state type: {type(value).__name__}")


def _tree_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        metadata_equal = _tree_equal(getattr(left, "_metadata", None), getattr(right, "_metadata", None))
        return metadata_equal and left.keys() == right.keys() and all(_tree_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_tree_equal(a, b) for a, b in zip(left, right))
    return left == right


def _numpy_state() -> dict[str, Any]:
    algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return {"algorithm": algorithm, "keys": keys.tolist(), "position": int(position),
            "has_gauss": int(has_gauss), "cached_gauss": float(cached_gauss)}


def capture_rng(generators: Mapping[str, torch.Generator] | None = None) -> dict[str, Any]:
    """Capture global Python/NumPy/Torch and named Torch generators passively.

    An uninitialized CUDA runtime is not initialized merely to save a CPU run.
    Independent NumPy Generator objects are not used by the current trainer;
    future users must explicitly add their state before claiming exact resume.
    """
    named = {}
    for name, generator in (generators or {}).items():
        if not isinstance(name, str) or not isinstance(generator, torch.Generator):
            raise CheckpointError("named generators must map names to torch.Generator")
        named[name] = {"device": str(generator.device), "state": generator.get_state().clone()}
    cuda = [state.cpu().clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else []
    return {"format_version": RNG_VERSION, "python": random.getstate(), "numpy": _numpy_state(),
            "torch_cpu": torch.get_rng_state().clone(), "torch_cuda": cuda, "generators": named}


def restore_rng(saved: Mapping[str, Any], generators: Mapping[str, torch.Generator] | None = None) -> None:
    """Restore RNG only after the caller has reconstructed all training objects."""
    if saved.get("format_version") != RNG_VERSION:
        raise CheckpointError("unsupported RNG format version")
    required = {"format_version", "python", "numpy", "torch_cpu", "torch_cuda", "generators"}
    if set(saved) != required:
        raise CheckpointError("invalid RNG fields")
    supplied = dict(generators or {})
    if set(supplied) != set(saved["generators"]):
        raise CheckpointError("named generator identities do not match")
    for name, generator in supplied.items():
        if not isinstance(generator, torch.Generator) or str(generator.device) != saved["generators"][name]["device"]:
            raise CheckpointError(f"named generator device mismatch: {name}")
    cuda = saved["torch_cuda"]
    if cuda and (not torch.cuda.is_available() or len(cuda) != torch.cuda.device_count()):
        raise CheckpointError("CUDA RNG device count mismatch")
    np_state = saved["numpy"]
    # Validate Python/NumPy/CPU states on independent objects before mutation.
    python_probe = random.Random(0)
    python_probe.setstate(saved["python"])
    numpy_tuple = (np_state["algorithm"], np.asarray(np_state["keys"], dtype=np.uint32),
                   np_state["position"], np_state["has_gauss"], np_state["cached_gauss"])
    np.random.RandomState(0).set_state(numpy_tuple)
    torch.Generator(device="cpu").set_state(saved["torch_cpu"])
    random.setstate(saved["python"])
    np.random.set_state(numpy_tuple)
    torch.set_rng_state(saved["torch_cpu"])
    if cuda:
        torch.cuda.set_rng_state_all(cuda)
    for name, generator in supplied.items():
        generator.set_state(saved["generators"][name]["state"])


class CheckpointStore:
    """Save passive state at complete epoch boundaries, with explicit resume.

    ``load`` validates and returns state; it never reconstructs models or sets
    RNG. A loaded checkpoint starts a fresh log segment on the next append,
    preserving all original tails. A reopened existing store must call load
    before writing. ``initial`` and ``final`` are pinned in the atomic pointer.
    The trainer, not this class, decides the checkpoint interval.
    """

    def __init__(self, output_dir: str | Path, identity: Mapping[str, Any], keep_last: int = 2):
        if type(keep_last) is not int or keep_last < 1:
            raise CheckpointError("keep_last must be a positive integer")
        self.output_dir = Path(output_dir).resolve()
        self.checkpoints = self._inside("checkpoints")
        self.generations = self._inside("checkpoints/generations")
        self.pointer_path = self._inside("checkpoints/latest.json")
        self.identity = json.loads(_json_bytes(dict(identity)))
        self.identity_sha256 = _digest(_json_bytes(self.identity))
        self.keep_last = keep_last
        self._base_cursor = {"format_version": 1, "segments": [], "records": 0}
        self._active_segment: dict[str, Any] | None = None
        self._active_hash = None
        self._parent_id = None
        self._parent_epoch = -1
        self._lineage: list[dict[str, Any]] = []
        self._needs_load = self.pointer_path.exists()
        self._expected_pointer = self.pointer_path.read_bytes() if self.pointer_path.exists() else None

    def _inside(self, relative: str) -> Path:
        path = (self.output_dir / relative).resolve()
        try:
            path.relative_to(self.output_dir)
        except ValueError as exc:
            raise CheckpointError("artifact path escapes output directory") from exc
        return path

    def _read_pointer(self) -> dict[str, Any] | None:
        if not self.pointer_path.exists():
            return None
        try:
            value = json.loads(self.pointer_path.read_bytes())
        except (OSError, ValueError) as exc:
            raise CheckpointError("invalid checkpoint pointer") from exc
        if not isinstance(value, dict) or type(value.get("format_version")) is not int or value.get("format_version") != FORMAT_VERSION:
            raise CheckpointError("unsupported checkpoint pointer format")
        if value.get("identity") != self.identity:
            raise CheckpointError("checkpoint identity mismatch")
        retained = value.get("retained")
        if not isinstance(retained, list) or not retained:
            raise CheckpointError("invalid checkpoint retention list")
        entries = retained + [value[key] for key in ("initial", "final") if value.get(key)]
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"checkpoint_id", "manifest_sha256"}:
                raise CheckpointError("invalid pointer entry")
            self._entry_path(entry)
            if not re.fullmatch(r"[0-9a-f]{64}", str(entry["manifest_sha256"])):
                raise CheckpointError("invalid pointer manifest hash")
        if len({item["checkpoint_id"] for item in retained}) != len(retained):
            raise CheckpointError("duplicate checkpoint retention entry")
        expected_previous = retained[1] if len(retained) > 1 else None
        if value.get("current") != retained[0] or value.get("previous") != expected_previous:
            raise CheckpointError("pointer roles disagree with retention order")
        if value.get("final") and value["final"] != value["current"]:
            raise CheckpointError("final pointer must refer to current checkpoint")
        return value

    def _assert_writable(self) -> None:
        if self._needs_load:
            raise CheckpointError("existing output requires explicit load before writing")
        actual = self.pointer_path.read_bytes() if self.pointer_path.exists() else None
        if actual != self._expected_pointer:
            raise CheckpointError("checkpoint pointer changed; another writer may be active")
        pointer = self._read_pointer()
        if pointer and pointer.get("final"):
            raise CheckpointError("final run is closed; use a new run for further training")

    def _cursor(self) -> dict[str, Any]:
        cursor = copy.deepcopy(self._base_cursor)
        if self._active_segment is not None:
            cursor["segments"].append(copy.deepcopy(self._active_segment))
            cursor["records"] += self._active_segment["records"]
        return cursor

    def append_log(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Append one JSON record without consuming any training random stream."""
        self._assert_writable()
        payload = _json_bytes(dict(record))
        if self._active_segment is None:
            relative = f"logs/attempt_{uuid.uuid4().hex}.jsonl"
            path = self._inside(relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb"):
                pass
            self._active_segment = {"path": relative, "bytes": 0, "records": 0, "sha256": _digest(b"")}
            self._active_hash = hashlib.sha256()
        path = self._inside(self._active_segment["path"])
        if path.stat().st_size != self._active_segment["bytes"]:
            raise CheckpointError("active log length changed outside the writer")
        with path.open("ab") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        self._active_hash.update(payload)
        self._active_segment["bytes"] += len(payload)
        self._active_segment["records"] += 1
        self._active_segment["sha256"] = self._active_hash.hexdigest()
        return self._cursor()

    def _verify_logs(self, cursor: Mapping[str, Any]) -> list[dict[str, Any]]:
        if cursor.get("format_version") != 1 or not isinstance(cursor.get("segments"), list):
            raise CheckpointError("unsupported log cursor format")
        records = []
        seen_paths = set()
        for segment in cursor["segments"]:
            relative = segment.get("path", "")
            if not isinstance(relative, str) or not _LOG_PATH.fullmatch(relative) or relative in seen_paths:
                raise CheckpointError("invalid or duplicated log path")
            seen_paths.add(relative)
            length = segment.get("bytes")
            count = segment.get("records")
            if type(length) is not int or length < 0 or type(count) is not int or count < 0:
                raise CheckpointError("invalid log cursor length")
            try:
                with self._inside(relative).open("rb") as stream:
                    prefix = stream.read(length)
            except OSError as exc:
                raise CheckpointError("committed log file is missing") from exc
            if len(prefix) != length:
                raise CheckpointError("committed log prefix is truncated")
            if _digest(prefix) != segment.get("sha256"):
                raise CheckpointError("committed log prefix hash mismatch")
            if prefix and not prefix.endswith(b"\n"):
                raise CheckpointError("log cursor ends within a record")
            try:
                rows = [json.loads(line) for line in prefix.splitlines()]
            except ValueError as exc:
                raise CheckpointError("invalid committed log JSON") from exc
            if len(rows) != count or any(not isinstance(row, dict) for row in rows):
                raise CheckpointError("log record count or type mismatch")
            records.extend(rows)
        if type(cursor.get("records")) is not int or len(records) != cursor["records"]:
            raise CheckpointError("total log record count mismatch")
        return records

    def _entry_path(self, entry: Mapping[str, Any]) -> Path:
        checkpoint_id = entry.get("checkpoint_id", "")
        if not isinstance(checkpoint_id, str) or not _GENERATION.fullmatch(checkpoint_id):
            raise CheckpointError("invalid checkpoint generation path")
        return self._inside(f"checkpoints/generations/{checkpoint_id}")

    def _read_entry(self, entry: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        folder = self._entry_path(entry)
        try:
            relative = folder.relative_to(self.output_dir).as_posix()
            manifest_bytes = self._inside(f"{relative}/manifest.json").read_bytes()
            if _digest(manifest_bytes) != entry.get("manifest_sha256"):
                raise CheckpointError("manifest hash mismatch")
            manifest = json.loads(manifest_bytes)
            if not isinstance(manifest, dict) or type(manifest.get("format_version")) is not int or manifest.get("format_version") != FORMAT_VERSION:
                raise CheckpointError("unsupported manifest format")
            if manifest.get("checkpoint_id") != entry["checkpoint_id"]:
                raise CheckpointError("manifest checkpoint identity mismatch")
            if manifest.get("identity_sha256") != self.identity_sha256:
                raise CheckpointError("manifest run identity mismatch")
            if manifest.get("created_kind") not in {"initial", "periodic", "final"}:
                raise CheckpointError("unknown manifest checkpoint kind")
            state_path = self._inside(f"{relative}/state.pt")
            state_bytes = state_path.read_bytes()
            if len(state_bytes) != manifest.get("state_bytes") or _digest(state_bytes) != manifest.get("state_sha256"):
                raise CheckpointError("state file size or hash mismatch")
            self._verify_logs(manifest["log_commit"])
            saved = torch.load(state_path, map_location="cpu", weights_only=True)
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(f"cannot read structured checkpoint: {exc}") from exc
        if not isinstance(saved, dict) or type(saved.get("format_version")) is not int or saved.get("format_version") != FORMAT_VERSION:
            raise CheckpointError("unsupported state format")
        if saved.get("identity") != self.identity:
            raise CheckpointError("state identity mismatch")
        if saved.get("log_commit") != manifest["log_commit"]:
            raise CheckpointError("state and manifest log_commit mismatch")
        self._validate_progress(saved, manifest["completed_epochs"], manifest["created_kind"])
        _clone_tree(saved)
        return saved, manifest

    @staticmethod
    def _validate_progress(state: Mapping[str, Any], completed_epochs: int, kind: str) -> None:
        if type(completed_epochs) is not int or completed_epochs < 0:
            raise CheckpointError("completed_epochs must be a nonnegative integer")
        progress = state.get("progress", {})
        if progress.get("completed_epochs") != completed_epochs or type(progress.get("completed_epochs")) is not int:
            raise CheckpointError("state completed_epochs does not match the requested boundary")
        boundary = "before_training" if kind == "initial" else "epoch_end_after_all_updates"
        if progress.get("boundary") != boundary:
            raise CheckpointError("checkpoint boundary is not a complete algorithm boundary")
        if kind == "initial" and completed_epochs != 0:
            raise CheckpointError("initial checkpoint must have completed_epochs=0")
        counts = progress.get("update_counts", {})
        if not isinstance(counts, Mapping) or any(type(v) is not int or v < 0 for v in counts.values()):
            raise CheckpointError("invalid optimizer update counts")

    def _select(self, which: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if which not in {"latest", "previous", "initial", "final"}:
            raise CheckpointError("unknown checkpoint role")
        pointer = self._read_pointer()
        role = "current" if which == "latest" else which
        if pointer is None or not pointer.get(role):
            raise CheckpointError(f"checkpoint role is unavailable: {which}")
        return pointer, pointer[role]

    def load(self, which: str = "latest") -> dict[str, Any]:
        """Validate one explicit role and prepare a new attempt; never fallback."""
        pointer, entry = self._select(which)
        saved, manifest = self._read_entry(entry)
        self._base_cursor = copy.deepcopy(saved["log_commit"])
        self._active_segment = None
        self._active_hash = None
        self._parent_id = entry["checkpoint_id"]
        self._parent_epoch = manifest["completed_epochs"]
        index = next((i for i, item in enumerate(pointer["retained"]) if item == entry), None)
        self._lineage = copy.deepcopy(pointer["retained"][index:] if index is not None else [entry])
        self._needs_load = False
        self._expected_pointer = self.pointer_path.read_bytes()
        return saved

    def history(self, which: str = "latest") -> list[dict[str, Any]]:
        """Return only the chosen checkpoint's committed logical log history."""
        _, entry = self._select(which)
        saved, _ = self._read_entry(entry)
        return self._verify_logs(saved["log_commit"])

    def verify_history(self, which: str = "latest") -> dict[str, Any]:
        _, entry = self._select(which)
        saved, manifest = self._read_entry(entry)
        return {"checkpoint_id": entry["checkpoint_id"], "completed_epochs": manifest["completed_epochs"],
                "records": saved["log_commit"]["records"], "segments": len(saved["log_commit"]["segments"]),
                "status": "verified"}

    def _fault_point(self, stage: str) -> None:
        """Internal interruption seam for tests; no production side effects."""

    @staticmethod
    def _write_new(path: Path, data: bytes) -> None:
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())

    def _commit_pointer(self, pointer: Mapping[str, Any]) -> None:
        self._assert_writable()
        payload = _json_bytes(pointer)
        temporary = self.checkpoints / f".latest_{uuid.uuid4().hex}.tmp"
        self._write_new(temporary, payload)
        self._fault_point("before_commit")
        os.replace(temporary, self.pointer_path)
        self._expected_pointer = payload
        self._fault_point("after_commit")

    def _prune(self, candidates: list[dict[str, Any]], new: Mapping[str, Any]) -> None:
        keep = {entry["checkpoint_id"] for entry in new["retained"]}
        keep.update(new[key]["checkpoint_id"] for key in ("initial", "final") if new.get(key))
        for entry in candidates:
            if entry["checkpoint_id"] not in keep:
                folder = self._entry_path(entry)
                # The checked absolute path must remain within this store.
                folder.relative_to(self.generations.resolve())
                if folder.exists():
                    shutil.rmtree(folder)

    def save(self, state: Mapping[str, Any], completed_epochs: int,
             kind: str = "periodic") -> str:
        """Commit a complete boundary; callers decide when five epochs elapsed."""
        if kind not in {"initial", "periodic", "final"}:
            raise CheckpointError("unsupported checkpoint kind")
        self._assert_writable()
        self._validate_progress(state, completed_epochs, kind)
        if "randomness" not in state:
            raise CheckpointError("checkpoint requires explicitly captured randomness")
        if "format_version" in state and state["format_version"] != FORMAT_VERSION:
            raise CheckpointError("unsupported input state format")
        if "identity" in state and state["identity"] != self.identity:
            raise CheckpointError("input state identity mismatch")
        frozen = _clone_tree(dict(state))
        frozen.update(format_version=FORMAT_VERSION, identity=copy.deepcopy(self.identity), log_commit=self._cursor())
        self._verify_logs(frozen["log_commit"])
        old = self._read_pointer()
        if kind == "initial" and old is not None:
            raise CheckpointError("initial checkpoint already exists")
        if completed_epochs < self._parent_epoch:
            raise CheckpointError("completed_epochs moved behind the loaded parent")
        if old and old.get("final"):
            raise CheckpointError("final run is closed; use a new run for further training")

        if old and completed_epochs == self._parent_epoch:
            current, _ = self._read_entry(old["current"])
            if kind != "final" or not _tree_equal(current, frozen):
                raise CheckpointError("same-epoch save must reuse an identical final state")
            new = copy.deepcopy(old)
            new["final"] = copy.deepcopy(old["current"])
            self._commit_pointer(new)
            return old["current"]["checkpoint_id"]

        checkpoint_id = f"epoch_{completed_epochs:06d}_{uuid.uuid4().hex[:12]}"
        folder = self._inside(f"checkpoints/generations/{checkpoint_id}")
        folder.mkdir(parents=True, exist_ok=False)
        state_path = folder / "state.pt"
        with state_path.open("xb") as stream:
            torch.save(frozen, stream)
            stream.flush()
            os.fsync(stream.fileno())
        self._fault_point("state_written")
        state_bytes = state_path.read_bytes()
        manifest = {"format_version": FORMAT_VERSION, "checkpoint_id": checkpoint_id,
                    "parent_checkpoint_id": self._parent_id, "created_kind": kind,
                    "completed_epochs": completed_epochs, "identity_sha256": self.identity_sha256,
                    "state_sha256": _digest(state_bytes), "state_bytes": len(state_bytes),
                    "log_commit": frozen["log_commit"]}
        manifest_bytes = _json_bytes(manifest)
        self._write_new(folder / "manifest.json", manifest_bytes)
        self._fault_point("manifest_written")
        entry = {"checkpoint_id": checkpoint_id, "manifest_sha256": _digest(manifest_bytes)}
        self._read_entry(entry)
        # An explicit previous/initial resume starts a new logical branch.
        # Abandoned generations remain untouched, like uncommitted crash files.
        retained = [entry] + self._lineage
        retained = retained[:self.keep_last]
        new = {"format_version": FORMAT_VERSION, "identity": copy.deepcopy(self.identity),
               "current": entry, "previous": retained[1] if len(retained) > 1 else None,
               "initial": entry if kind == "initial" else (old.get("initial") if old else None),
               "final": entry if kind == "final" else None, "retained": retained}
        self._commit_pointer(new)
        self._parent_id = checkpoint_id
        self._parent_epoch = completed_epochs
        self._prune(self._lineage, new)
        self._lineage = copy.deepcopy(retained)
        return checkpoint_id
