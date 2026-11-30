"""Verify local or AutoDL software before preparing the declared scientific study."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import site
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET


SOURCE_ROOT = Path(__file__).resolve().parents[2]
PINNED = {"numpy": "2.2.6", "scipy": "1.15.3", "torch": "2.5.1+cu121",
          "scikit-learn": "1.7.2", "lassonet": "0.0.20", "pytest": "9.0.3"}
PROTOCOL = "docs/plans/PLAN_20261028_PARAMETER_LASSONET_V1.md"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def hashes(paths):
    return {path.relative_to(SOURCE_ROOT).as_posix(): sha(path) for path in sorted(paths)}


def source_hashes():
    paths = list((SOURCE_ROOT / "src/deep_regularization").rglob("*.py"))
    paths += list((SOURCE_ROOT / "experiments/deep_regularization").glob("*.py"))
    paths += [SOURCE_ROOT / PROTOCOL, SOURCE_ROOT / "pyproject.toml"]
    return hashes(paths)


def test_hashes():
    paths = list((SOURCE_ROOT / "tests/deep_regularization").rglob("*.py"))
    paths += list((SOURCE_ROOT / "tests/study").rglob("*.py"))
    paths += [path for path in (SOURCE_ROOT / "tests/fixtures/deep_regularization").rglob("*")
              if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"]
    return hashes(paths)


def verify_bundle():
    manifest_path = SOURCE_ROOT / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or not manifest.get("files"):
        raise ValueError("invalid bundle manifest")
    for name, record in manifest["files"].items():
        path = (SOURCE_ROOT / name).resolve()
        if (not path.is_relative_to(SOURCE_ROOT) or path.is_symlink()
                or not path.is_file() or sha(path) != record["sha256"]
                or path.stat().st_size != record["bytes"]):
            raise ValueError(f"bundle file identity differs: {name}")
    return sha(manifest_path)


def read_junit(path):
    cases = list(ET.parse(path).getroot().iter("testcase"))
    failures = sum(case.find("failure") is not None for case in cases)
    errors = sum(case.find("error") is not None for case in cases)
    skipped = sum(case.find("skipped") is not None for case in cases)
    return {"collected": len(cases), "passed": len(cases) - failures - errors - skipped,
            "failures": failures, "errors": errors, "skipped": skipped}


def child_environment(execution_target):
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    if execution_target == "autodl":
        environment["PYTHONNOUSERSITE"] = "1"
    return environment


def module_locations():
    locations = {}
    for name in ("numpy", "scipy", "torch", "sklearn", "lassonet", "pytest"):
        try:
            specification = importlib.util.find_spec(name)
            locations[name] = specification.origin if specification else None
        except (ImportError, ValueError):
            locations[name] = None
    return locations


def run(output, execution_target="autodl"):
    if execution_target not in {"local", "autodl"}:
        raise ValueError("execution_target must be local or autodl")
    output = Path(output).resolve()
    runtime = (SOURCE_ROOT / ".runtime").resolve()
    if not output.is_relative_to(runtime):
        raise ValueError("preflight evidence must be inside this source tree's .runtime directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("preflight evidence already exists; use a new output directory")
    junit_path, log_path = output.parent / "pytest.xml", output.parent / "pytest.log"
    if junit_path.exists() or log_path.exists():
        raise FileExistsError("preflight logs already exist; use a new output directory")
    started = time.monotonic()
    result = {"schema": 1, "status": "running", "source_root": str(SOURCE_ROOT),
              "execution_target": execution_target,
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "python": {"version": platform.python_version(), "full_version": sys.version,
                         "version_info": list(sys.version_info[:3]), "executable": str(Path(sys.executable).resolve()),
                         "platform": platform.system(), "platform_detail": platform.platform(),
                         "site_policy": {"python_no_user_site_env": os.environ.get("PYTHONNOUSERSITE"),
                                         "no_user_site_flag": sys.flags.no_user_site,
                                         "enable_user_site": site.ENABLE_USER_SITE},
                         "sys_path": list(sys.path)},
              "tests": {"collected": 0, "passed": 0, "failures": 0, "errors": 0, "skipped": 0,
                        "returncode": None, "junit_path": junit_path.name, "log_path": log_path.name}}
    write_json(output, result)
    try:
        if sys.version_info[:2] != (3, 10):
            raise RuntimeError("study preflight requires Python 3.10")
        if execution_target == "autodl" and platform.system() != "Linux":
            raise RuntimeError("AutoDL preflight requires Linux; local Windows results cannot authorize it")
        if execution_target == "local" and platform.system() not in {"Windows", "Linux"}:
            raise RuntimeError("local preflight requires Windows or Linux")
        result["packages"] = {name: importlib.metadata.version(name) for name in PINNED}
        result["module_locations"] = module_locations()
        if result["packages"] != PINNED:
            raise RuntimeError(f"runtime versions differ from pinned setup: {result['packages']}")
        result["bundle_manifest_sha256"] = verify_bundle() if execution_target == "autodl" else None
        result["source_hashes"], result["test_hashes"] = source_hashes(), test_hashes()
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] != ":4096:8":
            raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be :4096:8")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no CPU fallback for current-method jobs")
        free, total = torch.cuda.mem_get_info(0)
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            driver = None
        result["cuda"] = {"available": True, "free_bytes": free, "total_bytes": total,
                          "name": torch.cuda.get_device_name(0), "runtime": torch.version.cuda,
                          "cudnn": torch.backends.cudnn.version(), "driver": driver}
        if free < 2048 * 1024**2:
            raise RuntimeError("CUDA has less than 2048 MiB free")
        command = [sys.executable, "-u", "-B", "-m", "pytest", "tests/deep_regularization", "tests/study", "-q",
                   "-p", "no:cacheprovider", "--junitxml", str(junit_path)]
        result["tests"]["command"] = command
        write_json(output, result)
        environment = child_environment(execution_target)
        result["tests"]["python_no_user_site_env"] = environment.get("PYTHONNOUSERSITE")
        with log_path.open("x", encoding="utf-8") as stream:
            completed = subprocess.run(command, cwd=SOURCE_ROOT, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, check=False)
            stream.flush()
            os.fsync(stream.fileno())
        result["tests"]["returncode"] = completed.returncode
        result["tests"]["log_sha256"] = sha(log_path)
        if junit_path.exists():
            result["tests"].update(read_junit(junit_path), junit_sha256=sha(junit_path))
        tests = result["tests"]
        if (completed.returncode != 0 or tests["collected"] == 0
                or any(tests[key] for key in ("failures", "errors", "skipped"))):
            raise RuntimeError("software verification requires all collected tests passing and zero skipped tests")
        if result["source_hashes"] != source_hashes() or result["test_hashes"] != test_hashes():
            raise RuntimeError("source or test files changed during software verification")
        if execution_target == "autodl" and result["bundle_manifest_sha256"] != verify_bundle():
            raise RuntimeError("bundle manifest changed during software verification")
        result["status"] = "passed"
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc())
    finally:
        result.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic() - started)
        write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-target", "--target", choices=("local", "autodl"), default="autodl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or SOURCE_ROOT / f".runtime/{args.execution_target}_preflight/software_verification.json"
    result = run(output, execution_target=args.execution_target)
    print(json.dumps({"status": result["status"], "execution_target": args.execution_target,
                      "evidence": str(output.resolve()),
                      "tests": result["tests"], "error": result.get("error")}, indent=2))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
