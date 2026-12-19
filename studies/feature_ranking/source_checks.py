"""Verify source hashes for current and pre-migration ranking runs."""

import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
PREVIOUS_LAYOUT = "fbf90bb478f0ffeb389c67ca0627c276815891b8"
LEGACY_SOURCES = {
    "src/effective_gate.py",
    "experiments/ranking_effective_gate.py",
    "src/lassoflexnet.py",
    "experiments/ranking_lassoflexnet.py",
}


def verify_source_hashes(sources, overrides=None):
    overrides = overrides or {}
    for name, expected in sources.items():
        if name in overrides:
            raw = overrides[name].read_bytes()
        elif name in LEGACY_SOURCES:
            raw = subprocess.check_output(
                ["git", "-c", f"safe.directory={ROOT.as_posix()}", "show", f"{PREVIOUS_LAYOUT}:{name}"],
                cwd=ROOT,
            )
        else:
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError(f"Recorded source path is outside the checkout: {name}")
            raw = path.read_bytes()

        lf = raw.replace(b"\r\n", b"\n")
        if expected not in {hashlib.sha256(data).hexdigest() for data in (raw, lf, lf.replace(b"\n", b"\r\n"))}:
            raise ValueError(f"Training source differs from recorded snapshot: {name}")
