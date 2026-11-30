"""Verify transported lightweight evidence; never train or load a checkpoint."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
manifest=json.loads((root/"export-manifest.json").read_text(encoding="utf-8"))
for name,digest in manifest["files"].items():
    path=(root/name).resolve()
    if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError(f"Export differs: {name}")
print(json.dumps(dict(status="verified_lightweight_export",studies=manifest["studies"],files=len(manifest["files"]),
    full_checkpoint_replay=False),indent=2))
