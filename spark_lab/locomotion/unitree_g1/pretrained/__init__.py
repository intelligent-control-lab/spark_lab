"""Verify the G1 checkpoints bundled with SPARK Lab before training."""

import json
from pathlib import Path

from spark_lab.artifacts import file_sha256


def load_checkpoint(name, *, root=None):
    """Return the checkpoint path after verifying the weights and training record."""
    root = Path(root) if root is not None else Path(__file__).parent
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != "spark.locomotion_checkpoints.v1":
        raise ValueError("Unsupported locomotion checkpoint manifest")
    if name not in manifest["models"]:
        raise ValueError(f"Unknown locomotion checkpoint: {name}")
    directory = root / name
    for filename in ("checkpoint.pt", "result.json"):
        expected = manifest["models"][name]["files"][filename]
        path = directory / filename
        if path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
            raise ValueError(f"Training artifact checksum mismatch: {path}")
    return directory / "checkpoint.pt"
