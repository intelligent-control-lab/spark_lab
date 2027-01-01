"""Lab checkpoints must correspond to the ONNX actors deployed by SPARK."""

import json
import shutil

import pytest

pytest.importorskip("spark_pipeline", reason="Requires the SPARK integration environment")

from spark_lab.locomotion.unitree_g1.pretrained import load_checkpoint
from spark_policy.control.whole_body.unitree_g1.locomotion import load_pretrained
from spark_utils.assets import file_sha256


@pytest.mark.parametrize("name", ["walking", "avoidance"])
def test_training_record_matches_deployed_actor(name):
    checkpoint = load_checkpoint(name)
    result = json.loads(checkpoint.with_name("result.json").read_text())
    directory, record = load_pretrained(name)
    assert set(record["files"]) == {"policy.onnx", "deploy.yaml"}
    assert result["checkpoint_sha256"] == file_sha256(checkpoint)
    assert result["policy_sha256"] == file_sha256(directory / "policy.onnx")
    assert result["config_sha256"] == file_sha256(directory / "deploy.yaml")


@pytest.mark.parametrize("filename", ["checkpoint.pt", "result.json"])
def test_loader_rejects_changed_artifact(tmp_path, filename):
    directory = load_checkpoint("walking").parent
    shutil.copytree(directory, tmp_path / "walking")
    shutil.copyfile(directory.parent / "manifest.json", tmp_path / "manifest.json")
    with (tmp_path / "walking" / filename).open("r+b") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_checkpoint("walking", root=tmp_path)
