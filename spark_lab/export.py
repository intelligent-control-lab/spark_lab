"""Portable deterministic actor export, independent of robot and observation layout."""

import copy
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from .artifacts import file_sha256


def export_actor(model, sample, output, config_path=None):
    """Export an RSL actor and its normalizer; infer dimensions from real outputs.

    A deployment configuration is an optional opaque file supplied by the task.
    This utility does not interpret its contents or construct a simulator.
    """
    import onnxruntime as ort

    output = Path(output)
    actor = (
        torch.nn.Sequential(copy.deepcopy(model.actor_obs_normalizer), copy.deepcopy(model.actor))
        .cpu()
        .eval()
    )
    # RSL rollout tensors may have been created under inference_mode.
    sample = sample.detach().cpu().clone()
    if sample.ndim != 2 or not sample.shape[0] or not torch.isfinite(sample).all():
        raise ValueError("Export requires a nonempty finite observation matrix")
    torch.onnx.export(
        actor,
        sample[:1],
        str(output / "policy.onnx"),
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(output / "policy.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    errors = []
    for inputs in (
        sample[:1],
        sample,
        torch.randn(7, sample.shape[-1], generator=torch.Generator().manual_seed(0)),
    ):
        with torch.inference_mode():
            expected = actor(inputs).numpy()
        actual = session.run(None, {"obs": inputs.numpy()})[0]
        if expected.ndim != 2 or not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise ValueError("Actor must return a finite action matrix")
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        errors.append(float(np.max(np.abs(actual - expected))))
    result = dict(
        policy_sha256=file_sha256(output / "policy.onnx"),
        onnx_max_abs_error=max(errors),
        input_dimension=sample.shape[-1],
        action_dimension=expected.shape[-1],
    )
    if config_path is not None:
        destination = output / "deploy.yaml"
        if Path(config_path).resolve() != destination.resolve():
            shutil.copyfile(config_path, destination)
        result["config_sha256"] = file_sha256(destination)
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
