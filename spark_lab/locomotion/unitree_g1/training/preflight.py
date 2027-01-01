"""G1 Isaac training requirements; the generic lab has no simulator dependency."""

from spark_lab.preflight import training_preflight as check_training


def training_preflight(device="cuda:0"):
    versions = check_training(
        device,
        require_cuda=True,
        packages=(
            "torch",
            "isaaclab",
            "isaacsim",
            "rsl-rl-lib",
            "tensordict",
            "onnx",
            "onnxruntime",
        ),
    )
    if versions["rsl-rl-lib"] != "3.0.1":
        raise RuntimeError("This runner requires rsl-rl-lib==3.0.1")
    return versions
