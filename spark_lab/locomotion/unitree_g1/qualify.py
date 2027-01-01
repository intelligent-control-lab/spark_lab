"""Qualify a frozen locomotion actor on randomized, ball-free simulator trials."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def passes(metrics, *, episodes, steps, standing):
    """An early fall or a short run cannot pass through an averaged RMSE."""
    return (
        metrics["episodes"] == episodes
        and metrics["falls"] == 0
        and metrics["steps"] == episodes * steps
        and metrics["linear_tracking_rmse_mps"] <= (0.05 if standing else 0.2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--backends", nargs="+", choices=["isaac", "mujoco"], default=["mujoco", "isaac"]
    )
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=71000)
    args = parser.parse_args()
    if min(args.episodes, args.steps) < 1:
        parser.error("Counts must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    run = args.policy_run.resolve()
    from spark_utils.assets import file_sha256
    from spark_policy.control.whole_body.unitree_g1.locomotion import LocomotionConfig

    family = (
        "avoid"
        if "ball_position" in LocomotionConfig.load(run / "deploy.yaml").observations
        else "push"
    )
    result = dict(
        passed=False,
        policy_sha256=file_sha256(run / "policy.onnx"),
        config_sha256=file_sha256(run / "deploy.yaml"),
        seed=args.seed,
        family=family,
        randomized_reset=True,
        checks={},
        gate=dict(
            episodes_per_command=args.episodes,
            steps=args.steps,
            commands=[0.0, 0.3, -0.3],
            max_falls=0,
            standing_rmse_mps=0.05,
            walking_rmse_mps=0.2,
            interpretation="engineering progression gate, not paper equivalence",
        ),
    )
    checks = []
    for backend in args.backends:
        for label, speed in (("stand", 0.0), ("forward", 0.3), ("backward", -0.3)):
            name = f"{backend}_{label}"
            output = args.output / f"{name}.hdf5"
            command = [
                sys.executable,
                str(Path(__file__).with_name("run_benchmark.py")),
                "--backend",
                backend,
                "--family",
                family,
                "--no-ball",
                "--no-download",
                "--randomize-reset",
                "--policy",
                str(run / "policy.onnx"),
                "--config",
                str(run / "deploy.yaml"),
                "--episodes",
                str(args.episodes),
                "--steps",
                str(args.steps),
                "--seed",
                str(args.seed),
                "--velocity-command",
                str(speed),
                "0",
                "0",
                "--output",
                str(output),
            ]
            with (args.output / f"{name}.log").open("w") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            metrics = json.loads(output.with_suffix(".metrics.json").read_text())
            accepted = passes(
                metrics, episodes=args.episodes, steps=args.steps, standing=speed == 0.0
            )
            checks.append(accepted)
            result["checks"][name] = dict(passed=accepted, metrics=metrics)
            (args.output / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    result["passed"] = all(checks)
    (args.output / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
