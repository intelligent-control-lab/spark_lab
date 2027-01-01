"""Train SPARK G1 teachers, distill one actor, and require held-out qualification."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--standing-iterations", type=int, default=1801)
    parser.add_argument("--walking-iterations", type=int, default=1001)
    parser.add_argument("--distillation-updates", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (
        min(
            args.num_envs,
            args.standing_iterations,
            args.walking_iterations,
            args.distillation_updates,
        )
        < 1
        or args.seed < 0
    ):
        parser.error("Counts must be positive and seed nonnegative")
    from spark_policy.control.whole_body.unitree_g1.locomotion import RESOURCE_DIR

    workflow = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = dict(
        finished=False,
        passed=False,
        started_utc=datetime.now(timezone.utc).isoformat(),
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rollout_seed=71000,
        heldout_seed=97031,
    )

    def status(stage, **updates):
        state.update(stage=stage, **updates, updated_utc=datetime.now(timezone.utc).isoformat())
        temporary = output / "status.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(output / "status.json")

    def run(script, arguments, name, accepted=(0,)):
        status(name)
        with (output / (name + ".log")).open("w") as stream:
            result = subprocess.run(
                [sys.executable, str(workflow / script), *map(str, arguments)],
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if result.returncode not in accepted:
            raise subprocess.CalledProcessError(result.returncode, script)

    try:
        for teacher, iterations, recipe, required in (
            ("standing", args.standing_iterations, "nominal_native.json", ("mujoco_stand",)),
            (
                "walking",
                args.walking_iterations,
                "nominal_phase.json",
                ("mujoco_forward", "mujoco_backward"),
            ),
        ):
            destination = output / (teacher + "_teacher")
            arguments = [
                "--recipe",
                workflow / "recipes" / recipe,
                "--num-envs",
                args.num_envs,
                "--iterations",
                iterations,
                "--seed",
                args.seed,
                "--device",
                args.device,
                "--output",
                destination,
            ]
            if teacher == "walking":
                arguments += [
                    "--config",
                    RESOURCE_DIR / "configs" / "avoid_phase.yaml",
                ]
            run("train.py", arguments, "train_" + teacher)
            trials = output / (teacher + "_rollouts")
            run(
                "qualify.py",
                [
                    "--policy-run",
                    destination,
                    "--output",
                    trials,
                    "--backends",
                    "mujoco",
                    "--episodes",
                    4,
                    "--seed",
                    71000,
                ],
                "screen_" + teacher,
                accepted=(0, 2),
            )
            report = json.loads((trials / "qualification.json").read_text())
            if not all(report["checks"][name]["passed"] for name in required):
                status(
                    teacher + "_teacher_failed",
                    finished=True,
                    reason="Required teacher behavior did not qualify; inspect its logs/rollouts before extending training.",
                )
                return 2
        actor = output / "actor"
        run(
            "distill.py",
            [
                "--standing-run",
                output / "standing_teacher",
                "--walking-run",
                output / "walking_teacher",
                "--standing-rollouts",
                output / "standing_rollouts/mujoco_stand.hdf5",
                "--walking-rollouts",
                *[
                    output / ("walking_rollouts/mujoco_" + name + ".hdf5")
                    for name in ("stand", "forward", "backward")
                ],
                "--updates",
                args.distillation_updates,
                "--seed",
                83051,
                "--device",
                args.device,
                "--output",
                actor,
            ],
            "distill_actor",
        )
        run(
            "qualify.py",
            [
                "--policy-run",
                actor,
                "--output",
                output / "qualification",
                "--backends",
                "mujoco",
                "isaac",
                "--episodes",
                8,
                "--seed",
                97031,
            ],
            "qualify_actor",
            accepted=(0, 2),
        )
        report = json.loads((output / "qualification/qualification.json").read_text())
        status(
            "qualified" if report["passed"] else "actor_failed",
            finished=True,
            passed=report["passed"],
            actor_run=str(actor),
        )
        return 0 if report["passed"] else 2
    except Exception as error:
        status("error", finished=True, error=repr(error))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
