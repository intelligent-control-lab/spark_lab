"""Fit a G1 duck adapter over a frozen tracker by physical parameter search."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

from spark_pipeline.autonomy.unitree_g1_motion.whole_body_tracking import CASES, run
from spark_policy.control.whole_body.unitree_g1.recovery import DuckAdapter, DuckParameters
from spark_task.autonomy.projectiles import ProjectileSchedule
from spark_task.autonomy.whole_body_tracking import reference_clip
from spark_task.autonomy.recovery import recovery_task
from .training.recovery import fit_adapter


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--case", choices=CASES, default="g1_twist")
    sources.add_argument("--motion", type=Path, help="Custom NPZ or retargeted CSV")
    parser.add_argument("--policy-dir", type=Path, help="Frozen mimic export (default PD)")
    parser.add_argument(
        "--train", type=Path, nargs="+", required=True, help="Training throw schedules"
    )
    parser.add_argument(
        "--eval", type=Path, nargs="+", required=True, help="Unseen throw schedules"
    )
    parser.add_argument(
        "--hold-s", type=float, help="Terminal hold after all throws (default 0.3 s)"
    )
    parser.add_argument(
        "--task-windows",
        action="store_true",
        help="Also import stand or walking reference windows and timing from each task",
    )
    parser.add_argument("--knee-rad", type=float, nargs="+", default=[0, 0.24, 0.32, 0.4])
    parser.add_argument("--lead-s", type=float, nargs="+", default=[0.5, 0.7])
    parser.add_argument("--ramp-s", type=float, default=0.4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose a new or empty output directory")
    if args.task_windows and (args.motion is None or args.hold_s is not None):
        parser.error("--task-windows requires --motion and takes timing from each task")
    return args


def main(argv=None):
    args = _parse(argv)
    motion = reference_clip(args.motion)

    def scenario(path):
        if args.task_windows:
            return recovery_task(path, motion)
        return dict(
            case=args.case,
            motion=motion,
            projectiles=ProjectileSchedule.from_file(path),
            hold_s=0.3 if args.hold_s is None else args.hold_s,
        )

    train = [scenario(path) for path in args.train]
    evaluation = [scenario(path) for path in args.eval]

    def flights(trial):
        # Slot names and ordering alone do not make a new physical scenario.
        items = trial["projectiles"].to_dict()["throws"]
        return sorted(
            json.dumps({k: v for k, v in item.items() if k != "name"}, sort_keys=True)
            for item in items
        )

    if any(flights(t) == flights(e) for t in train for e in evaluation):
        raise ValueError("Keep training and evaluation throws separate")
    candidates = [
        DuckParameters(knee, lead, args.ramp_s)
        for knee, lead in product(args.knee_rad, args.lead_s)
        if knee or lead == args.lead_s[0]
    ]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    def rollout(scenario, adapter, trace=None):
        return run(
            **scenario,
            adapter=adapter,
            policy_dir=args.policy_dir,
            trace=trace,
        )

    best, trials = fit_adapter(candidates, train, make_adapter=DuckAdapter, rollout=rollout)
    tracker = trials[0]["results"][0]["run"]["policy_sha256"]
    model = output / "adapter.json"
    model.write_text(
        json.dumps(DuckAdapter(best).deployment(tracker), indent=2, allow_nan=False) + "\n"
    )
    log = dict(throws=[s["projectiles"].to_dict() for s in train], trials=trials)
    (output / "training.json").write_text(
        json.dumps(log, default=asdict, allow_nan=False, indent=2) + "\n"
    )
    print("Selected", best)
    scores = []
    for index, trial in enumerate(evaluation):
        for name, adapter in (("frozen", None), ("recovery", model)):
            trace = f"{index:03d}_{name}.jsonl"
            result = rollout(trial, adapter, output / trace)
            print(
                index,
                name,
                result["verdict"],
                result["reason"],
                "joint RMSE (rad)",
                result["joint_rmse_rad"],
            )
            scores.append(dict(result, trace=trace))
    (output / "evaluation.json").write_text(json.dumps(scores, allow_nan=False, indent=2) + "\n")
    return 0 if all(r["passed"] for r in scores[1::2]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
