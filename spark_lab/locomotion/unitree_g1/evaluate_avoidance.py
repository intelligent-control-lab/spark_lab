"""Paired physical-ball evaluation with and without the actor's ball inputs.

Runs SPARK MuJoCo workers. The ablation changes observations only; both arms
of the experiment retain the same seeded physical reset and launch sampler.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil

import numpy as np


def initialize(policy_path, config_path, steps):
    global ENV, POLICY, BALL_COLUMNS
    from spark_pipeline.locomotion import make_locomotion_environment
    from spark_policy.control.whole_body.unitree_g1.locomotion import UnitreeLocomotionPolicy

    ENV, robot = make_locomotion_environment(
        config_path=config_path,
        max_steps=steps,
        enable_ball=True,
        task_options={"randomize_reset": True},
    )
    POLICY = UnitreeLocomotionPolicy(robot, model_path=policy_path, config_path=config_path)
    BALL_COLUMNS = []
    offset = 0
    for name, buffer in POLICY.history.buffers.items():
        width = buffer.shape[1] * buffer.shape[2]
        if name in {"ball_position", "ball_velocity"}:
            BALL_COLUMNS.append(slice(offset, offset + width))
        offset += width
    if len(BALL_COLUMNS) != 2:
        raise ValueError("Avoidance evaluation needs ball position and velocity inputs")


def trial(job):
    seed, command, masked, steps = job
    from spark_task.benchmark.evaluation.locomotion import LocomotionMetrics

    ENV.task.seed, ENV.task.episode_index = seed, -1
    ENV.task.command = np.asarray([command, 0.0, 0.0], np.float32)
    output = ENV.reset_output()
    POLICY.reset()
    metrics = LocomotionMetrics(ENV.task.command)
    flights, sensitivity = {}, []
    start = float(output.agent_feedback["time"])
    for _ in range(steps):
        task_info = {**output.task_info, "ball_enabled": False} if masked else output.task_info
        action, info = POLICY.act(output.agent_feedback, task_info)
        if not masked and metrics.steps % 50 == 0:
            blind = info["policy_obs"].copy().reshape(1, -1)
            for columns in BALL_COLUMNS:
                blind[:, columns] = 0.0
            sensitivity.append(
                float(np.square(POLICY.predict(blind).reshape(-1) - info["action_raw"]).mean())
            )
        following = ENV.step_output(action, info)
        metrics(output, info, following)
        feedback = following.agent_feedback
        event = int(following.task_info["event_id"])
        contact = bool(
            feedback["ball_contact_force"] > 0.1 and feedback["ball_position_w"][2] > 0.15
        )
        flight = flights.setdefault(event, dict(steps=0, contact=False))
        flight["steps"] += 1
        flight["contact"] |= contact
        output = following
        if following.done:
            break
    terminated = bool(output.task_info["terminated"])
    seconds = float(output.agent_feedback["time"]) - start
    result = metrics.summary([dict(terminated=terminated, simulation_seconds=seconds)])
    result.update(
        seed=seed,
        command_mps=command,
        ball_inputs_masked=masked,
        contact_flights=sum(f["contact"] for f in flights.values()),
        observed_flights=len(flights),
        flights=list(flights.values()),
        ball_action_sensitivity_rms=float(np.sqrt(np.mean(sensitivity))) if sensitivity else None,
    )
    return result


def aggregate(rows):
    steps = sum(row["steps"] for row in rows)
    flights = sum(row["observed_flights"] for row in rows)
    hits = sum(row["contact_flights"] for row in rows)
    falls = sum(row["falls"] for row in rows)
    return dict(
        episodes=len(rows),
        steps=steps,
        falls=falls,
        fall_fraction=falls / len(rows),
        observed_flights=flights,
        contact_flights=hits,
        contact_flight_fraction=hits / flights,
        contact_step_fraction=sum(row["ball_contact_step_fraction"] * row["steps"] for row in rows)
        / steps,
    )


def summarize(rows, *, seed=42, bootstrap=1000):
    summaries = {}
    commands = sorted({row["command_mps"] for row in rows})
    for label, selected in [
        (str(command), [row for row in rows if row["command_mps"] == command])
        for command in commands
    ] + [("all", rows)]:
        observed = sorted(
            [row for row in selected if not row["ball_inputs_masked"]],
            key=lambda r: (r["command_mps"], r["seed"]),
        )
        masked = sorted(
            [row for row in selected if row["ball_inputs_masked"]],
            key=lambda r: (r["command_mps"], r["seed"]),
        )
        if not observed or [(r["command_mps"], r["seed"]) for r in observed] != [
            (r["command_mps"], r["seed"]) for r in masked
        ]:
            raise ValueError("Paired conditions must contain the same commands and seeds")
        a, b = aggregate(observed), aggregate(masked)
        ratio = (
            a["contact_flight_fraction"] / b["contact_flight_fraction"]
            if b["contact_flight_fraction"]
            else None
        )
        rng = np.random.default_rng(seed)
        differences = []
        for _ in range(bootstrap):
            indices = rng.integers(0, len(observed), len(observed))
            before = aggregate([masked[i] for i in indices])
            after = aggregate([observed[i] for i in indices])
            differences.append(after["contact_flight_fraction"] - before["contact_flight_fraction"])
        summaries[label] = dict(
            observed=a,
            masked=b,
            contact_fraction_ratio=ratio,
            paired_episode_bootstrap_95ci_contact_difference=np.quantile(
                differences, [0.025, 0.975]
            ).tolist(),
            ball_action_sensitivity_rms=float(
                np.mean([r["ball_action_sensitivity_rms"] for r in observed])
            ),
        )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--commands", type=float, nargs="+", default=[0.0, 0.3, -0.3])
    parser.add_argument("--seed", type=int, default=120031)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if min(args.episodes, args.steps, args.workers, args.bootstrap) < 1 or args.seed < 0:
        parser.error("Counts must be positive and seed nonnegative")
    if len(set(args.commands)) != len(args.commands) or not np.isfinite(args.commands).all():
        parser.error("Commands must be distinct and finite")
    from spark_utils.assets import file_sha256

    args.output.mkdir(parents=True, exist_ok=False)
    actor, config = args.output.resolve() / "policy.onnx", args.output.resolve() / "deploy.yaml"
    shutil.copyfile(args.policy, actor)
    shutil.copyfile(args.config, config)
    shutil.copyfile(__file__, args.output / "evaluation_snapshot.py")
    report = dict(
        complete=False,
        passed=False,
        backend="mujoco",
        seed=args.seed,
        policy_sha256=file_sha256(actor),
        config_sha256=file_sha256(config),
        evaluation_source_sha256=file_sha256(__file__),
        physics_dt=0.005,
        control_dt=0.02,
        episodes_per_command=args.episodes,
        steps=args.steps,
        interpretation="Engineering avoidance gate; observed flights include the censored final flight",
        gate=dict(
            min_episodes_per_command=32,
            min_steps=1000,
            required_commands=[0.0, 0.3, -0.3],
            max_fall_fraction=0.05,
            max_contact_fraction_ratio=0.5,
            max_standing_contact_fraction=0.25,
        ),
        rows=[],
    )
    jobs = [
        (args.seed + 1000 * index + episode, command, masked, args.steps)
        for index, command in enumerate(args.commands)
        for episode in range(args.episodes)
        for masked in (False, True)
    ]
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(str(actor), str(config), args.steps),
    ) as pool:
        for row in pool.map(trial, jobs):
            report["rows"].append(row)
            if len(report["rows"]) % 16 == 0:
                print(f"Completed {len(report['rows'])}/{len(jobs)} paired trial arms", flush=True)
                (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = summarize(report["rows"], bootstrap=args.bootstrap)
    overall = summary["all"]
    ratio = overall["contact_fraction_ratio"]
    standing = next(
        (value for key, value in summary.items() if key != "all" and float(key) == 0.0), None
    )
    report.update(
        complete=True,
        summary=summary,
        passed=bool(
            args.episodes >= 32
            and args.steps >= 1000
            and set(args.commands) >= {0.0, 0.3, -0.3}
            and overall["observed"]["fall_fraction"] <= 0.05
            and ratio is not None
            and ratio <= 0.5
            and standing["observed"]["contact_flight_fraction"] <= 0.25
            and overall["ball_action_sensitivity_rms"] > 1e-4
        ),
    )
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(passed=report["passed"], summary=summary)), flush=True)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
