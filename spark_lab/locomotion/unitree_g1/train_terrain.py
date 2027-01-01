"""Train and benchmark a G1 residual policy on synthetic SPARK MuJoCo courses."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

from spark_policy.control.whole_body.unitree_g1.terrain.navigation import BASE_POLICIES
from spark_policy.control.whole_body.unitree_g1.terrain.residual import SCHEMA
from spark_task.scenario.navigation import G1_NAVIGATION_CASES


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-policy", choices=BASE_POLICIES, help="Frozen actor (default walking)"
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        metavar="CASE",
        choices=G1_NAVIGATION_CASES,
        help="Train one world per case (default g1_step_up)",
    )
    parser.add_argument(
        "--eval-cases",
        nargs="+",
        metavar="CASE",
        choices=G1_NAVIGATION_CASES,
        help="Compare frozen and exported actors on these courses after training",
    )
    parser.add_argument("--iterations", type=int, required=True, help="Additional PPO updates")
    parser.add_argument("--steps-per-env", type=int, help="Steps per case and update (default 32)")
    parser.add_argument(
        "--learning-rate", type=float, help="Fixed PPO learning rate (default 0.0003)"
    )
    parser.add_argument(
        "--max-delta-rad", type=float, help="Joint correction limit (default 0.1 rad)"
    )
    parser.add_argument("--speed", type=float, help="Guidance speed in m/s (default 0.4)")
    parser.add_argument("--seed", type=int, help="Course and training seed (default 0)")
    parser.add_argument("--output", type=Path, required=True, help="New or empty run directory")
    parser.add_argument("--assets-root", type=Path, help="Verified Hiking and PHP model root")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path, help="Continue a trusted terrain PPO checkpoint")
    start.add_argument(
        "--initialize-from",
        type=Path,
        help="Transfer a trusted terrain checkpoint with a fresh optimizer",
    )
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose a new or empty --output directory")
    for names in (args.cases, args.eval_cases):
        if names and len(set(names)) != len(names):
            parser.error("Supply each case only once per list")
    return args


def _recipe(args):
    import torch
    from .training.terrain import TerrainRunner

    recipe = dict(
        schema=SCHEMA,
        base_policy="walking",
        cases=["g1_step_up"],
        seed=0,
        steps_per_env=32,
        learning_rate=3e-4,
        speed=0.4,
        max_delta_rad=0.1,
    )
    source = args.resume or args.initialize_from
    if source:
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        saved = (checkpoint.get("infos") or {}).get(TerrainRunner.checkpoint_key, {}).get("terrain")
        if not saved or saved.get("schema") != SCHEMA:
            raise ValueError("Expected a SPARK-Lab G1 terrain checkpoint")
        recipe.update(saved)
    for key in recipe:
        value = getattr(args, key, None)
        if value is None:
            continue
        if value != recipe[key] and (
            args.resume or (args.initialize_from and key in ("base_policy", "max_delta_rad"))
        ):
            raise ValueError(f"Incompatible checkpoint setting for {key}")
        recipe[key] = value
    if recipe["steps_per_env"] < 2 or not 0 <= recipe["seed"] < 2**32:
        raise ValueError("Require at least two steps per environment and a seed in [0, 2**32)")
    for key in ("max_delta_rad", "speed", "learning_rate"):
        if not math.isfinite(recipe[key]) or recipe[key] <= 0:
            raise ValueError(f"Expected positive finite {key}")
    return recipe


def _write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _evaluate(args, recipe):
    from spark_pipeline.autonomy.unitree_g1_motion.navigation import run

    scores = []
    for case in args.eval_cases:
        for policy in (recipe["base_policy"], "lab"):
            trace = Path("traces") / case / f"{policy}.jsonl"
            result = run(
                case=case,
                policy=policy,
                seed=recipe["seed"],
                speed=recipe["speed"],
                assets_root=args.assets_root,
                trace=args.output / trace,
                policy_dir=args.output if policy == "lab" else None,
            )
            print(f"{case}  {policy}  {result['verdict']} ({result['reason']})")
            scores.append(dict(result, trace=str(trace)))
    _write(args.output / "evaluation.json", scores)


def main(argv=None):
    args = _arguments(argv)
    import numpy as np
    import torch
    from spark_lab.ppo import train_ppo
    from .training.terrain import TerrainEnv, TerrainRunner

    recipe = _recipe(args)
    torch.manual_seed(recipe["seed"])
    torch.set_num_threads(1)
    np.random.seed(recipe["seed"])
    with ExitStack() as stack:
        env = TerrainEnv(stack, recipe, args.assets_root)
        output = args.output
        output.mkdir(parents=True, exist_ok=True)
        runner = TerrainRunner(env, output / "logs")
        if args.resume:
            runner.load(args.resume)
        elif args.initialize_from:
            runner.initialize_from(args.initialize_from)
        _write(output / "recipe.json", recipe)
        config = output / "deploy.yaml"
        _write(config, {key: recipe[key] for key in ("schema", "base_policy", "max_delta_rad")})
        result = train_ppo(runner, output=output, iterations=args.iterations, config_path=config)
        _write(output / "episodes.json", {e.task.case.name: e.outcomes for e in env.episodes})
    print(
        f"Saved {output} after {result['completed_iterations']} updates "
        f"({result['new_transitions']} new transitions)"
    )
    if args.eval_cases:
        _evaluate(args, recipe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
