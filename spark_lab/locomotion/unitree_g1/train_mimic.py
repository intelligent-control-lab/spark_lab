"""Train a G1 joint reference tracker through short learned dynamics rollouts."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from types import SimpleNamespace

from spark_task.autonomy.whole_body_tracking import CASES
from spark_lab.artifacts import file_sha256
from spark_policy.control.whole_body.unitree_g1.mimic import SCHEMA, deployment


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cases", choices=CASES, nargs="+", help="Default squat and side reach")
    source.add_argument("--motion", type=Path, help="A custom G1 NPZ or retargeted CSV")
    source.add_argument("--manifest", type=Path, help="Train on the train split of a motion bank")
    parser.add_argument(
        "--clips-per-round", type=int, help="Maximum source sequences per round (default 8)"
    )
    parser.add_argument(
        "--window-steps",
        type=int,
        help="Random window length for moving references (default up to 128)",
    )
    parser.add_argument(
        "--eval-split",
        choices=("validation", "test", "train"),
        help="Manifest split to score after export (default validation)",
    )
    parser.add_argument(
        "--eval-cases",
        choices=CASES,
        nargs="+",
        help="Preset tests after export (default training cases)",
    )
    parser.add_argument(
        "--backend", choices=["mjlab", "mujoco"], help="Collection simulator (default mjlab)"
    )
    parser.add_argument("--device", help="Training device, e.g. cpu (default) or cuda:0 for mjlab")
    parser.add_argument("--copies", type=int, help="Parallel copies per clip (default 1)")
    parser.add_argument(
        "--iterations", type=int, required=True, help="Number of new collection and training rounds"
    )
    parser.add_argument("--horizon", type=int, help="Imagined steps per rollout (default 6)")
    parser.add_argument("--world-updates", type=int, help="Model updates per round (default 60)")
    parser.add_argument("--actor-updates", type=int, help="Actor updates per round (default 20)")
    parser.add_argument(
        "--batch-size", type=int, help="Transitions per optimizer step (default 128)"
    )
    parser.add_argument("--learning-rate", type=float, help="Actor learning rate (default 0.0005)")
    parser.add_argument(
        "--noise-rad", type=float, help="Exploration standard deviation (default 0.009)"
    )
    parser.add_argument("--max-delta-rad", type=float, help="Correction bound (default 0.08)")
    parser.add_argument(
        "--clearance-m",
        type=float,
        help="Add a local self-contact penalty at this separation in meters (off by default)",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path, help="Resume both networks and optimizers")
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory")
    args = parser.parse_args(argv)
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose a new or empty output directory")
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    for cases in (args.cases, args.eval_cases):
        if cases and len(set(cases)) != len(cases):
            parser.error("Use --copies for repeated cases")
    if (args.eval_split or args.clips_per_round is not None) and not args.manifest:
        parser.error("--eval-split and --clips-per-round require --manifest")
    if args.manifest and args.eval_cases:
        parser.error("Use --eval-split with --manifest")
    if args.clips_per_round is not None and args.clips_per_round < 1:
        parser.error("--clips-per-round must be positive")
    if args.window_steps is not None and args.window_steps < 3:
        parser.error("--window-steps must be at least three")
    return args


def _recipe(args, saved):
    from importlib.util import find_spec
    import torch

    recipe = dict(
        schema=SCHEMA,
        cases=list(CASES[:2]),
        motion_sha256=None,
        seed=0,
        backend="mjlab",
        device="cpu",
        copies=1,
        horizon=6,
        world_updates=60,
        actor_updates=20,
        batch_size=128,
        learning_rate=0.0005,
        noise_rad=0.009,
        max_delta_rad=0.08,
    )
    if saved is not None:
        if saved.get("recipe", {}).get("schema") != SCHEMA:
            raise ValueError("Expected a SPARK Lab G1 mimic checkpoint")
        recipe.update(saved["recipe"])
    for key in recipe:
        value = getattr(args, key, None)
        if value is not None:
            recipe[key] = value
    if args.clearance_m is not None:
        if not math.isfinite(args.clearance_m) or args.clearance_m <= 0:
            raise ValueError("--clearance-m must be positive and finite")
        recipe["clearance_m"] = args.clearance_m
    if args.manifest is not None:
        from spark_task.autonomy.reference_bank import ReferenceBank

        bank = ReferenceBank.from_manifest(args.manifest)
        train = bank.names("train")
        if not train or not bank.names(args.eval_split or "validation"):
            raise ValueError("Need a training set and a nonempty evaluation split")
        recipe.update(
            cases=list(train),
            manifest_sha256=file_sha256(args.manifest),
            clips_per_round=args.clips_per_round or recipe.get("clips_per_round", 8),
        )
        clip = bank.load(train[0])
        if clip.has_root:
            recipe.update(track_root=True)
    elif recipe.get("manifest_sha256"):
        raise ValueError("Pass the original --manifest to resume this run")
    elif args.motion is not None:
        from spark_task.autonomy.reference_bank import load_reference

        clip = load_reference(args.motion)
        recipe.update(cases=["g1_whole_body_clip"], motion_sha256=clip.sha256)
        if clip.has_root:
            recipe.update(track_root=True)
    elif recipe["motion_sha256"]:
        raise ValueError("Pass the original --motion clip to resume this run")
    if recipe.get("track_root") and args.eval_cases:
        raise ValueError("A moving-base tracker requires evaluation clips with root trajectories")
    if recipe.get("track_root"):
        recipe.setdefault("window_steps", args.window_steps or 128)
    elif args.window_steps:
        raise ValueError("Window sampling requires a root trajectory")
    for k in (
        "copies",
        "horizon",
        "world_updates",
        "actor_updates",
        "batch_size",
        "learning_rate",
        "noise_rad",
        "max_delta_rad",
    ):
        if not math.isfinite(recipe[k]) or recipe[k] <= 0:
            raise ValueError(f"Expected a positive finite {k}")
    if recipe["seed"] < 0 or recipe["noise_rad"] > recipe["max_delta_rad"]:
        raise ValueError("Use a nonnegative seed and exploration noise within the correction bound")
    try:
        device = torch.device(recipe["device"])
    except RuntimeError as exc:
        raise ValueError("Choose cpu or an available CUDA device") from exc
    if device.type == "cpu":
        recipe["device"] = "cpu"
    elif device.type == "cuda" and torch.cuda.is_available():
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError("CUDA device index unavailable")
        recipe["device"] = f"cuda:{index}"
    else:
        raise ValueError("Choose cpu or an available CUDA device")
    if saved is not None and recipe != saved["recipe"]:
        raise ValueError("Resume requires the original training recipe and clip")
    if recipe["backend"] == "mujoco" and device.type != "cpu":
        raise ValueError("Scalar MuJoCo collection requires --device cpu")
    if recipe["backend"] == "mjlab" and find_spec("mjlab") is None:
        raise ImportError(
            "Install spark_agent[mjlab] in a separate environment or use --backend mujoco"
        )
    return recipe


def _write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _compare(args, recipe):
    from spark_pipeline.autonomy.unitree_g1_motion.whole_body_tracking import run

    scores = []
    bank = None
    cases = args.eval_cases or recipe["cases"]
    if args.manifest:
        from spark_task.autonomy.reference_bank import ReferenceBank

        bank = ReferenceBank.from_manifest(args.manifest)
        cases = bank.names(args.eval_split or "validation")
    for index, case in enumerate(cases):
        motion = bank.load(case) if bank else args.motion if not args.eval_cases else None
        trace_dir = f"clip_{index:05d}" if bank else case
        for label in ("pd", "mimic"):
            trace = Path("traces") / trace_dir / f"{label}.jsonl"
            score = run(
                case=case,
                motion=motion,
                policy_dir=args.output if label == "mimic" else None,
                seed=recipe["seed"],
                trace=args.output / trace,
            )
            scores.append(dict(score, trace=str(trace)))
            print(
                case,
                label,
                score["verdict"],
                score["reason"],
                "joint RMSE (rad)",
                score["joint_rmse_rad"],
            )
    _write(args.output / "evaluation.json", scores)


def main(argv=None):
    args = _parse(argv)
    import torch
    from spark_lab.export import export_actor
    from .training.mimic import MimicTrainer, ReferenceBatch

    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    recipe = _recipe(args, saved)
    torch.manual_seed(recipe["seed"])
    torch.set_num_threads(1)
    trainer = MimicTrainer(recipe)
    output = args.output
    with ExitStack() as stack:
        batch = ReferenceBatch(stack, recipe, args.manifest or args.motion)
        if saved is not None:
            trainer.restore(saved)
        output.mkdir(parents=True, exist_ok=True)
        _write(output / "recipe.json", recipe)
        config = output / "deploy.yaml"
        _write(
            config,
            deployment(
                batch.kp.cpu(),
                batch.kd.cpu(),
                recipe["max_delta_rad"],
                track_root=recipe.get("track_root", False),
            ),
        )
        transitions = 0
        with (output / "training.jsonl").open("x") as log:
            for _ in range(args.iterations):
                metrics, sample = trainer.update(batch)
                transitions += metrics["transitions"]
                print(json.dumps(metrics, allow_nan=False), file=log, flush=True)
                print(metrics, flush=True)

    checkpoint = output / "checkpoint.pt"
    torch.save(trainer.checkpoint(), checkpoint)
    model = SimpleNamespace(actor=trainer.actor, actor_obs_normalizer=torch.nn.Identity())
    result = export_actor(model, sample, output, config)
    result.update(
        completed_iterations=trainer.iteration,
        new_transitions=transitions,
        checkpoint_sha256=file_sha256(checkpoint),
    )
    _write(output / "result.json", result)
    _compare(args, recipe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
