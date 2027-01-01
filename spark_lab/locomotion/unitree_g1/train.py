"""Train SPARK's built-in 29-DoF G1 using its Isaac environment and RSL-RL PPO."""

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["push", "avoid"])
    parser.add_argument("--num-envs", type=int)
    parser.add_argument(
        "--iterations", type=int, help="Additional PPO iterations, including on resume"
    )
    parser.add_argument("--steps-per-env", type=int)
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", help="Isaac simulation and PPO device (default cuda:0)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, help="Deploy observation/action YAML")
    parser.add_argument("--recipe", type=Path, help="JSON overrides for LocomotionTrainingConfig")
    parser.add_argument(
        "--resume", type=Path, help="SPARK checkpoint; automatically inherit its recipe"
    )
    parser.add_argument(
        "--initialize-from", type=Path, help="SPARK weights; restart optimizer and curriculum"
    )
    parser.add_argument(
        "--reset-ball-inputs",
        action="store_true",
        help="Initialize the 30 ball-input columns to zero when warm starting",
    )
    parser.add_argument(
        "--extend-ball-inputs",
        action="store_true",
        help="Transfer a nominal 480-input SPARK checkpoint to the 510-input avoidance contract",
    )
    parser.add_argument(
        "--initial-noise-std",
        type=float,
        help="Initial noise for fresh training; explicitly replaces learned noise on a warm start",
    )
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--learning-rate-schedule", choices=["adaptive", "fixed"])
    parser.add_argument("--hidden-dims", type=int, nargs="+")
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--ball-warmup-iterations", type=int)
    parser.add_argument("--no-randomization", action="store_true")
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="4 envs, 3 iterations, short episodes and a small network",
    )
    parser.add_argument(
        "--print-config", action="store_true", help="Resolve the recipe without starting Isaac"
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Check installed packages and CUDA without starting Isaac",
    )
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    if args.resume and args.initialize_from:
        parser.error("Choose --resume or --initialize-from")
    if args.reset_ball_inputs and not args.initialize_from:
        parser.error("--reset-ball-inputs requires --initialize-from")
    if args.extend_ball_inputs and not args.initialize_from:
        parser.error("--extend-ball-inputs requires --initialize-from")
    if args.smoke and (args.resume or args.initialize_from):
        parser.error("--smoke cannot be combined with a checkpoint")
    if args.output is None and not (args.print_config or args.preflight_only):
        parser.error("--output is required for training")

    from spark_lab.locomotion.unitree_g1.training.config import LocomotionTrainingConfig, ppo_config
    from spark_lab.locomotion.unitree_g1.training.preflight import training_preflight
    from spark_policy.control.whole_body.unitree_g1.locomotion import RESOURCE_DIR, LocomotionConfig
    from spark_utils.assets import file_sha256

    saved = None
    source_checkpoint = args.resume or args.initialize_from
    checkpoint_config = None
    if source_checkpoint:
        import torch

        checkpoint_config = source_checkpoint.with_name("deploy.yaml")
        # Bundled YAML belongs to the runtime policy, separate from the PPO artifacts.
        resolved = source_checkpoint.resolve()
        if resolved.parent.parent == Path(__file__).resolve().with_name("pretrained"):
            from spark_lab.locomotion.unitree_g1.pretrained import load_checkpoint
            from spark_policy.control.whole_body.unitree_g1.locomotion import load_pretrained

            name = resolved.parent.name
            if load_checkpoint(name).resolve() != resolved:
                parser.error("Expected the bundled checkpoint.pt")
            deployment, _ = load_pretrained(name)
            checkpoint_config = deployment / "deploy.yaml"

        checkpoint = torch.load(source_checkpoint, weights_only=False, map_location="cpu")
        saved = (checkpoint.get("infos") or {}).get("spark_locomotion")
        if not saved or saved.get("schema") != 1:
            parser.error("--resume requires a SPARK locomotion checkpoint with recipe metadata")
    family = args.family or (
        "avoid" if args.extend_ball_inputs else saved["task"]["family"] if saved else "avoid"
    )
    task = (
        copy.deepcopy(saved["task"])
        if saved
        else asdict(LocomotionTrainingConfig.for_family(family))
    )
    task["family"] = family
    if saved:
        # Missing field identifies checkpoints trained before actuator parity.
        task.setdefault("actuator_mode", "legacy_explicit")
        task.setdefault("randomize_initial_episode_length", False)
        task.setdefault("reset_joint_velocity", [-1.0, 1.0])
        task.setdefault("ball_max_angular_velocity_deg_s", 100.0)
        task.setdefault("allow_self_collision", False)
    if args.recipe:
        task.update(json.loads(args.recipe.read_text()))
    if args.smoke:
        task.update(num_envs=4, episode_seconds=0.4, ball_warmup_steps=24)
    for name in ("num_envs", "episode_seconds", "seed", "device"):
        if getattr(args, name) is not None:
            task[name] = getattr(args, name)
    if args.no_randomization:
        task["domain_randomization"] = False
    if args.no_curriculum:
        task["command_curriculum"] = False
    old_runner = saved["runner"] if saved else {}
    steps = (
        args.steps_per_env
        if args.steps_per_env is not None
        else old_runner.get("num_steps_per_env", 24)
    )
    if args.ball_warmup_iterations is not None:
        task["ball_warmup_steps"] = args.ball_warmup_iterations * steps
    try:
        cfg = LocomotionTrainingConfig(**task)
        runner_cfg = ppo_config(
            num_envs=cfg.num_envs,
            steps_per_env=steps,
            hidden_dims=args.hidden_dims
            or old_runner.get("policy", {}).get(
                "actor_hidden_dims", [32, 32] if args.smoke else [512, 256, 128]
            ),
            save_interval=args.save_interval
            if args.save_interval is not None
            else old_runner.get("save_interval", 100),
            initial_noise_std=args.initial_noise_std
            if args.initial_noise_std is not None
            else old_runner.get("policy", {}).get("init_noise_std", 1.0),
            entropy_coef=args.entropy_coef
            if args.entropy_coef is not None
            else old_runner.get("algorithm", {}).get("entropy_coef", 0.01),
            learning_rate=args.learning_rate
            if args.learning_rate is not None
            else old_runner.get("algorithm", {}).get("learning_rate", 0.001),
            learning_rate_schedule=args.learning_rate_schedule
            or old_runner.get("algorithm", {}).get("schedule", "adaptive"),
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    family = cfg.family
    iterations = (
        args.iterations
        if args.iterations is not None
        else (3 if args.smoke else (5000 if family == "avoid" else 50000))
    )
    if iterations < 1:
        parser.error("--iterations must be positive")
    config_path = args.config or (
        RESOURCE_DIR / "configs/avoid.yaml"
        if args.extend_ball_inputs
        else checkpoint_config or RESOURCE_DIR / "configs" / f"{family}.yaml"
    )
    policy_cfg = LocomotionConfig.load(config_path)
    if ("ball_position" in policy_cfg.observations) != (cfg.family == "avoid"):
        parser.error("Deploy observation configuration does not match the task family")
    metadata = dict(
        task=asdict(cfg),
        runner=runner_cfg,
        iterations=iterations,
        recipe="smoke" if args.smoke else "training",
        config_sha256=file_sha256(config_path),
        resume_sha256=file_sha256(args.resume) if args.resume else None,
        initialize_from_sha256=file_sha256(args.initialize_from) if args.initialize_from else None,
        reset_ball_inputs=args.reset_ball_inputs,
        extend_ball_inputs=args.extend_ball_inputs,
        reset_action_noise=bool(args.initialize_from and args.initial_noise_std is not None),
        resume_semantics="PPO and curriculum continue; physical episodes and RNG streams restart",
        initialization_semantics="SPARK weights and learned noise; fresh optimizer/curriculum; explicit --initial-noise-std replaces noise",
    )
    if args.print_config:
        print(json.dumps(metadata, indent=2))
        return
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "training_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    app = env = None
    try:
        metadata["versions"] = training_preflight(cfg.device)
        if args.preflight_only:
            print(json.dumps(metadata, indent=2))
            return
        import torch
        from isaaclab.app import AppLauncher

        app = AppLauncher(headless=not args.viewer, device=cfg.device).app
        import numpy as np
        from spark_lab.locomotion.unitree_g1.training.runner import train_locomotion
        from spark_task.simulation.isaac_locomotion_training import IsaacLocomotionTrainingEnv
        from spark_robot import SPARK_ROBOT_RESOURCE_DIR

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        env = IsaacLocomotionTrainingEnv(config_path, cfg, render=args.viewer)
        metadata["randomization"] = env.randomization
        metadata["robot_config"] = "UnitreeG1WholeBodyDynamic1Config"
        urdf = Path(SPARK_ROBOT_RESOURCE_DIR) / "unitree_g1/urdf/g1_29dof_whole_body.urdf"
        metadata["robot_urdf_sha256"] = file_sha256(urdf)
        (args.output / "training_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        result = train_locomotion(
            env,
            output=args.output,
            config_path=config_path,
            runner_config=runner_cfg,
            iterations=iterations,
            resume=args.resume,
            initialize_from=args.initialize_from,
            reset_ball_inputs=args.reset_ball_inputs,
            reset_action_noise=bool(args.initialize_from and args.initial_noise_std is not None),
            extend_ball_inputs=args.extend_ball_inputs,
        )
        print(json.dumps(result), flush=True)
    except Exception:
        import traceback

        error = traceback.format_exc()
        if args.output:
            (args.output / "failure.txt").write_text(error)
        raise
    finally:
        if env is not None:
            env.close()
        if app is not None:
            app.close(wait_for_replicator=False, exit_code=int(sys.exc_info()[0] is not None))


if __name__ == "__main__":
    main()
