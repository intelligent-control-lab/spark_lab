"""Evaluate ONNX actors in the actual Isaac training environment, without PPO.

By default actors see seeded XY/yaw resets without observation noise, pushes,
ball or startup randomization. Optional perturbations isolate robustness and
exploration effects. Metrics stop at each first termination. Tracking metrics
use body-frame velocity, while the training reward uses yaw-frame velocity.
"""

import argparse
import itertools
import json
import math
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, action="append", default=[])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--actuator-mode", choices=["implicit", "legacy_explicit"], default="implicit"
    )
    parser.add_argument("--self-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--commands", type=float, nargs="+", default=[0.0, 0.3, -0.3, 0.6])
    parser.add_argument("--episodes-per-command", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=61000)
    parser.add_argument(
        "--action-noise-std",
        type=float,
        nargs="+",
        default=[0.0],
        help="Evaluate each actor with each Gaussian exploration standard deviation",
    )
    parser.add_argument(
        "--action-noise-checkpoint",
        type=Path,
        help="Also evaluate with this SPARK checkpoint's exact learned per-joint noise",
    )
    parser.add_argument(
        "--training-perturbations",
        action="store_true",
        help="Include training material/mass randomization, observation noise and pushes",
    )
    parser.add_argument("--domain-randomization", action="store_true")
    parser.add_argument("--observation-noise", action="store_true")
    parser.add_argument(
        "--push-velocity",
        type=float,
        nargs=2,
        help="Override planar push range; use 0 0 to disable",
    )
    parser.add_argument("--reset-joint-velocity", type=float, nargs=2, default=[0.0, 0.0])
    parser.add_argument(
        "--ball", action="store_true", help="Enable the physical training ball and its observations"
    )
    parser.add_argument(
        "--mask-ball-inputs",
        action="store_true",
        help="Ablate ball observations while retaining physical launches",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.episodes_per_command, args.steps) < 1:
        parser.error("Episode and step counts must be positive")
    if any(v < 0 or not math.isfinite(v) for v in args.action_noise_std):
        parser.error("Action noise standard deviations must be finite and nonnegative")
    if args.mask_ball_inputs and not args.ball:
        parser.error("--mask-ball-inputs requires --ball")
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cuda:0").app
    env = None
    try:
        import numpy as np
        import onnxruntime as ort
        import torch
        from spark_task.simulation.isaac_locomotion_training import IsaacLocomotionTrainingEnv
        from spark_lab.locomotion.unitree_g1.training.config import LocomotionTrainingConfig
        from spark_policy.control.whole_body.unitree_g1.locomotion import LocomotionConfig
        from spark_utils.assets import file_sha256

        family = (
            "avoid"
            if "ball_position" in LocomotionConfig.load(args.config).observations
            else "push"
        )
        if args.ball and family != "avoid":
            raise ValueError("Physical ball diagnostics require the avoidance observation layout")
        push = args.push_velocity or ((-0.5, 0.5) if args.training_perturbations else (0.0, 0.0))
        cfg = LocomotionTrainingConfig(
            family=family,
            num_envs=len(args.commands) * args.episodes_per_command,
            seed=args.seed,
            actuator_mode=args.actuator_mode,
            allow_self_collision=args.self_collision,
            episode_seconds=args.steps * 0.02,
            observation_noise=args.training_perturbations or args.observation_noise,
            domain_randomization=args.training_perturbations or args.domain_randomization,
            push_velocity=push,
            push_interval=5.0 if any(push) else 0.0,
            reset_joint_velocity=args.reset_joint_velocity,
            command_curriculum=False,
            ball_warmup_steps=0 if args.ball else 10**9,
        )
        env = IsaacLocomotionTrainingEnv(args.config, cfg)
        ball_slices = []
        offset = 0
        for name, buffer in env.actor_history.buffers.items():
            width = buffer.shape[1] * buffer.shape[2]
            if name in {"ball_position", "ball_velocity"}:
                ball_slices.append(slice(offset, offset + width))
            offset += width
        noise_conditions = [(value, value) for value in args.action_noise_std]
        noise_checkpoint_sha256 = None
        if args.action_noise_checkpoint:
            checkpoint = torch.load(
                args.action_noise_checkpoint, map_location=env.device, weights_only=False
            )
            saved = (checkpoint.get("infos") or {}).get("spark_locomotion")
            if not saved or saved["deploy_sha256"] != file_sha256(args.config):
                raise ValueError("Action-noise checkpoint must use the same deployment contract")
            learned_std = checkpoint["model_state_dict"]["std"]
            if (
                learned_std.shape != (29,)
                or not torch.isfinite(learned_std).all()
                or (learned_std <= 0).any()
            ):
                raise ValueError("Expected finite positive noise for every joint")
            noise_checkpoint_sha256 = file_sha256(args.action_noise_checkpoint)
            noise_conditions.append((f"checkpoint:{noise_checkpoint_sha256[:12]}", learned_std))
        commands = torch.zeros(env.num_envs, 3, device=env.device)
        commands[:, 0] = torch.tensor(args.commands, device=env.device).repeat_interleave(
            args.episodes_per_command
        )
        env._commands = lambda ids: env.command.__setitem__(ids, commands[ids])
        results = dict(
            family=family,
            actuator_mode=args.actuator_mode,
            seed=args.seed,
            allow_self_collision=cfg.allow_self_collision,
            physics_dt=0.005,
            control_dt=env.dt,
            ball_max_angular_velocity_deg_s=cfg.ball_max_angular_velocity_deg_s,
            config_sha256=file_sha256(args.config),
            steps=args.steps,
            reset_joint_velocity=args.reset_joint_velocity,
            domain_randomization=cfg.domain_randomization,
            observation_noise=cfg.observation_noise,
            push_velocity=push,
            ball_enabled=args.ball,
            ball_inputs_masked=args.mask_ball_inputs,
            action_noise_checkpoint_sha256=noise_checkpoint_sha256,
            policies={},
        )
        for path, (noise_key, noise_std) in itertools.product(
            args.policy or [None], noise_conditions
        ):
            label = (str(path) if path else "zero_action") + (
                f";noise={noise_key}" if noise_key else ""
            )
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(str(path), sess_options=options) if path else None
            env.generator.manual_seed(args.seed)
            action_generator = torch.Generator(device=env.device).manual_seed(args.seed + 1)
            with torch.inference_mode():
                env.reset(torch.arange(env.num_envs, device=env.device))
                obs = env._observations()
            active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            counts = torch.zeros(env.num_envs, device=env.device)
            error = torch.zeros_like(counts)
            vx_sum = torch.zeros_like(counts)
            falls = torch.zeros_like(active)
            ball_contact_steps = torch.zeros_like(counts)
            ball_contact_episodes = torch.zeros_like(active)
            ball_contact_flights = torch.zeros_like(counts)
            ball_flights = torch.ones_like(counts)
            current_flight_contact = torch.zeros_like(active)
            previous_launch_schedule = env.next_launch.clone()
            tracking = torch.zeros_like(counts)
            reward_sums = {}
            with torch.inference_mode():
                for _ in range(args.steps):
                    if session:
                        inputs = obs["policy"].cpu().numpy()
                        if args.mask_ball_inputs:
                            inputs = inputs.copy()
                            for columns in ball_slices:
                                inputs[:, columns] = 0.0
                        name = session.get_inputs()[0].name
                        if (
                            isinstance(session.get_inputs()[0].shape[0], int)
                            and session.get_inputs()[0].shape[0] == 1
                        ):
                            action = np.concatenate(
                                [session.run(None, {name: x[None]})[0] for x in inputs]
                            )
                        else:
                            action = session.run(None, {name: inputs})[0]
                        action = torch.as_tensor(action, device=env.device)
                    else:
                        action = torch.zeros(env.num_envs, 29, device=env.device)
                    if noise_key:
                        action = action + noise_std * torch.randn(
                            action.shape, device=env.device, generator=action_generator
                        )
                    feedback = env.agent.get_feedback()
                    velocity = env._terms(feedback)["base_lin_vel"]
                    if args.ball:
                        new_flight = (env.next_launch != previous_launch_schedule) & active
                        ball_flights += new_flight
                        current_flight_contact[new_flight] = False
                        previous_launch_schedule = env.next_launch.clone()
                        contact = (
                            (feedback["ball_robot_contact_force"] > 0.1)
                            & (feedback["ball_pose_w"][:, 2] > 0.15)
                            & active
                        )
                        ball_contact_flights += contact & ~current_flight_contact
                        current_flight_contact |= contact
                        ball_contact_steps += contact
                        ball_contact_episodes |= contact
                    squared_error = ((velocity[:, :2] - commands[:, :2]) ** 2).sum(-1)
                    error += squared_error * active
                    tracking += torch.exp(-squared_error / 0.25) * active
                    vx_sum += velocity[:, 0] * active
                    counts += active
                    obs, _, done, extras = env.step(action)
                    falls |= active & done.bool() & ~extras["time_outs"]
                    active &= ~done.bool()
                    for name, value in extras["log"].items():
                        if name.startswith("Reward/"):
                            reward_sums[name] = reward_sums.get(name, 0.0) + float(value)
            groups = []
            for i, command in enumerate(args.commands):
                ix = slice(i * args.episodes_per_command, (i + 1) * args.episodes_per_command)
                groups.append(
                    dict(
                        command_mps=command,
                        episodes=args.episodes_per_command,
                        falls=int(falls[ix].sum()),
                        ball_contact_episodes=int(ball_contact_episodes[ix].sum())
                        if args.ball
                        else None,
                        ball_contact_step_fraction=float(
                            ball_contact_steps[ix].sum() / counts[ix].sum()
                        )
                        if args.ball
                        else None,
                        ball_observed_flights=int(ball_flights[ix].sum()) if args.ball else None,
                        ball_contact_flights=int(ball_contact_flights[ix].sum())
                        if args.ball
                        else None,
                        ball_contact_flight_fraction=float(
                            ball_contact_flights[ix].sum() / ball_flights[ix].sum()
                        )
                        if args.ball
                        else None,
                        linear_tracking_rmse_mps=float((error[ix].sum() / counts[ix].sum()).sqrt()),
                        mean_forward_velocity_mps=float(vx_sum[ix].sum() / counts[ix].sum()),
                        full_episode_tracking_score=float(tracking[ix].mean()) / args.steps,
                        mean_episode_seconds=float(counts[ix].mean()) * 0.02,
                    )
                )
            results["policies"][label] = dict(
                policy_sha256=file_sha256(path) if path else None,
                action_noise_std=noise_std.cpu().tolist()
                if isinstance(noise_std, torch.Tensor)
                else noise_std,
                commands=groups,
                mean_weighted_rewards_including_resets={
                    k: v / args.steps for k, v in reward_sums.items()
                },
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps({"policy": label, "commands": groups}), flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        if env is not None:
            env.close()
        app.close(wait_for_replicator=False, exit_code=int(sys.exc_info()[0] is not None))


if __name__ == "__main__":
    main()
