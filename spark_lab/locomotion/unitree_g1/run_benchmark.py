"""Run a bounded SPARK locomotion benchmark and export versioned episodes."""

import argparse
import json
import os
import sys
from pathlib import Path


class BallObservationAblation:
    """Diagnostic policy wrapper: physical balls remain, actor ball inputs are zero."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self):
        self.policy.reset()

    def act(self, feedback, task_info):
        return self.policy.act(feedback, {**task_info, "ball_enabled": False})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=["push", "avoid"], default="avoid")
    p.add_argument("--backend", choices=["mujoco", "isaac"], default="mujoco")
    p.add_argument(
        "--isaac-actuator-mode", choices=["implicit", "legacy_explicit"], default="implicit"
    )
    p.add_argument("--isaac-self-collision", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--mujoco-scene",
        choices=["spark", "released"],
        default="spark",
        help="SPARK built-in G1 (default) or original Unitree deployment scene",
    )
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--velocity-command",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("VX", "VY", "YAW_RATE"),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--policy", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument(
        "--pretrained",
        choices=["walking", "avoidance"],
        help="Use a checked SPARK-trained policy bundled with spark_policy",
    )
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--software-rendering", action="store_true")
    p.add_argument("--no-download", action="store_true")
    p.add_argument(
        "--randomize-reset",
        action="store_true",
        help="Seeded XY/yaw and joint velocity perturbations for robustness evaluation",
    )
    p.add_argument(
        "--no-ball",
        action="store_true",
        help="Disable the physical ball; avoidance ball observations are zero, as during training warm-up",
    )
    p.add_argument(
        "--mask-ball-inputs",
        action="store_true",
        help="Diagnostic ablation: retain physical balls but zero the actor's ball observations",
    )
    a = p.parse_args()
    if a.pretrained:
        if a.policy or a.config or a.family != "avoid":
            p.error(
                "--pretrained supplies its own policy/config and uses the avoid observation family"
            )
        from spark_policy.control.whole_body.unitree_g1.locomotion import load_pretrained

        directory, preset = load_pretrained(a.pretrained)
        a.policy, a.config = directory / "policy.onnx", directory / "deploy.yaml"
        a.no_ball = a.no_ball or not preset["ball_enabled"]
    if a.mask_ball_inputs and (a.no_ball or a.family != "avoid"):
        p.error("--mask-ball-inputs requires physical balls in the avoid family")
    if a.software_rendering:
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "mesa"
    if a.backend != "mujoco" and a.mujoco_scene != "spark":
        p.error("--mujoco-scene released requires --backend mujoco")
    simulation_app = None
    environment = None
    try:
        if a.backend == "isaac":
            from isaaclab.app import AppLauncher

            simulation_app = AppLauncher(headless=not a.viewer, device="cuda:0").app
        from spark_utils.assets import resolve_assets, file_sha256
        from spark_pipeline.locomotion import make_locomotion_environment, runtime_versions
        from spark_pipeline.trajectory import EpisodeWriter, collect_episodes
        from spark_task.benchmark.evaluation.locomotion import LocomotionMetrics
        from spark_policy.control.whole_body.unitree_g1.locomotion import (
            UnitreeLocomotionPolicy,
            RESOURCE_DIR,
        )

        root = RESOURCE_DIR
        manifest = root / "assets.json"
        released_scene = a.backend == "mujoco" and a.mujoco_scene == "released"
        cache = resolve_assets(
            manifest,
            cache_dir=a.cache_dir,
            groups=(["robot"] if released_scene else []) + ([] if a.policy else [a.family]),
            download=not a.no_download,
        )
        config = a.config or root / "configs" / f"{a.family}.yaml"
        actor = a.policy or cache / a.family / "policy.onnx"
        environment, robot = make_locomotion_environment(
            config_path=config,
            model_path=cache / "g1/scene_29dof.xml" if released_scene else None,
            backend=a.backend,
            seed=a.seed,
            max_steps=a.steps,
            enable_ball=a.family == "avoid" and not a.no_ball,
            enable_viewer=a.viewer,
            velocity_command=a.velocity_command,
            task_options={"randomize_reset": a.randomize_reset},
            agent_options={
                "viewer_fast_render": a.software_rendering,
                **(
                    {
                        "actuator_mode": a.isaac_actuator_mode,
                        "allow_self_collision": a.isaac_self_collision,
                    }
                    if a.backend == "isaac"
                    else {}
                ),
            },
        )
        policy = UnitreeLocomotionPolicy(robot, model_path=actor, config_path=config)
        metadata = dict(
            task="g1-moving-obstacle" if a.family == "avoid" else "g1-velocity",
            pretrained=a.pretrained,
            backend=a.backend,
            seed=a.seed,
            policy_sha256=policy.model_sha256,
            config_sha256=policy.config.source_sha256,
            asset_manifest_sha256=file_sha256(manifest),
            physics_dt=0.005,
            control_dt=0.02,
            family=a.family,
            ball_enabled=a.family == "avoid" and not a.no_ball,
            ball_inputs_masked=a.mask_ball_inputs,
            absent_ball_observation="zeros",
            randomized_reset=a.randomize_reset,
            versions=runtime_versions(),
            velocity_command=a.velocity_command,
            termination_profile="unitree29-height-tilt-v1",
            contact_semantics="peak substep net force; ball includes ground contacts",
        )
        metadata["robot_config"] = type(robot).__name__
        if a.backend == "isaac":
            metadata["actuator_mode"] = a.isaac_actuator_mode
            metadata["allow_self_collision"] = environment.agent.allow_self_collision
            metadata["ball_max_angular_velocity_deg_s"] = (
                environment.agent.ball_max_angular_velocity_deg_s
            )
        if a.backend == "mujoco":
            metadata.update(
                mujoco_scene=a.mujoco_scene,
                mujoco_model_path=environment.agent.mujoco_xml_path,
                mujoco_model_sha256=file_sha256(environment.agent.mujoco_xml_path),
            )
            print(
                f"MuJoCo scene ({a.mujoco_scene}): {environment.agent.mujoco_xml_path}", flush=True
            )
        metrics = LocomotionMetrics(a.velocity_command)
        if a.mask_ball_inputs:
            policy = BallObservationAblation(policy)
        with EpisodeWriter(a.output, metadata) as writer:
            result = collect_episodes(
                environment,
                policy,
                writer,
                episodes=a.episodes,
                max_steps=a.steps,
                observer=metrics,
                render=a.viewer,
                real_time=a.viewer,
                render_fps=20 if a.software_rendering else 50,
            )
        a.output.with_suffix(".summary.json").write_text(json.dumps(result, indent=2))
        a.output.with_suffix(".metrics.json").write_text(
            json.dumps(metrics.summary(result), indent=2)
        )
        print(json.dumps({"output": str(a.output), "episodes": result}))
    except Exception:
        import traceback

        error = traceback.format_exc()
        print(error, flush=True)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.with_suffix(".failure.txt").write_text(error)
        raise
    finally:
        if environment is not None:
            environment.agent.close_viewer()
        if simulation_app is not None:
            simulation_app.close(
                wait_for_replicator=False, exit_code=int(sys.exc_info()[0] is not None)
            )


if __name__ == "__main__":
    main()
