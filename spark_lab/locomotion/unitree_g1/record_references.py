"""Record a split G1 motion bank from a local SPARK policy in headless MuJoCo.

Walking provides two forward commands and one turn command. WBT provides
five short starts at different speeds. Each clip stores measured poses and
velocities at every control tick, including the initial standing frame.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from spark_task.autonomy.reference_bank import ReferenceBank
from spark_task.autonomy.whole_body_tracking import JOINT_NAMES
from spark_utils.assets import file_sha256

# Sequence, split, duration in s, forward command in m/s, yaw command in rad/s.
BANKS = {
    "walking": (
        ("spark/walk1", "train", 2.0, 0.30, 0.0),
        ("spark/walk2", "validation", 2.4, 0.45, 0.0),
        ("spark/turn1", "test", 2.6, 0.35, 0.30),
    ),
    "wbt": (
        ("wbt_30", "train", 1.4, 0.30, 0.0),
        ("wbt_33", "train", 1.4, 0.33, 0.0),
        ("wbt_36", "train", 1.4, 0.36, 0.0),
        ("wbt_39", "validation", 1.4, 0.39, 0.0),
        ("wbt_42", "test", 1.4, 0.42, 0.0),
    ),
}


def _record(driver, sequence, duration, command):
    from spark_pipeline.autonomy.unitree_g1_motion.wbt import open_plant, open_wbt, stable
    from spark_policy.control.whole_body.unitree_g1.terrain.navigation import WalkingPolicy
    from spark_robot import UnitreeG1WholeBodyDynamic1Config
    from spark_task.autonomy.tracking_cases import g1_forbidden_contact

    cfg = UnitreeG1WholeBodyDynamic1Config()
    dt = cfg.simulator_dynamics.control_period
    steps = round(duration / dt)
    with ExitStack() as stack:
        if driver == "wbt":
            agent, policy = open_wbt(stack, cfg, viewer=False)
            task = dict(
                wbt_command=command / policy.loco_command_scale,
                teleop_upper_body_mode="joint",
                teleop_joint_upper_body_target=policy.default_qpos[19:36].copy(),
            )
            reset = {}
        else:
            agent = open_plant(stack, cfg, viewer=False)
            policy = WalkingPolicy(cfg)
            stack.callback(policy.actor.close)
            task = command
            reset = dict(
                reset_dof_pos=np.r_[
                    0.0, 0.0, policy.base_height, 1.0, 0.0, 0.0, 0.0, policy.default_qpos
                ]
            )
        policy.reset()
        agent.reset(reset)
        if tuple(agent.model.joint(i).name for i in range(1, agent.model.njnt)) != JOINT_NAMES:
            raise ValueError("G1 model joint order differs from the motion bank")
        qpos, qvel = [], []
        for tick in range(steps + 1):
            feedback = agent.get_feedback()
            if (
                not stable(feedback["robot_base_frame"])
                or g1_forbidden_contact(feedback) is not False
            ):
                raise RuntimeError(f"Unsafe source motion {sequence} at {tick * dt:.3f} s")
            qpos.append(feedback["mujoco_qpos_fbk"])
            qvel.append(feedback["mujoco_qvel_fbk"])
            if tick < steps:
                action, info = policy.act(feedback, task)
                agent.step(action, action_info=info)
    return np.asarray(qpos), np.asarray(qvel), 1 / dt


def record_bank(output, policy="walking"):
    """Return a manifest after verifying all recorded states and split metadata."""
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Choose a new or empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for sequence, split, duration, speed, yaw_rate in BANKS[policy]:
        command = np.array([speed, 0.0, yaw_rate])
        q, v, fps = _record(policy, sequence, duration, command)
        path = output / f"{Path(sequence).name}.npz"
        np.savez_compressed(
            path,
            joint_names=JOINT_NAMES,
            root_pos_w=q[:, :3],
            root_quat_w=q[:, 3:7],
            joint_pos=q[:, 7:],
            root_lin_vel_w=v[:, :3],
            root_ang_vel_w=Rotation.from_quat(q[:, [4, 5, 6, 3]]).apply(v[:, 3:6]),
            joint_vel=v[:, 6:],
            fps=np.array([fps]),
        )
        rows.append(
            dict(
                file=path.name,
                sequence=sequence,
                split=split,
                sha256=file_sha256(path),
                frames=len(q),
                fps=fps,
                velocity_command=command.tolist(),
            )
        )
    manifest = output / "motion_manifest.json"
    data = dict(
        schema="spark.g1_motion_bank.v1",
        coordinate_frame="world_z_up",
        quaternion_order="wxyz",
        source_policy=policy,
        motions=rows,
    )
    manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    bank = ReferenceBank.from_manifest(manifest)
    for name in bank.names():
        bank.load(name)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=BANKS, default="walking")
    parser.add_argument("--output", type=Path, required=True, help="New or empty bank directory")
    args = parser.parse_args(argv)
    print(record_bank(args.output, args.policy))


if __name__ == "__main__":
    main()
