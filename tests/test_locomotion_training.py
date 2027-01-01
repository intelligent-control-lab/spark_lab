"""CPU contract checks; the fixture below is not an Isaac physics replacement."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("spark_pipeline", reason="Requires the SPARK integration environment")

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
pytest.importorskip("tensordict")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from spark_policy.control.whole_body.unitree_g1.locomotion import RESOURCE_DIR
from spark_lab.locomotion.unitree_g1.training.config import LocomotionTrainingConfig
from spark_task.utils.ballistics import BallisticLaunch
from spark_task.utils.locomotion_curriculum import LocomotionCurriculum


def wrapped(value):
    return SimpleNamespace(torch=value)


def test_fixed_refinement_rate_survives_real_ppo_updates(env_factory, tmp_path):
    from spark_lab.locomotion.unitree_g1.training.runner import LocomotionRunner
    from spark_lab.locomotion.unitree_g1.training.config import ppo_config

    config = RESOURCE_DIR / "configs/avoid.yaml"
    recipe = ppo_config(
        num_envs=4,
        steps_per_env=4,
        hidden_dims=(16, 16),
        learning_rate=5e-5,
        learning_rate_schedule="fixed",
    )
    runner = LocomotionRunner(env_factory(), recipe, tmp_path, config_path=config, device="cpu")
    before = runner.alg.policy.actor[0].weight.detach().clone()
    runner.learn(num_learning_iterations=2)
    assert not torch.equal(before, runner.alg.policy.actor[0].weight)
    assert runner.alg.learning_rate == 5e-5
    assert runner.alg.optimizer.param_groups[0]["lr"] == 5e-5
    runner.writer.close()
    with pytest.raises(ValueError, match="Learning rate"):
        ppo_config(num_envs=4, learning_rate=0.0)
    with pytest.raises(ValueError, match="schedule"):
        ppo_config(num_envs=4, learning_rate_schedule="unknown")


def test_distillation_export_provenance_and_explicit_ppo_initialization(env_factory, tmp_path):
    import h5py
    from spark_lab.locomotion.unitree_g1.training.runner import LocomotionRunner, export_actor
    from spark_lab.locomotion.unitree_g1.training.config import ppo_config
    from spark_lab.locomotion.unitree_g1.training.distillation import distill_standing_and_walking
    from spark_utils.assets import file_sha256

    recipe = ppo_config(num_envs=4, steps_per_env=4, hidden_dims=(16, 16))
    runs, rollouts = {}, {}
    for name, family, width in (("standing", "push", 480), ("walking", "avoid", 512)):
        run = tmp_path / name
        run.mkdir()
        config = RESOURCE_DIR / (
            "configs/push.yaml" if family == "push" else "configs/avoid_phase.yaml"
        )
        env = env_factory(family, config_path=config, ball_warmup_steps=1000)
        runner = LocomotionRunner(env, recipe, run, config_path=config, device="cpu")
        runner.learn(num_learning_iterations=1)
        runner.save(run / "checkpoint.pt")
        result = export_actor(runner.alg.policy, env.get_observations()["policy"], run, config)
        result["checkpoint_sha256"] = file_sha256(run / "checkpoint.pt")
        (run / "result.json").write_text(json.dumps(result))
        runner.writer.close()
        path = tmp_path / (name + ".hdf5")
        # Synthetic observations test training/export contracts, not physics.
        data = np.random.default_rng(17).normal(0.0, 0.05, (64, width)).astype(np.float32)
        if width == 512:
            data[:, 480:510] = 0.0
        with h5py.File(path, "w") as stream:
            stream.attrs["schema_version"] = "spark.trajectory.v1"
            stream.attrs["metadata_json"] = json.dumps(
                dict(
                    policy_sha256=result["policy_sha256"],
                    config_sha256=result["config_sha256"],
                    ball_enabled=False,
                )
            )
            episode = stream.create_group("episodes/episode_000000")
            episode.attrs["complete"] = True
            episode.create_dataset("transitions/policy_obs", data=data)
        runs[name], rollouts[name] = run, [path]
    output = tmp_path / "distilled"
    result = distill_standing_and_walking(
        standing_run=runs["standing"],
        walking_run=runs["walking"],
        standing_rollouts=rollouts["standing"],
        walking_rollouts=rollouts["walking"],
        output=output,
        updates=30,
        batch_size=32,
        learning_rate=1e-3,
        seed=4,
        device="cpu",
    )
    assert result["input_dimension"] == 512 and result["onnx_max_abs_error"] < 1e-5
    assert result["completed_iterations"] == 0 and result["supervised_updates"] == 30
    assert [row["path"] for row in result["initialization"]["data"]] == [
        "walking.hdf5",
        "standing.hdf5",
    ]
    assert result["initialization"]["standing_parent_completed_iterations"] == 1
    original = torch.load(runs["walking"] / "checkpoint.pt", weights_only=False)
    checkpoint = torch.load(output / "checkpoint.pt", weights_only=False)
    assert not checkpoint["optimizer_state_dict"]["state"]
    assert not torch.equal(
        original["model_state_dict"]["actor.0.weight"],
        checkpoint["model_state_dict"]["actor.0.weight"],
    )
    target = LocomotionRunner(
        env_factory(config_path=RESOURCE_DIR / "configs/avoid_phase.yaml"),
        recipe,
        tmp_path / "continued",
        config_path=RESOURCE_DIR / "configs/avoid_phase.yaml",
        device="cpu",
    )
    with pytest.raises(ValueError, match="initialize-from"):
        target.load(output / "checkpoint.pt")
    target.initialize_from(output / "checkpoint.pt")
    target.learn(num_learning_iterations=1)
    target.writer.close()
    with h5py.File(rollouts["standing"][0], "r+") as stream:
        metadata = json.loads(stream.attrs["metadata_json"])
        metadata["policy_sha256"] = "wrong actor"
        stream.attrs["metadata_json"] = json.dumps(metadata)
    with pytest.raises(ValueError, match="does not match"):
        distill_standing_and_walking(
            standing_run=runs["standing"],
            walking_run=runs["walking"],
            standing_rollouts=rollouts["standing"],
            walking_rollouts=rollouts["walking"],
            output=tmp_path / "invalid",
            updates=1,
            batch_size=32,
            device="cpu",
        )


@pytest.mark.parametrize("failed_stage", ["standing", "walking", "actor", None])
def test_walking_workflow_requires_teacher_and_final_qualification(
    tmp_path, monkeypatch, failed_stage
):
    from spark_lab.locomotion.unitree_g1 import train_walking as module

    output = tmp_path / "workflow"
    commands = []

    def execute(command, **kwargs):
        commands.append(command)
        if command[1].endswith("qualify.py"):
            destination = Path(command[command.index("--output") + 1])
            destination.mkdir()
            stage = (
                "standing"
                if destination.name == "standing_rollouts"
                else "walking"
                if destination.name == "walking_rollouts"
                else "actor"
            )
            passed = stage != failed_stage
            report = dict(
                passed=passed,
                checks={
                    name: dict(passed=passed)
                    for name in ("mujoco_stand", "mujoco_forward", "mujoco_backward")
                },
            )
            (destination / "qualification.json").write_text(json.dumps(report))
            return SimpleNamespace(returncode=0 if passed else 2)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", execute)
    monkeypatch.setattr(module.sys, "argv", [module.__file__, "--output", str(output)])
    assert module.main() == (0 if failed_stage is None else 2)
    status = json.loads((output / "status.json").read_text())
    assert status["finished"] and status["passed"] == (failed_stage is None)
    assert len(commands) == (
        2 if failed_stage == "standing" else 4 if failed_stage == "walking" else 6
    )
    if failed_stage not in ("standing", "walking"):
        assert commands[-1][commands[-1].index("--seed") + 1] == "97031"
        assert commands[-2][1].endswith("distill.py")


class TensorAgentFixture:
    """Exercises task/RSL lifecycle without importing or pretending to run Isaac."""

    def __init__(self, robot_cfg, *, num_envs, device, default_joint_positions, **kwargs):
        self.options = kwargs
        self.num_envs = num_envs
        self.body_joint_names = tuple(default_joint_positions)
        self.body_joint_ids = torch.arange(29)
        self.pose = torch.zeros(num_envs, 7)
        self.vel = torch.zeros(num_envs, 6)
        self.q = torch.zeros(num_envs, 29)
        self.dq = torch.zeros_like(self.q)
        self.ball = torch.zeros(num_envs, 7)
        self.ball_vel = torch.zeros(num_envs, 6)
        self.scene = SimpleNamespace(env_origins=torch.zeros(num_envs, 3))
        body_names = ["torso_link", "left_ankle_roll_link", "right_ankle_roll_link"] + [
            f"{corner}_{side}_foot"
            for side in ("left", "right")
            for corner in ("bl", "br", "fl", "fr")
        ]
        self.torso_contact = torch.zeros(num_envs, len(body_names))
        self.robot = SimpleNamespace(
            body_names=body_names,
            data=SimpleNamespace(
                root_pose_w=wrapped(self.pose),
                root_vel_w=wrapped(self.vel),
                joint_acc=wrapped(torch.zeros_like(self.q)),
                applied_torque=wrapped(torch.zeros_like(self.q)),
                soft_joint_pos_limits=wrapped(torch.tensor([-3.0, 3.0]).expand(num_envs, 29, 2)),
            ),
            write_root_velocity_to_sim_index=self.write_velocity,
        )
        self.robot_contact = SimpleNamespace(
            body_names=self.robot.body_names,
            data=SimpleNamespace(net_forces_w=wrapped(torch.zeros(num_envs, len(body_names), 3))),
        )
        self.closed = False

    def write_velocity(self, root_velocity, env_ids):
        self.vel[env_ids] = root_velocity

    def reset(self, *, env_ids, root_pose_w, body_joint_position, body_joint_velocity):
        self.pose[env_ids] = root_pose_w
        self.vel[env_ids] = 0
        self.q[env_ids] = body_joint_position
        self.dq[env_ids] = body_joint_velocity

    def set_ball_state(self, position, velocity, *, env_ids):
        self.ball[env_ids, :3] = position
        self.ball_vel[env_ids, :3] = velocity

    def step(self, action, *, action_info):
        self.q += 0.01 * (action_info["target_actuated_pos"] - self.q)

    def get_feedback(self):
        return dict(
            root_pose_w=self.pose,
            root_velocity_w=self.vel,
            root_angular_velocity_b=self.vel[:, 3:],
            body_joint_pos=self.q,
            body_joint_vel=self.dq,
            robot_link_contact_force=self.torso_contact,
            ball_pose_w=self.ball,
            ball_velocity_w=self.ball_vel,
            ball_robot_contact_force=torch.zeros(self.num_envs),
        )

    def get_body_kinematics(self, **kwargs):
        return dict(
            body_position_w=torch.zeros(self.num_envs, 3, 3),
            body_linear_velocity_w=torch.zeros(self.num_envs, 3, 3),
        )

    def close(self):
        self.closed = True


@pytest.fixture
def env_factory(monkeypatch):
    import spark_task.simulation.isaac_locomotion_training as module

    monkeypatch.setattr(module, "_UnitreeG1IsaacTensorBackend", TensorAgentFixture)

    def create(family="avoid", *, config_path=None, **kwargs):
        defaults = dict(
            num_envs=4,
            device="cpu",
            episode_seconds=0.08,
            domain_randomization=False,
            observation_noise=False,
            ball_warmup_steps=2,
        )
        defaults.update(kwargs)
        config = LocomotionTrainingConfig.for_family(family, **defaults)
        return module.IsaacLocomotionTrainingEnv(
            config_path or RESOURCE_DIR / f"configs/{family}.yaml", config
        )

    return create


def test_explicit_gait_clock_matches_deployment_and_partial_resets(env_factory):
    from spark_policy.control.whole_body.unitree_g1.locomotion.observations import (
        ObservationHistory,
    )

    config = RESOURCE_DIR / "configs/avoid_phase.yaml"
    env = env_factory(config_path=config, episode_seconds=20.0, ball_warmup_steps=10000)
    history = ObservationHistory(env.policy_config, 4)
    assert history.dimension == 512
    for step in range(48):
        feedback = env.agent.get_feedback()
        deploy = dict(
            root_pose_wxyz=feedback["root_pose_w"][:, [0, 1, 2, 6, 3, 4, 5]].numpy(),
            body_joint_pos=feedback["body_joint_pos"].numpy(),
            body_joint_vel=feedback["body_joint_vel"].numpy(),
            root_angular_velocity_b=feedback["root_angular_velocity_b"].numpy(),
        )
        actual = history.build(
            deploy, dict(velocity_command=env.command.numpy(), ball_enabled=False)
        )[:, -2:]
        expected = env._terms(feedback)["gait_phase"].numpy()
        np.testing.assert_allclose(actual, expected, atol=2e-6)
        action = torch.zeros(4, 29)
        history.record_action(action.numpy())
        env.step(action)
        if step == 17:
            env.reset(torch.tensor([1, 3]))
            history.reset([1, 3])
    bad = replace(
        env.policy_config,
        observations={
            **env.policy_config.observations,
            "gait_phase": {"params": {"period": 0.0}, "history_length": 1},
        },
    )
    with pytest.raises(ValueError, match="Gait period"):
        ObservationHistory(bad)


def test_phase_policy_refreshes_random_initial_clock_and_exports(
    env_factory, tmp_path, monkeypatch
):
    from spark_lab.locomotion.unitree_g1.training.runner import LocomotionRunner, train_locomotion
    from spark_lab.locomotion.unitree_g1.training.config import ppo_config

    config = RESOURCE_DIR / "configs/avoid_phase.yaml"
    env = env_factory(config_path=config, episode_seconds=2.0, ball_warmup_steps=1000)
    learn = LocomotionRunner.learn
    checked = []

    def check_clock(self, *args, **kwargs):
        assert not kwargs["init_at_random_ep_len"]
        assert self.env.episode_length_buf.count_nonzero()
        torch.testing.assert_close(
            self.env.get_observations()["policy"][:, -2:],
            self.env._terms(self.env.agent.get_feedback())["gait_phase"],
        )
        checked.append(True)
        return learn(self, *args, **kwargs)

    monkeypatch.setattr(LocomotionRunner, "learn", check_clock)
    result = train_locomotion(
        env,
        output=tmp_path,
        config_path=config,
        runner_config=ppo_config(num_envs=4, steps_per_env=4, hidden_dims=(16, 16)),
        iterations=1,
    )
    assert checked and result["input_dimension"] == 512


@pytest.mark.parametrize("family,width", [("push", 480), ("avoid", 510)])
def test_partial_resets_timeouts_and_ball_warmup(env_factory, family, width):
    env = env_factory(family)
    obs = env.get_observations()
    assert obs["policy"].shape == (4, width)
    assert obs["critic"].shape == (4, width + 15)
    if family == "avoid":
        assert torch.count_nonzero(obs["policy"][:, -30:]) == 0
    # A genuine fall in env 0; other environments must retain their histories.
    env.agent.pose[0, 2] = 0.1
    obs, reward, done, extras = env.step(torch.ones(4, 29))
    assert done.tolist() == [1, 0, 0, 0]
    assert not extras["time_outs"].any()
    assert env.episode_length_buf.tolist() == [0, 1, 1, 1]
    assert torch.isfinite(reward).all()
    assert env.last_action[0].count_nonzero() == 0
    assert env.last_action[1].count_nonzero() == 29
    # After two global steps, ball observations become active and remain finite.
    obs, *_ = env.step(torch.zeros(4, 29))
    if family == "avoid":
        assert env.curriculum.ball_enabled
        assert obs["policy"][:, -30:].count_nonzero() > 0
    env.step(torch.zeros(4, 29))
    _, _, done, extras = env.step(torch.zeros(4, 29))
    assert done.tolist() == [0, 1, 1, 1]
    assert extras["time_outs"].tolist() == [False, True, True, True]


def test_command_curriculum_is_bounded_and_does_not_reward_early_falls():
    cfg = LocomotionTrainingConfig.for_family("push")
    curriculum = LocomotionCurriculum(cfg)
    curriculum.control_steps = 999
    curriculum.update(torch.tensor([100.0]), torch.tensor([100]), 1000)
    assert curriculum.level == 0
    for i in range(30):
        curriculum.control_steps = 999 + i * 1000
        curriculum.update(torch.tensor([900.0]), torch.tensor([1000]), 1000)
    assert curriculum.command_ranges() == (cfg.command_x, cfg.command_y, cfg.command_yaw)
    restored = LocomotionCurriculum(cfg)
    restored.load_state_dict(curriculum.state_dict())
    assert restored.command_ranges() == curriculum.command_ranges()


def test_curriculum_uses_completed_episodes_between_update_boundaries():
    cfg = LocomotionTrainingConfig()
    curriculum = LocomotionCurriculum(cfg)
    curriculum.control_steps = 100
    curriculum.update(torch.tensor([950.0]), torch.tensor([1000]), 1000)
    curriculum.control_steps = 500
    curriculum.update(torch.tensor([900.0]), torch.tensor([1000]), 1000)
    assert curriculum.level == 0
    # A checkpoint in the middle of a period must preserve both observations.
    restored = LocomotionCurriculum(cfg)
    restored.load_state_dict(curriculum.state_dict())
    restored.control_steps = 999
    restored.update(torch.empty(0), torch.empty(0, dtype=torch.long), 1000)
    assert restored.level == 1
    assert restored.last_tracking_score == pytest.approx(0.925)
    assert restored.tracking_episodes == 0
    restored.control_steps = 1999
    restored.update(torch.tensor([100.0]), torch.tensor([100]), 1000)
    assert restored.level == 1
    # Earlier schema-1 checkpoints remain resumable with an empty window.
    restored.load_state_dict(dict(control_steps=2000, level=1))
    assert restored.tracking_episodes == 0
    assert restored.tracking_score_sum == 0
    positive = LocomotionCurriculum(replace(cfg, command_x=(0.5, 1.0)))
    assert positive.command_ranges()[0] == (0.5, 0.5)
    cadence = LocomotionCurriculum(cfg)
    for step in range(999):
        cadence.control_steps = step
        cadence.update(torch.tensor([900.0]), torch.tensor([1000]), 1000)
    assert cadence.level == 0
    cadence.control_steps = 999
    cadence.update(torch.tensor([900.0]), torch.tensor([1000]), 1000)
    assert cadence.level == 1


def test_reference_curriculum_samples_only_resets_at_the_boundary():
    # Unitree lin_vel_cmd_levels tests the mean of env_ids supplied by the
    # reset on common_step_counter % max_episode_length == 0. Earlier resets
    # must not enter that sample. The window recipe intentionally differs.
    boundary = LocomotionCurriculum(
        LocomotionTrainingConfig(command_curriculum_sampling="boundary")
    )
    window = LocomotionCurriculum(LocomotionTrainingConfig())
    for curriculum in (boundary, window):
        curriculum.control_steps = 499
        curriculum.update(torch.tensor([100.0]), torch.tensor([100]), 1000)
        curriculum.control_steps = 999
        curriculum.update(torch.tensor([900.0]), torch.tensor([1000]), 1000)
    assert boundary.level == 1
    assert boundary.last_tracking_score == pytest.approx(0.9)
    assert window.level == 0
    assert window.last_tracking_score == pytest.approx(0.5)
    # No resets at a boundary provide no sample; an early fall still cannot
    # promote even if its per-observed-step tracking is perfect.
    boundary.control_steps = 1999
    boundary.update(torch.empty(0), torch.empty(0, dtype=torch.long), 1000)
    assert boundary.level == 1
    boundary.control_steps = 2999
    boundary.update(torch.tensor([100.0]), torch.tensor([100]), 1000)
    assert boundary.level == 1
    with pytest.raises(ValueError, match="command_curriculum_sampling"):
        LocomotionTrainingConfig(command_curriculum_sampling="invalid")


def test_builtin_toe_contacts_count_as_feet_not_undesired_contacts(env_factory):
    env = env_factory(ball_warmup_steps=100)
    env.command[:, 0] = 0.3
    names = env.agent.robot_contact.body_names
    for side in ("left", "right"):
        toe = names.index(f"fl_{side}_foot")
        env.agent.torso_contact[:, toe] = 100.0
        env.agent.robot_contact.data.net_forces_w.torch[:, toe, 2] = 100.0
    _, _, _, extras = env.step(torch.zeros(4, 29))
    assert extras["log"]["Reward/undesired_contact"] == 0
    assert extras["log"]["Reward/gait"] == 1
    env.agent.torso_contact[:, names.index("torso_link")] = 100.0
    _, _, _, extras = env.step(torch.zeros(4, 29))
    assert extras["log"]["Reward/undesired_contact"] == -1


def test_warmup_ball_stays_remote_and_launches_at_transition(env_factory, monkeypatch):
    env = env_factory()
    assert (env.agent.ball[:, :2].norm(dim=-1) > 100.0).all()
    assert (env.agent.ball[:, 2] >= 0.0).all()
    assert torch.isinf(env.next_launch).all()
    calls = []
    setter = env.agent.set_ball_state

    def record(*args, **kwargs):
        calls.append(kwargs["env_ids"].clone())
        return setter(*args, **kwargs)

    monkeypatch.setattr(env.agent, "set_ball_state", record)
    obs, *_ = env.step(torch.zeros(4, 29))
    assert not calls
    assert obs["policy"][:, -30:].count_nonzero() == 0
    env.step(torch.zeros(4, 29))
    assert len(calls) == 1
    assert env.curriculum.ball_enabled
    assert torch.isfinite(env.next_launch).all()
    assert ((env.agent.ball[:, :2] - env.agent.pose[:, :2]).norm(dim=-1) < 6.0).all()


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_mixed_ball_episodes_preserve_absent_observations_and_launches(env_factory, probability):
    env = env_factory(
        num_envs=64, ball_episode_probability=probability, ball_warmup_steps=2, episode_seconds=20.0
    )
    enabled = env.ball_episode.clone()
    if probability == 0.5:
        assert 0 < enabled.sum() < 64
    else:
        assert int(enabled.sum()) == (0 if probability == 0 else 64)
    env.step(torch.zeros(64, 29))
    observation, *_ = env.step(torch.zeros(64, 29))
    assert env.curriculum.ball_enabled
    assert torch.isfinite(env.next_launch[enabled]).all()
    assert torch.isinf(env.next_launch[~enabled]).all()
    assert (env.agent.ball[~enabled, 0] > 100.0).all()
    assert observation["policy"][~enabled, -30:].count_nonzero() == 0
    for history in (env.actor_history, env.critic_history):
        assert history.buffers["ball_position"][~enabled].count_nonzero() == 0
        assert history.buffers["ball_velocity"][~enabled].count_nonzero() == 0
    untouched_ball = env.agent.ball[8:].clone()
    env.reset(torch.arange(8))
    assert torch.equal(env.ball_episode[8:], enabled[8:])
    assert torch.equal(env.agent.ball[8:], untouched_ball)


def test_absent_ball_rewards_are_zero_even_if_feedback_contains_a_contact(env_factory, monkeypatch):
    from spark_lab.locomotion.unitree_g1.training.config import DEFAULT_WEIGHTS, AVOID_WEIGHTS

    weights = {name: 0.0 for name in {**DEFAULT_WEIGHTS, **AVOID_WEIGHTS}}
    weights.update(collision=1.0, proximity=1.0, approaching=1.0)
    env = env_factory(ball_episode_probability=0.0, ball_warmup_steps=0, reward_weights=weights)
    feedback = env.agent.get_feedback

    def false_contact():
        state = feedback()
        state["ball_robot_contact_force"] = torch.ones(4) * 2.0
        return state

    monkeypatch.setattr(env.agent, "get_feedback", false_contact)
    env.agent.ball[:, :3] = env.agent.pose[:, :3]
    _, reward, *_ = env.step(torch.zeros(4, 29))
    assert reward.count_nonzero() == 0
    with pytest.raises(ValueError, match="ball_episode_probability"):
        LocomotionTrainingConfig(ball_episode_probability=1.1)


@pytest.mark.parametrize("warmup", [False, True])
def test_stand_still_penalty_only_applies_to_ball_free_standing(env_factory, warmup):
    from spark_lab.locomotion.unitree_g1.training.config import DEFAULT_WEIGHTS, AVOID_WEIGHTS

    weights = {name: 0.0 for name in {**DEFAULT_WEIGHTS, **AVOID_WEIGHTS}}
    weights["stand_still"] = -0.02
    env = env_factory(
        ball_episode_probability=0.5, ball_warmup_steps=10 if warmup else 0, reward_weights=weights
    )
    env.command[:] = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.2]]
    )
    env.ball_episode[:] = torch.tensor([False, True, False, False])
    env.agent.dq[:] = 1.0
    _, reward, *_ = env.step(torch.zeros(4, 29))
    expected = torch.tensor([1.0, float(warmup), 0.0, 0.0]) * (-0.02 * 29 * env.dt)
    torch.testing.assert_close(reward, expected)


def test_training_uses_reference_motor_drives_and_legacy_mode_is_explicit(env_factory):
    env = env_factory()
    options = env.agent.options
    assert options["native_implicit_pd"] is True
    assert options["joint_friction"] == 0.0
    limits = options["joint_effort_limits"]
    assert len(limits) == 29
    assert limits["left_knee_joint"] == 139
    assert limits["left_hip_pitch_joint"] == 88
    assert limits["left_ankle_pitch_joint"] == 25
    assert limits["waist_roll_joint"] == 25
    assert limits["right_wrist_yaw_joint"] == 5
    assert options["joint_velocity_limits"]["left_knee_joint"] == 20
    legacy = env_factory(actuator_mode="legacy_explicit")
    assert "native_implicit_pd" not in legacy.agent.options
    assert "joint_effort_limits" not in legacy.agent.options


def test_ball_angular_limit_allows_launch_speed_rolling_in_training_and_deployment(
    env_factory, monkeypatch
):
    import math
    import spark_pipeline.locomotion as deployment

    captured = {}

    def components(cfg, robot):
        captured.update(vars(cfg.agent))
        return object(), object()

    monkeypatch.setattr(deployment, "build_components", components)
    deployment.make_locomotion_environment(
        config_path=RESOURCE_DIR / "configs/avoid.yaml", backend="isaac"
    )
    training_limit = env_factory().agent.options["ball_max_angular_velocity_deg_s"]
    assert captured["ball_max_angular_velocity_deg_s"] == training_limit
    assert captured["allow_self_collision"] is True
    assert env_factory().agent.options["allow_self_collision"] is True
    assert env_factory(allow_self_collision=False).agent.options["allow_self_collision"] is False
    with pytest.raises(ValueError, match="allow_self_collision"):
        LocomotionTrainingConfig(allow_self_collision="false")
    assert 0.1 * math.radians(training_limit) > 6.0  # rolling speed r*omega must cover launches
    with pytest.raises(ValueError, match="ball_max_angular_velocity_deg_s"):
        LocomotionTrainingConfig(ball_max_angular_velocity_deg_s=float("nan"))


def test_old_checkpoint_keeps_old_actuator_semantics(env_factory, tmp_path):
    from spark_lab.locomotion.unitree_g1.training.runner import LocomotionRunner
    from spark_lab.locomotion.unitree_g1.training.config import ppo_config

    config = RESOURCE_DIR / "configs/avoid.yaml"
    recipe = ppo_config(num_envs=4, hidden_dims=(16, 16))
    runner = LocomotionRunner(
        env_factory(
            actuator_mode="legacy_explicit",
            ball_max_angular_velocity_deg_s=100.0,
            allow_self_collision=False,
            randomize_initial_episode_length=False,
            reset_joint_velocity=(-1.0, 1.0),
        ),
        recipe,
        tmp_path,
        config_path=config,
        device="cpu",
    )
    path = tmp_path / "old.pt"
    runner.learn(num_learning_iterations=1)
    runner.save(path)
    runner.writer.close()
    checkpoint = torch.load(path, weights_only=False)
    for key in (
        "actuator_mode",
        "randomize_initial_episode_length",
        "reset_joint_velocity",
        "ball_max_angular_velocity_deg_s",
        "allow_self_collision",
    ):
        checkpoint["infos"]["spark_locomotion"]["task"].pop(key)
    torch.save(checkpoint, path)
    runner.load(path)
    changed = LocomotionRunner(env_factory(), recipe, tmp_path, config_path=config, device="cpu")
    with pytest.raises(ValueError, match="actuator_mode"):
        changed.load(path)
    changed_ball = LocomotionRunner(
        env_factory(
            actuator_mode="legacy_explicit",
            allow_self_collision=False,
            randomize_initial_episode_length=False,
            reset_joint_velocity=(-1.0, 1.0),
        ),
        recipe,
        tmp_path,
        config_path=config,
        device="cpu",
    )
    with pytest.raises(ValueError, match="ball_max_angular_velocity_deg_s"):
        changed_ball.load(path)
    changed_self = LocomotionRunner(
        env_factory(
            actuator_mode="legacy_explicit",
            ball_max_angular_velocity_deg_s=100.0,
            randomize_initial_episode_length=False,
            reset_joint_velocity=(-1.0, 1.0),
        ),
        recipe,
        tmp_path,
        config_path=config,
        device="cpu",
    )
    with pytest.raises(ValueError, match="allow_self_collision"):
        changed_self.load(path)


def test_reference_joint_reset_keeps_zero_default_velocities(env_factory):
    env = env_factory()
    assert env.agent.dq.count_nonzero() == 0
    env.agent.dq[:] = 5.0
    env.reset(torch.tensor([1, 3]))
    assert env.agent.dq[[1, 3]].count_nonzero() == 0
    assert (env.agent.dq[[0, 2]] == 5.0).all()
    perturbed = env_factory(reset_joint_velocity=(-1.0, 1.0))
    assert perturbed.agent.dq.count_nonzero() > 0
    assert perturbed.agent.dq.abs().max() <= 1.0


def test_disabled_pushes_preserve_commanded_motion(env_factory):
    # A [0, 0] velocity event is a brake, not an absent disturbance. Disable
    # the event explicitly so a walking bootstrap is not stopped every 5 s.
    env = env_factory(push_interval=0.0, push_velocity=(0.0, 0.0), episode_seconds=20.0)
    env.agent.vel[:, :2] = torch.tensor([0.3, -0.1])
    env.episode_length_buf[:] = 249
    env.step(torch.zeros(4, 29))
    torch.testing.assert_close(env.agent.vel[:, :2], torch.tensor([0.3, -0.1]).expand(4, 2))
    enabled = env_factory(push_interval=5.0, push_velocity=(0.0, 0.0), episode_seconds=20.0)
    enabled.agent.vel[:, :2] = 0.3
    enabled.episode_length_buf[:] = 249
    enabled.step(torch.zeros(4, 29))
    assert enabled.agent.vel[:, :2].count_nonzero() == 0


def test_ball_input_initialization_preserves_warmup_actor_and_warm_start(env_factory, tmp_path):
    from spark_lab.locomotion.unitree_g1.training.runner import LocomotionRunner
    from spark_lab.locomotion.unitree_g1.training.config import ppo_config

    config = RESOURCE_DIR / "configs/avoid.yaml"
    recipe = ppo_config(num_envs=4, hidden_dims=(16, 16), initial_noise_std=0.3, entropy_coef=0.001)
    source = LocomotionRunner(
        env_factory(ball_warmup_steps=100),
        recipe,
        tmp_path / "source",
        config_path=config,
        device="cpu",
    )
    source.learn(num_learning_iterations=1)
    obs = torch.randn(4, 510)
    quiet = obs.clone()
    quiet[:, -30:] = 0
    torch.testing.assert_close(source.alg.policy.actor(obs), source.alg.policy.actor(quiet))
    with torch.no_grad():
        source.alg.policy.actor[0].weight[:, -30:] = 1.0  # old, unused warm-up columns
        source.alg.policy.std.fill_(0.7)
    path = tmp_path / "warmup.pt"
    source.save(path)
    target = LocomotionRunner(
        env_factory(ball_warmup_steps=100),
        recipe,
        tmp_path / "target",
        config_path=config,
        device="cpu",
    )
    target.initialize_from(path, reset_ball_inputs=True)
    torch.testing.assert_close(target.alg.policy.actor(obs), source.alg.policy.actor(quiet))
    torch.testing.assert_close(target.alg.policy.std, torch.full((29,), 0.7))
    assert target.initialization["exploration_mode"] == "preserved"
    target.initialize_from(path, reset_ball_inputs=True, reset_action_noise=True)
    torch.testing.assert_close(target.alg.policy.std, torch.full((29,), 0.3))
    assert target.initialization["exploration_mode"] == "reset"
    assert not target.alg.optimizer.state
    assert target.env.curriculum.control_steps == 0
    assert target.initialization["reset_ball_inputs"]
    source.writer.close()


def test_nominal_to_avoidance_transfer_preserves_actor_critic_and_noise(env_factory, tmp_path):
    from spark_lab.locomotion.unitree_g1.training.runner import LocomotionRunner
    from spark_lab.locomotion.unitree_g1.training.config import ppo_config

    recipe = ppo_config(num_envs=4, hidden_dims=(16, 16))
    source = LocomotionRunner(
        env_factory("push"),
        recipe,
        tmp_path / "source",
        config_path=RESOURCE_DIR / "configs/push.yaml",
        device="cpu",
    )
    source.learn(num_learning_iterations=1)
    with torch.no_grad():
        source.alg.policy.std.copy_(torch.linspace(0.1, 0.7, 29))
    checkpoint = tmp_path / "nominal.pt"
    source.save(checkpoint)
    target = LocomotionRunner(
        env_factory("avoid"),
        recipe,
        tmp_path / "target",
        config_path=RESOURCE_DIR / "configs/avoid.yaml",
        device="cpu",
    )
    with pytest.raises(ValueError, match="configuration differs"):
        target.initialize_from(checkpoint)
    target.initialize_from(checkpoint, extend_ball_inputs=True)
    for network, width in (("actor", 480), ("critic", 495)):
        inputs = torch.randn(7, width)
        extended = torch.cat([inputs, torch.randn(7, 30)], dim=-1)
        before, after = getattr(source.alg.policy, network), getattr(target.alg.policy, network)
        torch.testing.assert_close(before(inputs), after(extended), rtol=1e-6, atol=1e-6)
        assert after[0].weight[:, -30:].count_nonzero() == 0
    torch.testing.assert_close(source.alg.policy.std, target.alg.policy.std)
    assert target.initialization["observation_transfer"] == "append_zero_ball_history"
    assert target.initialization["exploration_mode"] == "preserved"
    assert not target.alg.optimizer.state
    # The extended model must also survive PPO and the portable export path.
    target.learn(num_learning_iterations=1)
    extended_checkpoint = tmp_path / "extended.pt"
    target.save(extended_checkpoint)
    from spark_lab.locomotion.unitree_g1.training.runner import export_checkpoint

    exported = export_checkpoint(extended_checkpoint, tmp_path / "extended_export")
    assert exported["input_dimension"] == 510
    assert exported["initialization"]["observation_transfer"] == "append_zero_ball_history"
    # Shape compatibility cannot authorize changed motor gains.
    changed = tmp_path / "changed.yaml"
    text = (RESOURCE_DIR / "configs/avoid.yaml").read_text().replace("100.0", "99.0")
    changed.write_text(text)
    target.deploy_config = changed
    with pytest.raises(ValueError, match="action/motor contract"):
        target.initialize_from(checkpoint, extend_ball_inputs=True)
    source.writer.close()
    target.writer.close()


def test_reward_recipe_controls_tracking_and_fall_cost(env_factory):
    env = env_factory(reward_weights={"track_linear": 3.0, "termination": -1000.0})
    env.command.zero_()
    env.agent.pose[0, 2] = 0.1
    _, _, done, extras = env.step(torch.zeros(4, 29))
    assert done.tolist() == [1, 0, 0, 0]
    assert extras["log"]["Reward/track_linear"] == 3.0
    assert extras["log"]["Reward/termination"] == -250.0
    with pytest.raises(ValueError, match="Unknown reward"):
        LocomotionTrainingConfig(reward_weights={"misspelled": 3.0})


def test_batched_launches_reach_target_and_are_seeded():
    launch = BallisticLaunch()
    roots = torch.randn(32, 3)
    p, v = launch.sample_torch(torch.Generator().manual_seed(4), roots)
    p2, v2 = launch.sample_torch(torch.Generator().manual_seed(4), roots)
    torch.testing.assert_close(p, p2, rtol=0, atol=0)
    torch.testing.assert_close(v, v2, rtol=0, atol=0)
    duration = (p[:, :2] - roots[:, :2]).norm(dim=-1) / v[:, :2].norm(dim=-1)
    torch.testing.assert_close(
        p[:, :2] + v[:, :2] * duration[:, None], roots[:, :2], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        p[:, 2] + v[:, 2] * duration - 0.5 * 9.81 * duration**2,
        torch.full((32,), 0.8),
        atol=1e-5,
        rtol=1e-5,
    )


def test_startup_randomization_updates_material_mass_and_inertia():
    wp = pytest.importorskip("warp")

    wp.init()
    from spark_agent.simulation.isaac.unitree_g1.locomotion_randomization import (
        randomize_locomotion_properties,
    )

    cfg = LocomotionTrainingConfig(num_envs=4)
    captured = {}
    robot = SimpleNamespace(
        body_names=["leg", "torso_link"],
        data=SimpleNamespace(
            body_mass=wrapped(torch.full((4, 2), 5.0)), body_inertia=wrapped(torch.ones(4, 2, 9))
        ),
        root_view=SimpleNamespace(
            get_material_properties=lambda: wp.from_torch(torch.zeros(4, 6, 3)),
            set_material_properties=lambda values, ids: captured.update(
                materials=wp.to_torch(values).clone()
            ),
        ),
        set_masses_index=lambda **kwargs: captured.update(mass=kwargs),
        set_inertias_index=lambda **kwargs: captured.update(inertia=kwargs),
    )
    randomize_locomotion_properties(robot, cfg)
    materials = captured["materials"]
    assert (materials[:, :, 1] <= materials[:, :, 0]).all()
    assert 0.3 <= materials[:, :, :2].min() <= materials[:, :, :2].max() <= 1.0
    masses = captured["mass"]["masses"]
    assert 4.0 <= masses.min() <= masses.max() <= 8.0
    torch.testing.assert_close(
        captured["inertia"]["inertias"], (masses / 5.0)[..., None].expand(4, 1, 9)
    )


@pytest.mark.parametrize("family", ["push", "avoid"])
def test_real_ppo_updates_resume_and_onnx_roundtrip(env_factory, tmp_path, family):
    from spark_lab.locomotion.unitree_g1.training.runner import train_locomotion, LocomotionRunner
    from spark_lab.locomotion.unitree_g1.training.config import ppo_config

    env = env_factory(family)
    config = RESOURCE_DIR / f"configs/{family}.yaml"
    recipe = ppo_config(num_envs=4, steps_per_env=4, hidden_dims=(16, 16), save_interval=1)
    first = tmp_path / "first"
    first.mkdir()
    result = train_locomotion(
        env, output=first, config_path=config, runner_config=recipe, iterations=2
    )
    assert result["new_transitions"] == 32
    assert result["onnx_max_abs_error"] < 1e-5
    checkpoint = torch.load(first / "checkpoint.pt", weights_only=False)
    assert checkpoint["infos"]["spark_locomotion"]["completed_iterations"] == 2
    initial = torch.load(first / "model_0.pt", weights_only=False)
    assert any(
        not torch.equal(v, initial["model_state_dict"][k])
        for k, v in checkpoint["model_state_dict"].items()
    )
    second = tmp_path / "second"
    second.mkdir()
    # Schema-1 checkpoints from before reward overrides remain resumable.
    checkpoint["infos"]["spark_locomotion"]["task"].pop("reward_weights")
    checkpoint["infos"]["spark_locomotion"]["task"].pop("command_curriculum_sampling")
    torch.save(checkpoint, first / "legacy.pt")
    result = train_locomotion(
        env_factory(family),
        output=second,
        config_path=config,
        runner_config=recipe,
        iterations=1,
        resume=first / "legacy.pt",
    )
    assert result["completed_iterations"] == 3
    assert result["task_state"]["curriculum"]["control_steps"] == 12
    from spark_lab.locomotion.unitree_g1.training.runner import export_checkpoint

    exported = export_checkpoint(first / "model_0.pt", tmp_path / "exported")
    assert exported["completed_iterations"] == 1
    assert exported["onnx_max_abs_error"] < 1e-5
    runner = LocomotionRunner(
        env_factory(family, standing_probability=0.5),
        recipe,
        tmp_path / "bad",
        config_path=config,
        device="cpu",
    )
    with pytest.raises(ValueError, match="standing_probability"):
        runner.load(first / "checkpoint.pt")


def test_cli_config_can_be_resolved_without_isaac_startup():
    script = Path(__file__).resolve().parents[1] / "spark_lab/locomotion/unitree_g1/train.py"
    result = subprocess.run(
        [sys.executable, str(script), "--family", "push", "--smoke", "--print-config"],
        capture_output=True,
        text=True,
        check=True,
    )
    cfg = json.loads(result.stdout)
    assert cfg["task"]["command_y"] == [-0.3, 0.3]
    assert cfg["task"]["num_envs"] == 4


@pytest.mark.parametrize("name,flag", [("walking", "--initialize-from"), ("avoidance", "--resume")])
def test_bundled_checkpoint_uses_installed_policy_config(name, flag, monkeypatch, capsys):
    from spark_lab.locomotion.unitree_g1 import train
    from spark_lab.locomotion.unitree_g1.pretrained import load_checkpoint
    from spark_policy.control.whole_body.unitree_g1.locomotion import load_pretrained

    _, record = load_pretrained(name)
    monkeypatch.setattr(
        sys, "argv", ["train.py", flag, str(load_checkpoint(name)), "--print-config"]
    )
    train.main()
    config = json.loads(capsys.readouterr().out)
    assert config["config_sha256"] == record["files"]["deploy.yaml"]["sha256"]


def test_tracking_metrics_use_heading_frame():
    from spark_pipeline.locomotion_evaluation import LocomotionMetrics

    observer = LocomotionMetrics([1.0, 0.0, 0.0])
    f = dict(
        root_pose_wxyz=np.array([0, 0, 0.8, 2**-0.5, 0, 0, 2**-0.5]),
        root_linear_velocity_w=np.array([0.0, 1.0, 0.0]),
        root_angular_velocity_b=np.zeros(3),
    )
    result = observer(None, None, SimpleNamespace(agent_feedback=f))
    assert result["linear_tracking_error_squared"] < 1e-20
    summary = observer.summary([])
    assert summary["mean_forward_velocity_mps"] == pytest.approx(1.0)
    assert summary["mean_lateral_velocity_mps"] == pytest.approx(0.0, abs=1e-12)


def test_qualification_rejects_short_fallen_or_nonfinite_trials():
    from spark_lab.locomotion.unitree_g1.qualify import passes as check

    valid = dict(episodes=8, falls=0, steps=8000, linear_tracking_rmse_mps=0.04)
    assert check(valid, episodes=8, steps=1000, standing=True)
    for changes in (
        {"falls": 1},
        {"steps": 7999},
        {"episodes": 7},
        {"linear_tracking_rmse_mps": float("nan")},
        {"linear_tracking_rmse_mps": 0.3},
    ):
        assert not check({**valid, **changes}, episodes=8, steps=1000, standing=False)
