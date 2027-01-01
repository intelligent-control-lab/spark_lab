"""G1 checkpoint contracts and training assembly using the reusable SPARK lab."""

import copy
from dataclasses import asdict
import json
from pathlib import Path
import shutil

import torch

from spark_lab.ppo import PPORunner, train_ppo
from spark_lab.export import export_actor
from spark_utils.assets import file_sha256
from .config import LocomotionTrainingConfig


class LocomotionRunner(PPORunner):
    """RSL checkpoints carrying the task recipe and curriculum progress."""

    checkpoint_key = "spark_locomotion"

    def __init__(self, env, runner_config, log_dir, *, config_path, device):
        self.deploy_config = Path(config_path)
        self.task_config = asdict(env.config)
        super().__init__(env, runner_config, log_dir, device=device)
        if env.config.family == "avoid" and env.config.ball_warmup_steps > 0:
            self.zero_ball_inputs()

    def zero_ball_inputs(self):
        """Unused warm-up inputs must not perturb the actor when first enabled."""
        if self.task_config["family"] != "avoid":
            raise ValueError("Ball-input initialization requires the avoidance family")
        with torch.no_grad():
            for network, history in (
                (self.alg.policy.actor, self.env.actor_history),
                (self.alg.policy.critic, self.env.critic_history),
            ):
                offset = 0
                for name, buffer in history.buffers.items():
                    width = buffer.shape[1] * buffer.shape[2]
                    if name in {"ball_position", "ball_velocity"}:
                        network[0].weight[:, offset : offset + width] = 0
                    offset += width

    def initialize_from(
        self, path, *, reset_ball_inputs=False, reset_action_noise=False, extend_ball_inputs=False
    ):
        """Warm start SPARK weights with a fresh optimizer and task curriculum."""
        checkpoint = torch.load(path, weights_only=False, map_location=self.device)
        saved = (checkpoint.get("infos") or {}).get("spark_locomotion")
        if not saved or saved.get("schema") != 1:
            raise ValueError("Initialization requires a SPARK locomotion checkpoint")
        state = checkpoint["model_state_dict"]
        if extend_ball_inputs:
            state = self._extend_nominal_inputs(saved, state)
        elif saved["deploy_sha256"] != file_sha256(self.deploy_config):
            raise ValueError("Initialization deploy configuration differs from the checkpoint")
        self.alg.policy.load_state_dict(state)
        if reset_action_noise:
            with torch.no_grad():
                self.alg.policy.std.fill_(self.recipe["policy"]["init_noise_std"])
        if reset_ball_inputs:
            self.zero_ball_inputs()
        self.initialization = dict(
            parent_checkpoint_sha256=file_sha256(path),
            parent_completed_iterations=saved["completed_iterations"],
            parent_initialization=saved.get("initialization"),
            optimizer="fresh",
            curriculum="fresh",
            reset_ball_inputs=reset_ball_inputs,
            observation_transfer="append_zero_ball_history" if extend_ball_inputs else None,
            exploration_mode="reset" if reset_action_noise else "preserved",
            exploration_std=self.alg.policy.std.detach().cpu().tolist(),
        )

    def _extend_nominal_inputs(self, saved, state):
        """Append zero ball columns while preserving the nominal actor/critic."""
        import hashlib
        import yaml

        if saved["task"]["family"] != "push" or self.task_config["family"] != "avoid":
            raise ValueError("Ball-input extension requires a push checkpoint and an avoid task")
        if hashlib.sha256(saved["deploy_yaml"].encode()).hexdigest() != saved["deploy_sha256"]:
            raise ValueError("Checkpoint deployment metadata hash mismatch")
        source = yaml.safe_load(saved["deploy_yaml"])
        target = yaml.safe_load(self.deploy_config.read_text())
        source_observations = source.pop("observations")
        target_observations = target.pop("observations")
        # Command ranges belong to the new task recipe. Motor targets and all
        # shared observation transforms must remain identical for this transfer.
        source.pop("commands", None)
        target.pop("commands", None)
        if source != target:
            raise ValueError("Ball-input extension cannot change the action/motor contract")
        source_terms = list(source_observations.items())
        target_terms = list(target_observations.items())
        if target_terms[:-2] != source_terms or [name for name, _ in target_terms[-2:]] != [
            "ball_position",
            "ball_velocity",
        ]:
            raise ValueError(
                "Ball-input extension requires identical shared observations and appended ball terms"
            )
        if any(
            saved["runner"]["policy"].get(name, False) or self.recipe["policy"].get(name, False)
            for name in ("actor_obs_normalization", "critic_obs_normalization")
        ):
            raise ValueError("Ball-input extension currently requires unnormalized observations")
        result = dict(state)
        targets = self.alg.policy.state_dict()
        for name in ("actor.0.weight", "critic.0.weight"):
            old, new = state[name], torch.zeros_like(targets[name])
            if old.shape[0] != new.shape[0] or new.shape[1] - old.shape[1] != 30:
                raise ValueError("Ball-input extension expects 30 additional history inputs")
            new[:, : old.shape[1]] = old
            result[name] = new
        return result

    def checkpoint_metadata(self):
        information = super().checkpoint_metadata()
        information.update(
            task=self.task_config,
            deploy_sha256=file_sha256(self.deploy_config),
            deploy_yaml=self.deploy_config.read_text(),
            state=self.env.training_state_dict(),
        )
        return information

    def validate_resume(self, saved):
        super().validate_resume(saved)
        if saved["deploy_sha256"] != file_sha256(self.deploy_config):
            raise ValueError("Resume deploy configuration differs from the checkpoint")
        # Device, seed and vector count can change; episodes/RNG restart on resume.
        saved_task = asdict(
            LocomotionTrainingConfig(
                **{
                    "actuator_mode": "legacy_explicit",
                    "randomize_initial_episode_length": False,
                    "reset_joint_velocity": (-1.0, 1.0),
                    "ball_max_angular_velocity_deg_s": 100.0,
                    "allow_self_collision": False,
                    **saved["task"],
                }
            )
        )
        for key, value in self.task_config.items():
            if key not in {"device", "seed", "num_envs"} and saved_task[key] != value:
                raise ValueError(f"Resume task setting differs: {key}")

    def restore_metadata(self, saved):
        super().restore_metadata(saved)
        self.env.load_training_state_dict(saved["state"])


def train_locomotion(
    env,
    *,
    output,
    config_path,
    runner_config,
    iterations,
    resume=None,
    initialize_from=None,
    reset_ball_inputs=False,
    reset_action_noise=False,
    extend_ball_inputs=False,
):
    """Run additional PPO iterations in an already initialized SPARK environment."""
    output = Path(output)
    if (
        resume
        and initialize_from
        or (reset_ball_inputs or reset_action_noise or extend_ball_inputs)
        and not initialize_from
    ):
        raise ValueError(
            "Choose resume or initialization; changing ball inputs/action noise requires initialization"
        )
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if Path(config_path).resolve() != (output / "deploy.yaml").resolve():
        shutil.copyfile(config_path, output / "deploy.yaml")
    runner = LocomotionRunner(
        env, runner_config, output, config_path=config_path, device=env.device
    )
    runner.add_git_repo_to_log(__file__)
    if resume:
        runner.load(str(resume))
    elif initialize_from:
        runner.initialize_from(
            initialize_from,
            reset_ball_inputs=reset_ball_inputs,
            reset_action_noise=reset_action_noise,
            extend_ball_inputs=extend_ball_inputs,
        )
    random_initial_phase = env.config.randomize_initial_episode_length
    if random_initial_phase and "gait_phase" in env.policy_config.observations:
        # Refresh the task's explicit clock before the first action.
        env.episode_length_buf = torch.randint_like(
            env.episode_length_buf, high=env.max_episode_length
        )
        env.observations = env._observations()
        random_initial_phase = False
    result = train_ppo(
        runner,
        output=output,
        iterations=iterations,
        init_at_random_ep_len=random_initial_phase,
        config_path=config_path,
    )
    result["task_state"] = env.training_state_dict()
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def export_checkpoint(checkpoint_path, output):
    """Export an intermediate SPARK checkpoint on CPU, without launching Isaac."""
    from rsl_rl.modules import ActorCritic
    from tensordict import TensorDict
    from spark_policy.control.whole_body.unitree_g1.locomotion import LocomotionConfig
    from spark_policy.control.whole_body.unitree_g1.locomotion.observations import (
        ObservationHistory,
    )

    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
    saved = (checkpoint.get("infos") or {}).get("spark_locomotion")
    if not saved or saved.get("schema") != 1:
        raise ValueError("Expected a SPARK locomotion checkpoint")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config_path = output / "deploy.yaml"
    config_path.write_text(saved["deploy_yaml"])
    if file_sha256(config_path) != saved["deploy_sha256"]:
        raise ValueError("Checkpoint deployment metadata hash mismatch")
    width = ObservationHistory(LocomotionConfig.load(config_path)).dimension
    sample = TensorDict(
        {"policy": torch.zeros(1, width), "critic": torch.zeros(1, width + 15)}, batch_size=[1]
    )
    policy_config = copy.deepcopy(saved["runner"]["policy"])
    if policy_config.pop("class_name") != "ActorCritic":
        raise ValueError("Unsupported checkpoint policy class")
    policy = ActorCritic(sample, saved["runner"]["obs_groups"], 29, **policy_config)
    policy.load_state_dict(checkpoint["model_state_dict"])
    result = export_actor(policy, sample["policy"], output, config_path)
    result.update(
        checkpoint_sha256=file_sha256(checkpoint_path),
        completed_iterations=saved["completed_iterations"],
        initialization=saved.get("initialization"),
    )
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
