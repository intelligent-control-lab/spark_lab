"""RSL-RL PPO lifecycle with task-supplied environments and configuration.

The environment follows RSL-RL's VecEnv contract. Subclasses may add checkpoint
metadata and validation; no robot, task, simulator or recipe is selected here.
"""

import copy
import json
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from .artifacts import file_sha256


class PPORunner(OnPolicyRunner):
    """Preserve recipe metadata and continue at the next completed PPO iteration."""

    checkpoint_key = "spark_lab"

    def __init__(self, env, runner_config, log_dir, *, device):
        self.recipe = copy.deepcopy(runner_config)
        self.initialization = None
        super().__init__(env, copy.deepcopy(runner_config), str(log_dir), device=device)

    def checkpoint_metadata(self):
        return dict(
            schema=1,
            runner=self.recipe,
            completed_iterations=self.current_learning_iteration + 1,
            initialization=self.initialization,
        )

    def validate_resume(self, saved):
        if saved.get("training_method", "ppo") != "ppo":
            raise ValueError(
                "Distilled actors require --initialize-from; they have no PPO state to resume"
            )
        for key in ("policy", "algorithm", "num_steps_per_env", "obs_groups"):
            if self.recipe[key] != saved["runner"][key]:
                raise ValueError(f"Resume PPO setting differs: {key}")

    def restore_metadata(self, saved):
        self.initialization = saved.get("initialization")

    def save(self, path, infos=None):
        information = dict(infos or {})
        information[self.checkpoint_key] = self.checkpoint_metadata()
        super().save(path, information)

    def load(self, path, load_optimizer=True, map_location=None):
        checkpoint = torch.load(path, weights_only=False, map_location="cpu")
        saved = (checkpoint.get("infos") or {}).get(self.checkpoint_key)
        if not saved or saved.get("schema") != 1:
            raise ValueError(
                f"Resume requires checkpoint metadata: {self.checkpoint_key}, schema 1"
            )
        self.validate_resume(saved)
        result = super().load(
            path, load_optimizer=load_optimizer, map_location=map_location or self.device
        )
        if load_optimizer:
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        # RSL 3 stores the zero-based last iteration, not the next iteration.
        self.current_learning_iteration = saved["completed_iterations"]
        self.restore_metadata(saved)
        return result


def train_ppo(runner, *, output, iterations, init_at_random_ep_len=False, config_path=None):
    """Train an already constructed runner, save its checkpoint, and export its actor.

    Environment creation, seeding, warm starts and task-specific episode state
    preparation belong to the caller. The optional config is copied unchanged.
    """
    from .export import export_actor

    if iterations < 1:
        raise ValueError("iterations must be positive")
    output = Path(output)
    start = runner.current_learning_iteration
    try:
        runner.learn(
            num_learning_iterations=iterations, init_at_random_ep_len=init_at_random_ep_len
        )
        runner.save(str(output / "checkpoint.pt"))
        observations = runner.env.get_observations()
        sample = torch.cat(
            [observations[name] for name in runner.recipe["obs_groups"]["policy"]], dim=-1
        )
        result = export_actor(runner.alg.policy, sample, output, config_path)
        result.update(
            completed_iterations=start + iterations,
            new_transitions=runner.env.num_envs * runner.recipe["num_steps_per_env"] * iterations,
            checkpoint_sha256=file_sha256(output / "checkpoint.pt"),
            initialization=runner.initialization,
        )
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        if runner.writer is not None:
            runner.writer.flush()
            runner.writer.close()
