"""Train bounded G1 corrections in the same MuJoCo courses used for scoring."""

from collections import Counter
import math

import numpy as np
from tensordict import TensorDict
import torch

from spark_agent.simulation.mujoco.depth import MujocoDepth
from spark_pipeline.runtime import DirectPipeline
from spark_lab.ppo import PPORunner
from spark_pipeline.autonomy.unitree_g1_motion.navigation import (
    navigation_guidance,
    navigation_observation,
    navigation_measure,
    terrain_policy,
)
from spark_pipeline.autonomy.unitree_g1_motion.wbt import open_plant
from spark_policy.control.whole_body.unitree_g1.terrain.residual import (
    ACTION_DIM,
    ResidualControl,
)
from spark_robot import UnitreeG1WholeBodyDynamic1Config
from spark_task.autonomy.motion_task import MotionBenchmarkTask
from spark_task.scenario.navigation import navigation_case, prepare_navigation_case
from spark_utils.assets import file_sha256

from .config import ppo_config


class TerrainEpisode:
    """One fixed, seeded benchmark course with an independently reset actor."""

    def __init__(self, stack, name, recipe, assets_root):
        cfg = UnitreeG1WholeBodyDynamic1Config()
        seed = recipe["seed"]
        case, course = prepare_navigation_case(navigation_case(name, seed=seed))
        self.horizon = math.ceil(case.deadline_s / cfg.simulator_dynamics.control_period)
        agent = open_plant(stack, cfg, viewer=False, course=course)
        depth = MujocoDepth(agent.model, agent.data)
        observation = navigation_observation(course, reactive=True)
        guidance = navigation_guidance(
            course, speed=recipe["speed"], reactive=True, observation=observation
        )
        self.driver = terrain_policy(
            agent, guidance, recipe["base_policy"], assets_root=assets_root, depth=depth
        )
        self.control = ResidualControl(depth, recipe["max_delta_rad"])
        self.task = MotionBenchmarkTask(
            cfg,
            None,
            agent,
            case=case,
            measure=navigation_measure(course),
            reset_info=self.driver.reset_info(),
            seed=seed,
        )
        self.environment = DirectPipeline(agent, self.task, observation=observation)
        self.outcomes = Counter()
        self.reset()

    def reset(self):
        self.driver.reset()
        self.control.reset()
        self._prepare(self.environment.reset_output())

    def _prepare(self, output):
        # Compute the stateful base actor only once per tick. RSL can read
        # observations multiple times during initialization and export.
        self.output = output
        feedback, task = self.environment.policy_inputs(output)
        _, self.base_info = self.driver.act(feedback, task)
        self.obs = self.control.observe(feedback, self.base_info)

    def step(self, correction):
        evaluator = self.task.evaluator.motion
        previous = self.control.previous
        target, info = self.control.apply(self.base_info, correction)
        # Use the same waypoint on both sides of a transition, even when
        # reaching it advances the task to another segment.
        goal = self.output.task_info["motion_targets"]["base.position_xy"]
        distance = np.linalg.norm(self.task.sample.signals["base.position_xy"] - goal)
        events = set(evaluator.events)
        output = self.environment.step_output(target, action_info=info)
        delta = distance - np.linalg.norm(self.task.sample.signals["base.position_xy"] - goal)
        tilt = 1.0 - output.agent_feedback["robot_base_frame"][2, 2]
        earned = (evaluator.events.keys() - events).intersection(self.task.case.required_events)
        action = self.control.previous
        reward = (
            5.0 * delta
            + 0.5 * len(earned)
            - 0.002
            - 0.05 * tilt
            - 0.01 * np.mean(action**2)
            - 0.02 * np.mean((action - previous) ** 2)
        )
        if output.done:
            if evaluator.verdict not in ("pass", "fail"):
                raise RuntimeError(f"Invalid training episode: {evaluator.reason}")
            self.outcomes[evaluator.reason] += 1
            reward += 10.0 if evaluator.verdict == "pass" else -10.0
            self.reset()
        else:
            self._prepare(output)
        return reward, output.done


class TerrainEnv:
    """CPU RSL-RL vector interface with one independent world per case."""

    device = "cpu"
    num_actions = ACTION_DIM

    def __init__(self, stack, recipe, assets_root=None):
        self.cfg = recipe
        self.episodes = [
            TerrainEpisode(stack, name, recipe, assets_root) for name in recipe["cases"]
        ]
        self.num_envs = len(self.episodes)
        self.max_episode_length = max(item.horizon for item in self.episodes)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

    def get_observations(self):
        batch = torch.from_numpy(np.stack([item.obs for item in self.episodes]))
        return TensorDict({"policy": batch, "critic": batch}, batch_size=[self.num_envs])

    def step(self, actions):
        if actions.shape != (self.num_envs, self.num_actions):
            raise ValueError("Expected one G1 correction per environment")
        transitions = [
            item.step(action) for item, action in zip(self.episodes, actions.detach().numpy())
        ]
        rewards, done = zip(*transitions)
        dones = torch.tensor(done, dtype=torch.long)
        self.episode_length_buf += 1
        self.episode_length_buf[dones.bool()] = 0
        # The deadline is a scored failure in these finite-horizon tasks.
        return self.get_observations(), torch.tensor(rewards, dtype=torch.float32), dones, {}


class TerrainRunner(PPORunner):
    checkpoint_key = "spark_g1_terrain"

    def __init__(self, env, log_dir):
        recipe = env.cfg
        config = ppo_config(
            num_envs=env.num_envs,
            steps_per_env=recipe["steps_per_env"],
            hidden_dims=(128, 64),
            initial_noise_std=0.15,
            entropy_coef=0.0,
            learning_rate=recipe["learning_rate"],
            learning_rate_schedule="fixed",
        )
        # Avoid dropping the last samples in RSL's equal-sized minibatches.
        config["algorithm"]["num_mini_batches"] = math.gcd(
            env.num_envs, config["algorithm"]["num_mini_batches"]
        )
        super().__init__(env, config, log_dir, device="cpu")
        # Stochastic PPO still explores. Deterministic inference starts at
        # exactly the selected pretrained policy.
        final_layer = self.alg.policy.actor[-1]
        torch.nn.init.zeros_(final_layer.weight)
        torch.nn.init.zeros_(final_layer.bias)
        self.initialization = dict(
            base_policy=recipe["base_policy"], optimizer="fresh", correction="zero"
        )

    def checkpoint_metadata(self):
        return dict(super().checkpoint_metadata(), terrain=self.env.cfg)

    def validate_resume(self, saved):
        super().validate_resume(saved)
        if saved.get("terrain") != self.env.cfg:
            raise ValueError(
                "Resume requires the same terrain recipe. Use --initialize-from to transfer."
            )

    def initialize_from(self, path):
        checkpoint = torch.load(path, weights_only=False, map_location="cpu")
        saved = (checkpoint.get("infos") or {}).get(self.checkpoint_key, {})
        parent = saved.get("terrain", {})
        if saved.get("schema") != 1 or any(
            parent.get(k) != self.env.cfg[k] for k in ("schema", "base_policy", "max_delta_rad")
        ):
            raise ValueError(
                "Transfer requires a G1 terrain checkpoint with the same base and correction bound"
            )
        self.alg.policy.load_state_dict(checkpoint["model_state_dict"])
        self.initialization = dict(
            base_policy=self.env.cfg["base_policy"],
            optimizer="fresh",
            parent_checkpoint_sha256=file_sha256(path),
            parent_completed_iterations=saved["completed_iterations"],
        )
