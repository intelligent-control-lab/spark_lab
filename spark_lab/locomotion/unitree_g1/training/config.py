"""Validated 29-DoF training recipes, importable without Isaac or Torch."""

from dataclasses import dataclass, field
import math
from spark_task.utils.ballistics import LOCOMOTION_BALL_MAX_ANGULAR_VELOCITY_DEG_S

DEFAULT_WEIGHTS = dict(
    track_linear=1.0,
    track_angular=0.5,
    alive=0.15,
    linear_z=-2.0,
    angular_xy=-0.05,
    joint_velocity=-0.001,
    joint_acceleration=-2.5e-7,
    action_rate=-0.05,
    joint_limits=-5.0,
    energy=-2e-5,
    arms=-0.1,
    waist=-1.0,
    hips=-1.0,
    orientation=-5.0,
    base_height=-10.0,
    gait=0.5,
    slide=-0.2,
    clearance=1.0,
    undesired_contact=-1.0,
)
AVOID_WEIGHTS = dict(collision=-20.0, proximity=-5.0, approaching=-2.0, termination=-200.0)


@dataclass
class LocomotionTrainingConfig:
    family: str = "avoid"
    num_envs: int = 1024
    seed: int = 42
    device: str = "cuda:0"
    actuator_mode: str = "implicit"
    allow_self_collision: bool = True
    randomize_initial_episode_length: bool = True
    # Unitree reset_joints_by_scale multiplies zero default velocities by
    # (-1, 1), leaving them zero. Nonzero bounds are an optional perturbation.
    reset_joint_velocity: tuple = (0.0, 0.0)
    episode_seconds: float = 20.0
    observation_noise: bool = True
    push_interval: float = 5.0  # Zero disables the event; a zero velocity range does not.
    push_velocity: tuple = (-0.5, 0.5)
    command_interval: float = 10.0
    launch_interval: tuple = (3.0, 5.0)
    command_x: tuple = (-0.5, 1.0)
    command_y: tuple = (0.0, 0.0)
    command_yaw: tuple = (0.0, 0.0)
    standing_probability: float = 0.02
    command_curriculum: bool = True
    command_curriculum_sampling: str = "window"
    command_initial_extent: float = 0.1
    command_increment: float = 0.1
    command_success_threshold: float = 0.8
    # Measured in control steps per environment, independent of environment count.
    ball_warmup_steps: int = 12000
    ball_episode_probability: float = 1.0
    ball_max_angular_velocity_deg_s: float = LOCOMOTION_BALL_MAX_ANGULAR_VELOCITY_DEG_S
    domain_randomization: bool = True
    static_friction: tuple = (0.3, 1.0)
    dynamic_friction: tuple = (0.3, 1.0)
    restitution: tuple = (0.0, 0.0)
    material_buckets: int = 64
    torso_mass_delta: tuple = (-1.0, 3.0)
    reward_weights: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.allow_self_collision, bool):
            raise ValueError("allow_self_collision must be a boolean")
        if self.actuator_mode not in {"implicit", "legacy_explicit"}:
            raise ValueError("actuator_mode must be implicit or legacy_explicit")
        if self.family not in {"push", "avoid"}:
            raise ValueError("family must be push or avoid")
        if self.command_curriculum_sampling not in {"window", "boundary"}:
            raise ValueError("command_curriculum_sampling must be window or boundary")
        allowed = set(DEFAULT_WEIGHTS) | {"termination", "stand_still"}
        if self.family == "avoid":
            allowed.update(AVOID_WEIGHTS)
        if not isinstance(self.reward_weights, dict) or set(self.reward_weights) - allowed:
            raise ValueError("Unknown reward weight for this task family")
        if not all(math.isfinite(value) for value in self.reward_weights.values()):
            raise ValueError("Reward weights must be finite")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("num_envs", "material_buckets"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.ball_warmup_steps, int) or self.ball_warmup_steps < 0:
            raise ValueError("ball_warmup_steps must be a nonnegative integer")
        for name in (
            "episode_seconds",
            "command_interval",
            "command_initial_extent",
            "command_increment",
            "ball_max_angular_velocity_deg_s",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.push_interval) or self.push_interval < 0:
            raise ValueError("push_interval must be finite and nonnegative (zero disables pushes)")
        if self.episode_seconds < 0.02:
            raise ValueError("episode_seconds must cover at least one control step")
        for name in (
            "standing_probability",
            "command_success_threshold",
            "ball_episode_probability",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in (
            "command_x",
            "command_y",
            "command_yaw",
            "push_velocity",
            "launch_interval",
            "static_friction",
            "dynamic_friction",
            "restitution",
            "torso_mass_delta",
            "reset_joint_velocity",
        ):
            bounds = getattr(self, name)
            if (
                len(bounds) != 2
                or not all(math.isfinite(v) for v in bounds)
                or bounds[0] > bounds[1]
            ):
                raise ValueError(f"Invalid {name} range")
            setattr(self, name, tuple(bounds))
        if self.launch_interval[0] <= 0:
            raise ValueError("launch_interval must be positive")
        for name in ("static_friction", "dynamic_friction", "restitution"):
            if getattr(self, name)[0] < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.restitution[1] > 1 or self.material_buckets > 64000:
            raise ValueError("Invalid restitution or PhysX material bucket count")

    def resolved_reward_weights(self):
        weights = dict(DEFAULT_WEIGHTS)
        if self.family == "avoid":
            weights.update(AVOID_WEIGHTS)
        weights.update(self.reward_weights)
        return weights

    @classmethod
    def for_family(cls, family, **overrides):
        defaults = dict(family=family)
        if family == "push":
            defaults.update(command_y=(-0.3, 0.3), command_yaw=(-0.2, 0.2), ball_warmup_steps=0)
        defaults.update(overrides)
        return cls(**defaults)


def ppo_config(
    *,
    num_envs,
    steps_per_env=24,
    hidden_dims=(512, 256, 128),
    save_interval=100,
    initial_noise_std=1.0,
    entropy_coef=0.01,
    learning_rate=0.001,
    learning_rate_schedule="adaptive",
):
    if min(num_envs, steps_per_env, save_interval, *hidden_dims) < 1 or not hidden_dims:
        raise ValueError("PPO sizes must be positive")
    if (
        not math.isfinite(initial_noise_std)
        or initial_noise_std <= 0
        or not math.isfinite(entropy_coef)
        or entropy_coef < 0
    ):
        raise ValueError(
            "Exploration standard deviation must be positive; entropy coefficient nonnegative"
        )
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if learning_rate_schedule not in {"adaptive", "fixed"}:
        raise ValueError("Learning-rate schedule must be adaptive or fixed")
    return dict(
        num_steps_per_env=steps_per_env,
        save_interval=save_interval,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        logger="tensorboard",
        policy=dict(
            class_name="ActorCritic",
            actor_hidden_dims=list(hidden_dims),
            critic_hidden_dims=list(hidden_dims),
            activation="elu",
            init_noise_std=initial_noise_std,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
        ),
        algorithm=dict(
            class_name="PPO",
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=entropy_coef,
            num_learning_epochs=5,
            num_mini_batches=min(4, num_envs),
            learning_rate=learning_rate,
            schedule=learning_rate_schedule,
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    )
