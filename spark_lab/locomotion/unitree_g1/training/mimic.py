"""G1 motion clips and simulation adapter for model-based joint tracking."""

import math

import numpy as np
import torch
from torch import nn

from spark_lab.mimic import DeltaModel, fit_dynamics, fit_tracker
from spark_pipeline.autonomy.unitree_g1_motion.whole_body_tracking import prepare_reference
from spark_pipeline.autonomy.unitree_g1_motion.wbt import MAX_TILT, MIN_HEIGHT, open_plant
from spark_policy.control.whole_body.unitree_g1.mimic import (
    JOINTS,
    OBS_DIM,
    ROOT_OBS_DIM,
    POSITION_BOUNDS,
    STATE_DIM,
)
from spark_robot import UnitreeG1WholeBodyDynamic1Config
from spark_task.autonomy.whole_body_tracking import reference_clip


class JointTracker(nn.Module):
    """A bounded correction to each PD target, initialized to the PD baseline."""

    def __init__(self, max_delta_rad, track_root=False):
        super().__init__()
        self.bound = max_delta_rad
        self.track_root = track_root
        self.state_dim = STATE_DIM + 2 * track_root
        self.net = nn.Sequential(
            nn.Linear(ROOT_OBS_DIM - 2 if track_root else OBS_DIM, 128),
            nn.ELU(),
            nn.Linear(128, JOINTS),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        state, target = obs[:, : self.state_dim], obs[:, self.state_dim :]
        if self.track_root:
            state = canonical_state(state)
        error = motor_error(state, target[:, :JOINTS])
        # Convert velocities to changes in position over a short interval.
        features = torch.cat((state[:, :34], 0.05 * state[:, 34:STATE_DIM], 10.0 * error), dim=1)
        if self.track_root:
            features = torch.cat((features, root_error(state, target)), dim=1)
        return self.bound * torch.tanh(self.net(features))


def canonical_state(state):
    # Pick the same hemisphere for q and -q, even at a half turn.
    quat = state[:, 1:5]
    pivot = quat.gather(1, quat.abs().argmax(dim=1, keepdim=True))
    return torch.cat((state[:, :1], torch.where(pivot < 0, -quat, quat), state[:, 5:]), dim=1)


def motor_error(state, target):
    return target - state[:, 5 : 5 + JOINTS]


def root_error(state, reference):
    # Use differences so a common horizontal translation leaves the action unchanged.
    xyz = torch.cat((state[:, STATE_DIM:], state[:, :1]), dim=1)
    w, x, y, z = nn.functional.normalize(state[:, 1:5], dim=1).unbind(dim=1)
    rotation = torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=1,
    )
    return reference[:, JOINTS:] - torch.cat((xyz, rotation), dim=1)


def tracking_command(reference, correction):
    return reference[:, :JOINTS] + correction


def tracking_cost(state, reference, correction):
    # qpos[2:] starts with z, qw, qx, qy, qz. Penalize root tilt, allowing yaw.
    tilt = state[:, 2:4].square().sum(1)
    error = motor_error(state, reference[:, :JOINTS]).square().mean(1)
    if state.shape[1] > STATE_DIM:
        root = root_error(state, reference)
        error = error + root[:, :3].square().mean(1) + 0.1 * root[:, 3:].square().mean(1)
    return 1000 * (error + 0.05 * tilt + 0.08 * correction.square().mean(1))


class MujocoWorlds:
    """Scalar SPARK agents for small CPU runs without mjlab."""

    def __init__(self, stack, count):
        self.agents = [
            open_plant(stack, UnitreeG1WholeBodyDynamic1Config(), viewer=False)
            for _ in range(count)
        ]

    def _state(self):
        def batch(name):
            return torch.as_tensor(
                np.stack([getattr(a.data, name) for a in self.agents]), dtype=torch.float32
            )

        return batch("qpos"), batch("qvel")

    def reset(self, qpos, qvel):
        for agent, pose, velocity in zip(self.agents, qpos.numpy(), qvel.numpy(), strict=True):
            agent.reset({"reset_dof_pos": pose, "reset_dof_vel": velocity})
        return self._state()

    def step(self, target, kp, kd):
        for agent, angles in zip(self.agents, target.numpy(), strict=True):
            agent.step(
                angles,
                action_info=dict(
                    target_actuated_pos=angles,
                    target_actuated_kps=kp.numpy(),
                    target_actuated_kds=kd.numpy(),
                ),
            )
        return self._state()


class _ReferenceWindows:
    """Gather only the sampled horizons, sharing clips across simulator copies."""

    def __init__(self, references, ticks, ids, horizon):
        self.windows = references.unfold(1, horizon + 1, 1).transpose(-1, -2)
        self.ticks = ticks
        self.ids = ids % len(references)
        self.shape = (len(ticks), horizon + 1, references.shape[-1])

    def __getitem__(self, index):
        return self.windows[self.ids[index], self.ticks[index]]


class ReferenceBatch:
    """Group different-length clips and keep every training window in its clip."""

    def __init__(self, stack, recipe, motion):
        device = recipe["device"]
        self.period = UnitreeG1WholeBodyDynamic1Config().simulator_dynamics.control_period
        self.track_root = recipe.get("track_root", False)
        self.horizon = recipe["horizon"]
        self.copies = recipe["copies"]
        self.clip_steps = recipe.get("window_steps")
        self.clearance = None
        if recipe.get("clearance_m") is not None:
            from .clearance import ReferenceClearance

            self.clearance = ReferenceClearance(recipe["clearance_m"])
        self.bank = None
        if recipe.get("manifest_sha256"):
            from spark_task.autonomy.reference_bank import ReferenceBank

            self.bank = ReferenceBank.from_manifest(motion)
            self.sequences = self.bank.names("train")
            count = min(len(self.sequences), recipe["clips_per_round"])
        else:
            count = len(recipe["cases"])
        _, _, kp, kd = prepare_reference("g1_squat")
        self.count = count
        self.kp = torch.as_tensor(kp, device=device, dtype=torch.float32)
        self.kd = torch.as_tensor(kd, device=device, dtype=torch.float32)
        self.low, self.high = torch.as_tensor(POSITION_BOUNDS, device=device, dtype=torch.float32)
        if self.bank is None:
            self.clips = [(name, reference_clip(motion)) for name in recipe["cases"]]
            if not self.clip_steps:
                self._prepare(self.clips)
        if recipe["backend"] == "mjlab":
            from spark_agent.simulation.mjlab import G1MjlabBatch

            self.worlds = G1MjlabBatch(count * self.copies, device=device)
            stack.callback(self.worlds.close)
        else:
            self.worlds = MujocoWorlds(stack, count * self.copies)

    def _prepare(self, clips):
        from scipy.spatial.transform import Rotation
        from spark_task.autonomy.whole_body_tracking import whole_body_case

        lengths, poses, velocities, references = [], [], [], []
        self.selected = []
        for name, clip in clips:
            if clip is not None and clip.has_root != self.track_root:
                raise ValueError("All references in a training batch must agree on root tracking")
            if clip is None:
                ref = whole_body_case(name).requirements[0]
                duration = ref.times_s[-1]
            else:
                duration = clip.duration_s
            total = max(1, math.ceil(duration / self.period - 1e-9))
            steps = min(total, self.clip_steps or total)
            first = torch.randint(total - steps + 1, ()).item() if total > steps else 0
            times = (first + np.arange(steps + 1)) * self.period
            lengths.append(steps)
            self.selected.append(dict(sequence=name, first_step=first, steps=steps))
            if self.track_root:
                pose, velocity = clip.state(times[0])
                sample = clip.sample(times)
                matrix = Rotation.from_quat(sample.root_quat_w[:, [1, 2, 3, 0]]).as_matrix()
                goals = np.concatenate(
                    (sample.positions_rad, sample.root_pos_w, matrix.reshape(-1, 9)), axis=1
                )
            else:
                _, pose, _, _ = prepare_reference(name, clip)
                velocity = np.zeros(35)
                goals = (
                    np.array([ref.target(t) for t in times])
                    if clip is None
                    else clip.sample(times).positions_rad
                )
                if first:
                    raise ValueError("Random start windows require a root trajectory")
            poses.append(pose)
            velocities.append(velocity)
            references.append(goals)
        self.steps = max(lengths)

        def batch(values):
            return torch.as_tensor(np.stack(values), device=self.kp.device, dtype=torch.float32)

        self.length = torch.tensor(lengths, device=self.kp.device).repeat(self.copies)
        self.starts = batch(poses).repeat(self.copies, 1)
        self.velocities = batch(velocities).repeat(self.copies, 1)
        padded = [
            np.pad(x, ((0, self.steps + self.horizon - len(x)), (0, 0)), mode="edge")
            for x in references
        ]
        self.references = batch(padded)
        if self.clearance is not None:
            self.clearance.prepare(padded, self.kp.device)

    def _state(self, q, v):
        if self.track_root:
            return canonical_state(torch.cat((q[:, 2:], v, q[:, :2]), dim=1))
        return torch.cat((q[:, 2:], v), dim=1)

    def transition_input(self, state, target):
        return motor_error(state, target.clamp(self.low, self.high))

    @torch.no_grad()
    def collect(self, actor, noise, *, lazy_windows=False):
        if self.bank is not None:
            indices = torch.randperm(len(self.sequences))[: self.count].tolist()
            self._prepare([(self.sequences[i], self.bank.load(self.sequences[i])) for i in indices])
        elif self.clip_steps:
            self._prepare(self.clips)
        q, v = self.worlds.reset(self.starts, self.velocities)
        state = self._state(q, v)
        active = torch.ones_like(self.length, dtype=torch.bool)
        states, controls, masks = [state], [], []
        for i in range(self.steps):
            reference = self.references[:, i].repeat(self.copies, 1)
            correction = actor(torch.cat((state, reference), dim=1))
            exploratory = correction + noise * torch.randn_like(correction)
            target = (reference[:, :JOINTS] + exploratory.clamp(-actor.bound, actor.bound)).clamp(
                self.low, self.high
            )
            q, v = self.worlds.step(target, self.kp, self.kd)
            masks.append(active & (i < self.length))
            controls.append(motor_error(state, target))
            state = self._state(q, v)
            states.append(state)
            # Do not train on the trajectories after a fall. The benchmark
            # separately scores all contacts and stability in scalar MuJoCo.
            upright = 1 - 2 * q[:, 4:6].square().sum(1)
            active = active & (q[:, 2] >= MIN_HEIGHT) & (upright >= math.cos(MAX_TILT))
        states = torch.stack(states)
        if not torch.isfinite(states).all():
            raise ValueError("Non-finite simulation state")
        ticks, ids = torch.where(torch.stack(masks))
        windows = _ReferenceWindows(self.references, ticks, ids, self.horizon)
        return (
            states[ticks, ids],
            torch.stack(controls)[ticks, ids],
            states[ticks + 1, ids],
            windows if lazy_windows else windows[:],
            self.length[ids] - ticks,
        )


class MimicTrainer:
    """Alternate simulator collection, world model fitting and actor optimization."""

    def __init__(self, recipe, *, actor_factory=JointTracker, cost=tracking_cost):
        self.recipe = recipe
        self.cost = cost
        track_root = recipe.get("track_root", False)
        self.actor = actor_factory(recipe["max_delta_rad"], track_root=track_root).to(
            recipe["device"]
        )
        self.world = DeltaModel(
            STATE_DIM + 2 * track_root, JOINTS, invariant_dims=(-2, -1) if track_root else ()
        ).to(recipe["device"])
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=recipe["learning_rate"])
        self.world_optimizer = torch.optim.Adam(self.world.parameters(), lr=0.001)
        self.iteration = 0

    def update(self, batch):
        state, control, following, windows, remaining = batch.collect(
            self.actor, self.recipe["noise_rad"], lazy_windows=True
        )
        world_error = fit_dynamics(
            self.world,
            self.world_optimizer,
            state,
            control,
            following,
            initialize=self.iteration == 0,
            updates=self.recipe["world_updates"],
            batch_size=self.recipe["batch_size"],
        )
        cost = fit_tracker(
            self.actor,
            self.actor_optimizer,
            self.world,
            state,
            windows,
            remaining,
            transition=batch.transition_input,
            command=tracking_command,
            cost=self.cost,
            auxiliary_cost=batch.clearance.bind(windows) if batch.clearance is not None else None,
            updates=self.recipe["actor_updates"],
            batch_size=self.recipe["batch_size"],
        )
        self.iteration += 1
        metrics = dict(
            iteration=self.iteration,
            transitions=len(state),
            windows=batch.selected,
            normalized_prediction_rmse=world_error,
            imagined_cost=cost,
        )
        if batch.clearance is not None:
            metrics["clearance_planes"] = len(batch.clearance.labels) - 1
        sample = torch.cat((state[:16], windows[:16][:, 0]), dim=1)
        return metrics, sample

    def checkpoint(self):
        return dict(
            recipe=self.recipe,
            completed_iterations=self.iteration,
            actor=self.actor.state_dict(),
            world=self.world.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(),
            world_optimizer=self.world_optimizer.state_dict(),
            rng_state=torch.get_rng_state(),
            cuda_rng_state=torch.cuda.get_rng_state(self.recipe["device"])
            if self.recipe["device"].startswith("cuda")
            else None,
        )

    def restore(self, saved):
        if saved["recipe"] != self.recipe:
            raise ValueError("Cannot resume with a different G1 tracking recipe")
        self.iteration = saved["completed_iterations"]
        for key in ("actor", "world", "actor_optimizer", "world_optimizer"):
            getattr(self, key).load_state_dict(saved[key])
        torch.set_rng_state(saved["rng_state"])
        if saved["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng_state"], self.recipe["device"])
