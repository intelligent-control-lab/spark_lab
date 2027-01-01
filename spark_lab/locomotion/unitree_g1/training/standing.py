"""Bounded G1 standing residuals in batched mjlab worlds.

Training rewards and episode cuts are local to SPARK Lab. Only ordinary
MuJoCo benchmark replay determines whether a policy completed a safe task.
"""

import math

import torch
from torch import nn

from spark_pipeline.autonomy.unitree_g1_motion.standing_batch import StandingBatch
from spark_policy.control.whole_body.unitree_g1 import standing_residual as residual


def _next_seed(starts, row, generation):
    # Reserve disjoint progressions even for non-contiguous starting seeds.
    # Sequential seed blocks retain the exact assignment used by the CLI.
    return max(starts) + 1 + row + (generation - 1) * len(starts)


class StandingEnv:
    """Auto-resetting training interface with a separate privileged critic."""

    def __init__(self, seeds, *, mode, device, enabled=None, horizon=None):
        self.batch = StandingBatch(seeds, mode=mode, device=device, enabled=enabled)
        self.device = self.batch.device
        self.count = len(seeds)
        self.bounds = torch.tensor(residual.ACTION_LIMITS_RAD, device=self.device)
        self.horizon = self.batch.horizon if horizon is None else horizon
        if type(self.horizon) != int or not 1 <= self.horizon <= self.batch.horizon:
            self.close()
            raise ValueError("Training horizon must fit inside the case-02 timed hold")
        self.bad_ticks = torch.zeros(self.count, device=self.device, dtype=torch.long)
        self._needs_reset = False
        self._generations = [0] * self.count
        self._seeds = list(seeds)
        self.episodes = []

    def reset(self, seeds, *, enabled=None):
        state = self.batch.reset(seeds=seeds, enabled=enabled)
        self._needs_reset = False
        self._generations = [0] * self.count
        self._seeds = list(seeds)
        self.bad_ticks.zero_()
        self.episodes = []
        return state

    def _outcome(self, info):
        q = self.batch.state["qpos"]
        # Level deck at the world origin. R_zz from the WXYZ pelvis orientation.
        up = (1 - 2 * q[:, 4:6].square().sum(-1)).clamp(-1, 1)
        error = q[:, :2].norm(dim=-1)
        bad = (q[:, 2] < 0.32) | (up < math.cos(1.12))
        self.bad_ticks = torch.where(bad, self.bad_ticks + 1, 0)
        # This training shortcut uses nine control samples. Official fall
        # scoring additionally considers loading and flight at the physics rate.
        terminated = self.bad_ticks >= 9
        truncated = (
            self.batch.state["tick"] >= self.horizon * self.batch.plant.control_decimation
        ) & ~terminated
        counts = torch.stack([s["counts"] for s in info["substeps"]], dim=1)
        contacts = counts.amax(1) > 0
        effort = (info["correction"] / self.bounds).square().mean(1)
        slew = ((info["correction"] - info["previous"]) / self.bounds).square().mean(1)
        reward = dict(
            upright=0.04 * up,
            drift=-0.10 * (error / 0.1).square().clamp(max=4),
            impact=-1.5 * contacts[:, 3].float(),
            forbidden=-2.0 * contacts[:, 1:3].any(dim=1).float(),
            effort=-0.015 * effort,
            slew=-0.025 * slew,
            fall=-10.0 * terminated.float(),
        )
        return (
            sum(reward.values()),
            terminated,
            truncated,
            dict(
                components=reward,
                contacts=contacts,
                counts=counts,
                position_error_m=error,
                up=up,
            ),
        )

    def step(self, action, *, auto_reset=True, end_rollout=False):
        """Store the old endpoint, then reset only the terminated or truncated rows."""
        if self._needs_reset:
            raise RuntimeError("An unreset terminal episode cannot advance")
        actor, critic, info = self.batch.step(action)
        reward, terminated, truncated, signals = self._outcome(info)
        # An early fall may have started another episode within this rollout.
        # Account for that shorter tail before switching to a fresh seed block.
        partial = ~terminated & ~truncated & end_rollout
        truncated = truncated | partial
        done = terminated | truncated
        state = self.batch.state
        info.update(
            signals,
            terminal_mask=done,
            terminal_observation=actor,
            terminal_critic=critic,
            terminal_tick=state["tick"],
            episode=state["episode"],
        )
        rows = torch.nonzero(done).flatten().tolist()
        if rows:
            for i in rows:
                self.episodes.append(
                    dict(
                        row=i,
                        episode=int(state["episode"][i]),
                        input=self.batch.inputs[i],
                        end_tick=int(state["tick"][i]),
                        reason=(
                            "training_fall"
                            if bool(terminated[i])
                            else "rollout_boundary"
                            if bool(partial[i])
                            else "time_limit"
                        ),
                    )
                )
            if auto_reset:
                for i in rows:
                    self._generations[i] += 1
                seeds = [_next_seed(self._seeds, i, self._generations[i]) for i in rows]
                actor, critic = self.batch.reset(rows, seeds=seeds)
                self.bad_ticks[rows] = 0
            else:
                self._needs_reset = True
        return actor, critic, reward, terminated, truncated, info

    def close(self):
        self.batch.close()


class DepthActor(nn.Module):
    """Small causal image encoder with a separate proprioceptive branch."""

    def __init__(self, views=1):
        super().__init__()
        self.views = views
        self.vision = nn.Sequential(
            nn.Conv2d(4, 8, 5, stride=2, padding=2),
            nn.ELU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.ELU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
        )
        self.head = _mlp(residual.PROPRIO_DIM + self.views * 16 * 3 * 4, residual.ACTION_DIM)

    def forward(self, obs):
        # Group both depth frames and both masks for each view. Share the
        # encoder, then preserve viewing direction in the head's input order.
        images = obs[:, residual.PROPRIO_DIM :].reshape(-1, 4, self.views, 48, 64)
        by_view = images.transpose(1, 2).reshape(-1, 4, 48, 64)
        encoded = self.vision(by_view).reshape(-1, self.views * 16 * 3 * 4)
        return self.head(torch.cat((obs[:, : residual.PROPRIO_DIM], encoded), dim=1))


def _mlp(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 96), nn.ELU(), nn.Linear(96, 64), nn.ELU(), nn.Linear(64, outputs)
    )


class Agent(nn.Module):
    """Gaussian residual in raw coordinates. Only the actor mean is exported."""

    def __init__(self, spec):
        super().__init__()
        self.actor_obs_normalizer = nn.Identity()
        self.actor = (
            DepthActor(views=len(spec["camera"].get("mount_yaws_deg", [0])))
            if spec["camera"] is not None
            else _mlp(spec["actor_dim"], residual.ACTION_DIM)
        )
        head = self.actor.head if isinstance(self.actor, DepthActor) else self.actor
        nn.init.orthogonal_(head[-1].weight, gain=0.01)
        nn.init.zeros_(head[-1].bias)
        self.critic = _mlp(spec["critic_dim"], 1)
        self.register_buffer("sigma", torch.tensor(0.08))

    def log_prob(self, mean, action):
        # The same deterministic bounded transformation is applied after
        # sampling on every update. PPO's likelihood ratio uses the raw draw.
        return -0.5 * ((action - mean) / self.sigma).square().sum(dim=-1)


def advantages(rewards, values, next_values, terminated, truncated, *, gamma=0.99, gae_lambda=0.95):
    """Bootstrap time limits on the *old* observation. Never carry GAE across reset."""
    if rewards.shape != values.shape or any(
        x.shape != values.shape for x in (next_values, terminated, truncated)
    ):
        raise ValueError("Expected all transition tensors to be aligned")
    residuals = rewards + gamma * (~terminated) * next_values - values
    result = torch.empty_like(values)
    adv = torch.zeros_like(values[0])
    for k in reversed(range(len(values))):
        adv = residuals[k] + gamma * gae_lambda * ~(terminated[k] | truncated[k]) * adv
        result[k] = adv
    return result


@torch.no_grad()
def collect(env, agent, generator):
    """Collect a fixed number of real decisions and retain per-world evidence."""
    actor, critic = env.batch.observe()
    rollout = []
    evidence = []
    for step in range(env.horizon):
        mean = agent.actor(actor)
        draw = mean + agent.sigma * torch.randn(mean.shape, device=mean.device, generator=generator)
        values = agent.critic(critic).squeeze(-1)
        next_actor, next_critic, reward, terminated, truncated, info = env.step(
            draw, auto_reset=step + 1 < env.horizon, end_rollout=step + 1 == env.horizon
        )
        endpoint = agent.critic(info["terminal_critic"]).squeeze(-1)
        rollout.append(
            dict(
                obs=actor,
                critic=critic,
                raw=draw,
                logp=agent.log_prob(mean, draw),
                value=values,
                reward=reward,
                next_value=endpoint,
                terminated=terminated,
                truncated=truncated,
                nominal=info["nominal"],
            )
        )
        evidence.append(
            dict(
                episode=info["episode"],
                tick=info["terminal_tick"],
                contacts=info["counts"],
                launches=torch.stack([s["launched"] for s in info["substeps"]], dim=1),
                active=torch.stack([s["active"] for s in info["substeps"]], dim=1),
                position_error_m=info["position_error_m"],
                up=info["up"],
                correction=info["correction"],
                limited=info["limited"],
                target=info["target"],
                **{"reward_" + k: v for k, v in info["components"].items()},
            )
        )
        actor, critic = next_actor, next_critic
    data = {k: torch.stack([r[k] for r in rollout]) for k in rollout[0]}
    stats = {k: torch.stack([item[k] for item in evidence]) for k in evidence[0]}
    stats.update({k: data[k] for k in ("terminated", "truncated", "reward")})
    adv = advantages(
        data["reward"], data["value"], data["next_value"], data["terminated"], data["truncated"]
    )
    data["returns"] = adv + data["value"]
    data["adv"] = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    if not all(torch.isfinite(value).all() for value in data.values()):
        raise FloatingPointError("Nonfinite rollout")
    return {k: v.flatten(0, 1) for k, v in data.items()}, stats


def optimize(agent, optimizer, batch, generator, *, epochs=2, minibatch=128):
    """Clipped actor-critic updates. Reject nonfinite gradients and unchanged actors."""
    before = torch.cat([p.detach().flatten() for p in agent.actor.parameters()])
    count = len(batch["obs"])
    losses = []
    for epoch in range(epochs):
        for idx in torch.randperm(count, device=before.device, generator=generator).split(
            minibatch
        ):
            mean = agent.actor(batch["obs"][idx])
            logp = agent.log_prob(mean, batch["raw"][idx])
            ratio = (logp - batch["logp"][idx]).exp()
            surrogate = batch["adv"][idx]
            policy = -torch.minimum(ratio * surrogate, ratio.clamp(0.8, 1.2) * surrogate).mean()
            value = agent.critic(batch["critic"][idx]).squeeze(-1)
            critic = (value - batch["returns"][idx]).square().mean()
            loss = policy + 0.5 * critic
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(agent.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(
                torch.stack([loss.detach(), policy.detach(), critic.detach(), norm.detach()])
            )
    after = torch.cat([p.detach().flatten() for p in agent.actor.parameters()])
    delta = (after - before).norm()
    values = torch.stack(losses)
    if not (
        delta > 0
        and torch.isfinite(values).all()
        and all(torch.isfinite(p).all() for p in agent.parameters())
    ):
        raise FloatingPointError("Failed to obtain a finite actor update")
    return dict(
        steps=len(losses),
        loss_columns=["total", "policy", "critic", "preclip_gradient_norm"],
        losses=values.tolist(),
        actor_l2_update=float(delta),
    )
