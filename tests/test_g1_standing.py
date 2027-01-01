"""Checks for the optional case-02 training and export path."""

import json
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spark_pipeline")
pytest.importorskip("mujoco")

from spark_lab.locomotion.unitree_g1 import train_standing as train
from spark_lab.locomotion.unitree_g1.training.standing import (
    Agent,
    StandingEnv,
    _next_seed,
    advantages,
    collect,
    optimize,
)
from spark_pipeline.autonomy.unitree_g1_motion.standing_batch import specification


def test_gae_bootstraps_only_at_the_time_limit_and_never_across_resets():
    # World 0 times out at the first step. World 1 falls at the second step.
    values = torch.tensor([[1.0, 1.0], [4.0, 4.0], [7.0, 7.0]])
    end = torch.tensor([[8.0, 4.0], [7.0, 12.0], [8.0, 8.0]])
    rewards = torch.ones_like(values)
    fall = torch.tensor([[False, False], [False, True], [False, False]])
    limit = torch.tensor([[True, False], [False, False], [True, True]])
    adv = advantages(rewards, values, end, fall, limit, gamma=1.0, gae_lambda=1.0)
    assert adv.tolist() == [[8, 1], [6, -3], [2, 2]]
    with pytest.raises(ValueError, match="aligned"):
        advantages(rewards, values, end[:2], fall, limit)


@pytest.mark.parametrize("mode", ["proprio", "depth", "privileged", "surround"])
def test_restore_reproduces_policy_optimizer_and_sampling(tmp_path, mode):
    spec = specification(mode)
    generator = train._rng("cpu", 328)
    obs = torch.randn(5, spec["actor_dim"], generator=generator)
    actor = Agent(spec)
    optimizer = torch.optim.Adam(actor.parameters())
    old = actor.actor(obs).detach()
    draw = old + torch.randn(old.shape, generator=generator) * actor.sigma
    data = dict(
        obs=obs,
        critic=torch.randn(5, spec["critic_dim"], generator=generator),
        raw=draw,
        logp=actor.log_prob(old, draw),
        adv=torch.linspace(-1, 1, 5),
        returns=torch.ones(5),
    )
    stats = optimize(actor, optimizer, data, generator, epochs=1, minibatch=4)
    assert stats["actor_l2_update"] > 0
    assert stats["steps"] == 2
    assert np.isfinite(stats["losses"]).all()
    checkpoint = tmp_path / "stored.pt"
    train._checkpoint(checkpoint, actor, optimizer, generator, "original", 2)
    sample = torch.rand(12, generator=generator)
    other = Agent(spec)
    other_adam = torch.optim.Adam(other.parameters())
    new_rng = train._rng("cpu", 123)
    with pytest.raises(ValueError, match="Checkpoint"):
        train._restore(checkpoint, other, other_adam, new_rng, "other", 2)
    train._restore(checkpoint, other, other_adam, new_rng, "original", 2)
    assert torch.equal(actor.actor(obs), other.actor(obs))
    assert torch.equal(sample, torch.rand(12, generator=new_rng))
    for a, b in zip((actor, optimizer, generator), (other, other_adam, new_rng), strict=True):
        assert a is not b
    optimize(actor, optimizer, data, generator)
    optimize(other, other_adam, data, new_rng)
    assert torch.equal(actor.actor(obs), other.actor(obs))


def test_seed_blocks_cannot_reuse_training_episodes():
    config = dict(seed=46, horizon=13, worlds=5)
    seeds = [
        seed + config["worlds"] * resets
        for index in range(4)
        for seed in train._seed_block(config, index)
        for resets in range(14)
    ]
    assert sorted(seeds) == list(range(46, 46 + 4 * 5 * 14))


def test_autoreset_does_not_repeat_sparse_initial_seeds():
    starts = [41, 44, 47]
    future = [_next_seed(starts, i, n) for n in range(1, 5) for i in range(3)]
    assert future == list(range(48, 60))
    assert _next_seed([41, 42, 43], 2, 3) == 52


def _require_backend():
    pytest.importorskip("mjlab")
    if not torch.cuda.is_available():
        pytest.skip("Needs the optional mjlab CUDA environment")


def test_time_limits_and_partial_autoreset_preserve_old_inputs_and_terminal_history(monkeypatch):
    _require_backend()
    env = StandingEnv([610, 611], mode="depth", enabled=[True, False], horizon=4, device="cuda:0")
    try:
        # Force a termination in just one row to exercise the reset path with real frames.
        outcome = env._outcome

        def stop_row(info):
            reward, done, truncated, signals = outcome(info)
            done[1] = True
            return reward, done, truncated, signals

        monkeypatch.setattr(env, "_outcome", stop_row)
        raw = torch.full((2, 12), 0.5, device=env.device)
        actor, critic, _, term, trunc, info = env.step(raw)
        assert term.tolist() == [False, True] and not trunc.any()
        assert env.batch.state["tick"].tolist() == [4, 0]
        assert env.batch.state["camera"]["capture_tick"].tolist() == [[0, 4], [-1, 0]]
        assert info["episode"].tolist() == [0, 0]
        assert info["terminal_tick"].tolist() == [4, 4]
        for full, old in [(actor, info["terminal_observation"]), (critic, info["terminal_critic"])]:
            assert torch.equal(full[0], old[0])
            assert not torch.equal(full[1], old[1])
        assert [s["seed"] for s in env.batch.inputs] == [610, 613]
        assert env.episodes[0]["input"]["seed"] == 611
        assert not env.batch.inputs[1]["enabled"]
        monkeypatch.setattr(env, "_outcome", outcome)
        for i in range(3):
            *_, term, trunc, info = env.step(raw, auto_reset=False, end_rollout=i == 2)
        assert not term.any() and trunc.all()
        assert info["terminal_tick"].tolist() == [16, 12]
        assert [e["reason"] for e in env.episodes] == [
            "training_fall",
            "time_limit",
            "rollout_boundary",
        ]
        with pytest.raises(RuntimeError, match="terminal"):
            env.step(raw)
        env.reset([700, 701])
        assert env.episodes == []
        agent = Agent(env.batch.spec).to(env.device)
        _, audit = collect(env, agent, train._rng(env.device, 123))
        assert audit["truncated"][-1].all()
        assert not audit["truncated"][:-1].any()
        assert not audit["terminated"].any()
    finally:
        env.close()


def test_checkpoint_resume_and_export_hashes(tmp_path):
    _require_backend()
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    config = dict(
        mode="depth",
        worlds=2,
        quiet=1,
        device="cuda:0",
        horizon=4,
        updates=2,
        seed=765,
        epochs=1,
        minibatch=4,
        lr=3e-4,
    )
    first = train.train(tmp_path, config, stop_after=1)
    assert first[0]["reload_identical"]
    assert not (tmp_path / "summary.json").exists()
    both = train.train(tmp_path, config)
    assert len(both) == 2 and both[:1] == first
    assert both[1]["export"]["onnx_max_abs_error"] < 1e-4
    assert json.loads((tmp_path / "summary.json").read_text())["completed"] == 2
    assert train.train(tmp_path, config) == both
    with pytest.raises(ValueError, match="differs"):
        train.train(tmp_path, dict(config, seed=1))
    (tmp_path / "update-0001" / "export" / "policy.onnx").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="digest"):
        train.train(tmp_path, config)
