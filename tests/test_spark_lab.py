"""Exercise the library with a small tensor system, without G1 or a simulator."""

import copy
import json
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
import venv

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
pytest.importorskip("onnxruntime")
from tensordict import TensorDict

from spark_lab.distillation import fit_actor
from spark_lab.ppo import PPORunner, train_ppo
from spark_lab.preflight import training_preflight


def test_packaged_checkpoints_preserve_portable_rollout_provenance():
    from spark_lab.locomotion.unitree_g1.pretrained import load_checkpoint

    for name in ("walking", "avoidance"):
        path = load_checkpoint(name)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        record = json.loads(path.with_name("result.json").read_text())
        initialization = checkpoint["infos"]["spark_locomotion"]["initialization"]
        assert initialization == record["initialization"]
        while initialization.get("parent_initialization"):
            initialization = initialization["parent_initialization"]
        assert initialization["data"]
        for rollout in initialization["data"]:
            assert PureWindowsPath(rollout["path"]).name == rollout["path"]
            assert rollout["sha256"] and rollout["policy_sha256"]


def test_cuda_preflight_detects_compute_failure_after_device_discovery(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    full = torch.full

    def allocate(shape, value, *, dtype, device):
        assert device == torch.device("cuda:1")
        return full(shape, value, dtype=dtype, device="cpu")

    monkeypatch.setattr(torch, "full", allocate)
    assert training_preflight("cuda:1", require_cuda=True) == {}
    monkeypatch.setattr(torch, "full", lambda *args, **kwargs: torch.zeros((32, 32)))
    with pytest.raises(RuntimeError, match="incorrect result on cuda:1"):
        training_preflight("cuda:1")

    def broken_kernel(*args, **kwargs):
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(torch, "full", broken_kernel)
    with pytest.raises(RuntimeError, match="compute check failed on cuda:1: device unavailable"):
        training_preflight("cuda:1")


class PlanarSystem:
    """Two control inputs and multiple observation groups; no robot/task config."""

    device = "cpu"
    num_envs = 4
    num_actions = 2
    max_episode_length = 8

    def __init__(self):
        self.position = torch.ones(self.num_envs, 2)
        self.velocity = torch.zeros_like(self.position)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

    def get_observations(self):
        return TensorDict(
            {
                "position": self.position.clone(),
                "velocity": self.velocity.clone(),
                "state": torch.cat([self.position, self.velocity], -1),
                "goal": torch.zeros_like(self.position),
            },
            batch_size=[self.num_envs],
        )

    def step(self, actions):
        self.velocity = 0.8 * self.velocity + 0.1 * actions
        self.position += 0.1 * self.velocity
        reward = -self.position.square().sum(-1) - 0.01 * actions.square().sum(-1)
        self.episode_length_buf += 1
        done = self.episode_length_buf >= self.max_episode_length
        self.position[done] = 1.0
        self.velocity[done] = 0.0
        self.episode_length_buf[done] = 0
        return self.get_observations(), reward, done, {"time_outs": done}


def small_ppo_recipe():
    return dict(
        num_steps_per_env=4,
        save_interval=1,
        logger="tensorboard",
        obs_groups={"policy": ["position", "velocity"], "critic": ["state", "goal"]},
        policy=dict(
            class_name="ActorCritic",
            actor_hidden_dims=[8],
            critic_hidden_dims=[8],
            activation="tanh",
            init_noise_std=0.2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
        ),
        algorithm=dict(
            class_name="PPO",
            num_learning_epochs=2,
            num_mini_batches=2,
            clip_param=0.2,
            gamma=0.95,
            lam=0.9,
            value_loss_coef=1.0,
            entropy_coef=0.001,
            learning_rate=0.001,
            max_grad_norm=1.0,
            use_clipped_value_loss=True,
            schedule="fixed",
            desired_kl=0.01,
        ),
    )


def test_non_robot_ppo_updates_resume_and_exports_two_actions(tmp_path):
    torch.manual_seed(7)
    recipe = small_ppo_recipe()
    original = copy.deepcopy(recipe)
    first = tmp_path / "first"
    first.mkdir()
    runner = PPORunner(PlanarSystem(), recipe, first, device="cpu")
    before = runner.alg.policy.actor[0].weight.detach().clone()
    result = train_ppo(runner, output=first, iterations=2)
    assert recipe == original
    assert not torch.equal(before, runner.alg.policy.actor[0].weight)
    assert result["input_dimension"] == 4 and result["action_dimension"] == 2
    assert result["new_transitions"] == 32 and result["completed_iterations"] == 2
    assert "config_sha256" not in result
    assert result["onnx_max_abs_error"] < 1e-5
    second = tmp_path / "second"
    second.mkdir()
    resumed = PPORunner(PlanarSystem(), recipe, second, device="cpu")
    resumed.load(first / "checkpoint.pt")
    assert resumed.current_learning_iteration == 2
    assert resumed.alg.learning_rate == 0.001
    result = train_ppo(resumed, output=second, iterations=1)
    assert result["completed_iterations"] == 3
    checkpoint = torch.load(second / "checkpoint.pt", weights_only=False)
    assert checkpoint["infos"]["spark_lab"]["completed_iterations"] == 3
    # Same dimensions do not make a different observation ordering compatible.
    changed = small_ppo_recipe()
    changed["obs_groups"]["policy"].reverse()
    incompatible = PPORunner(PlanarSystem(), changed, tmp_path / "bad", device="cpu")
    with pytest.raises(ValueError, match="obs_groups"):
        incompatible.load(first / "checkpoint.pt")


def test_distillation_matches_direct_adam_updates_and_detaches_teacher_targets():
    torch.manual_seed(19)
    actor = torch.nn.Linear(4, 2)
    expected = copy.deepcopy(actor)
    inputs = torch.randn(32, 4)
    targets = torch.stack([inputs[:, 0] - inputs[:, 1], inputs[:, 2] + inputs[:, 3]], -1)
    targets.requires_grad_(True)
    before = (actor(inputs) - targets).square().mean().item()
    optimizer = torch.optim.Adam(expected.parameters(), lr=0.05)
    for _ in range(40):
        loss = (expected(inputs) - targets.detach()).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(expected.parameters(), 1.0)
        optimizer.step()
    losses, sample = fit_actor(actor, lambda: (inputs, targets, {}), updates=40, learning_rate=0.05)
    assert losses[-1]["mse"] < before * 0.1
    assert targets.grad is None
    assert sample is inputs
    for actual, reference in zip(actor.parameters(), expected.parameters()):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_distillation_rejects_invalid_targets():
    actor = torch.nn.Linear(4, 2)
    with pytest.raises(ValueError, match="shapes differ"):
        fit_actor(
            actor, lambda: (torch.ones(3, 4), torch.ones(3, 1), {}), updates=1, learning_rate=0.01
        )
    with pytest.raises(ValueError, match="Non-finite"):
        fit_actor(
            actor,
            lambda: (torch.ones(3, 4), torch.full((3, 2), float("nan")), {}),
            updates=1,
            learning_rate=0.01,
        )


def test_lab_import_needs_no_training_or_simulator_packages():
    # -S hides site-packages; only the package parent is supplied.
    source = Path(__file__).resolve().parents[1]
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import spark_lab; "
        "assert 'torch' not in sys.modules; assert 'rsl_rl' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-B", "-S", "-c", code, str(source)], check=True)


@pytest.mark.skipif(sys.platform != "linux", reason="The SPARK Isaac profile uses Linux")
def test_isaac_setup_rejects_a_nested_venv_before_installing(tmp_path):
    # A virtual environment with --system-site-packages sees its base Python,
    # even if the interpreter that created it came from another venv.
    source = Path(__file__).resolve().parents[1] / "tools/setup_locomotion_env.sh"
    (tmp_path / "tools").mkdir()
    script = shutil.copy(source, tmp_path / "tools")
    venv.EnvBuilder(symlinks=True, with_pip=False).create(tmp_path / "isaac")
    result = subprocess.run(
        ["bash", script, tmp_path / "isaac/bin/python"], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "dedicated Isaac venv" in result.stderr
    assert not (tmp_path / ".venv-locomotion").exists()


def test_training_library_does_not_import_robot_task_or_simulator_modules():
    code = """
import importlib.abc
import sys
class BlockRobotImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        prefixes = ("spark_agent", "spark_robot", "spark_task", "spark_policy", "spark_env",
                    "spark_pipeline", "example", "isaaclab", "isaacsim", "omni")
        if fullname.split(".")[0] in prefixes:
            raise AssertionError("Training library imported task/runtime code: " + fullname)
sys.meta_path.insert(0, BlockRobotImports())
import spark_lab.ppo
import spark_lab.distillation
import spark_lab.export
from spark_lab.preflight import training_preflight
training_preflight("cpu", packages=("torch",))
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code], check=True)
