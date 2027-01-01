"""Check the physical PPO environment, checkpoint and deployment contract."""

from contextlib import ExitStack
import json

import numpy as np
import pytest

pytest.importorskip("spark_pipeline", reason="Requires the SPARK integration environment")

torch = pytest.importorskip("torch")
for dependency in ("mujoco", "rsl_rl", "tensordict", "tensorboard", "onnx", "onnxruntime"):
    pytest.importorskip(dependency)

from spark_lab.locomotion.unitree_g1 import train_terrain
from spark_lab.locomotion.unitree_g1.training.terrain import TerrainEnv, TerrainRunner
from spark_pipeline.autonomy.motion_runner import replay_motion_trace
from spark_pipeline.autonomy.unitree_g1_motion.navigation import run
from spark_policy.control.whole_body.unitree_g1.terrain.residual import (
    ResidualPolicy,
)


def test_deterministic_initial_policy_reproduces_full_benchmark_episode(tmp_path):
    args = train_terrain._arguments(["--output", str(tmp_path), "--iterations", "1"])
    recipe = train_terrain._recipe(args)
    baseline = run(case="g1_step_up", policy="walking", trace=tmp_path / "baseline.jsonl")
    trace = [json.loads(line) for line in (tmp_path / "baseline.jsonl").read_text().splitlines()]
    with ExitStack() as stack:
        env = TerrainEnv(stack, recipe)
        runner = TerrainRunner(env, tmp_path / "logs")
        initial = env.get_observations()["policy"].clone()
        assert initial.shape == (1, 224)
        episode = env.episodes[0]
        for index, row in enumerate(trace[2:-1], start=1):
            with torch.inference_mode():
                actions = runner.alg.policy.act_inference(env.get_observations())
            assert not actions.any()
            np.testing.assert_array_equal(episode.base_info["target_actuated_pos"], row["action"])
            obs, reward, done, _ = env.step(actions)
            assert reward.isfinite().all()
            assert done.item() == (index == baseline["steps"])
        assert episode.outcomes == {baseline["reason"]: 1}
        assert env.episode_length_buf.item() == 0
        torch.testing.assert_close(obs["policy"], initial, atol=0, rtol=0)


def test_train_export_score_resume_and_transfer(tmp_path):
    first = tmp_path / "first"
    argv = ["--iterations", "1", "--output", str(first)]
    train_terrain.main(
        argv
        + [
            "--cases",
            "g1_step_up",
            "g1_stairs_10cm",
            "--steps-per-env",
            "8",
            "--eval-cases",
            "g1_step_up",
        ]
    )
    result = json.loads((first / "result.json").read_text())
    assert result["new_transitions"] == 16 and result["completed_iterations"] == 1
    assert result["onnx_max_abs_error"] < 1e-5
    baseline, trained = json.loads((first / "evaluation.json").read_text())
    assert baseline["run"]["policy"] == trained["run"]["base_policy"] == "walking"
    assert trained["run"]["residual_sha256"] == result["policy_sha256"]
    assert trained["run"]["policy"] == "lab"
    assert trained["run"]["physics_dt"] == baseline["run"]["physics_dt"]
    for score in (baseline, trained):
        replay = replay_motion_trace(first / score["trace"])
        for key in ("verdict", "reason", "steps", "requirements", "events", "collision", "stable"):
            assert replay[key] == score[key]
    with pytest.raises(SystemExit):
        train_terrain.main(argv)
    checkpoint = str(first / "checkpoint.pt")
    for mode, cases in (("--resume", []), ("--initialize-from", ["--cases", "g1_duck_static"])):
        folder = tmp_path / mode[2:]
        command = ["--iterations", "1", "--output", str(folder), mode, checkpoint]
        with pytest.raises(ValueError, match="Incompatible"):
            train_terrain.main(command + ["--base-policy", "php"])
        train_terrain.main(command + cases)
        new = json.loads((folder / "result.json").read_text())
        assert new["policy_sha256"] != result["policy_sha256"]
        if mode == "--resume":
            assert new["completed_iterations"] == 2 and new["new_transitions"] == 16
        else:
            assert new["completed_iterations"] == 1 and new["new_transitions"] == 8
            assert new["initialization"]["parent_checkpoint_sha256"] == result["checkpoint_sha256"]
    (first / "deploy.yaml").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        ResidualPolicy(first, None)
