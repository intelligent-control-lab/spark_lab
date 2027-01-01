"""Differentiable training, deployment and physical scoring for 29-joint references."""

from contextlib import ExitStack
import json

import numpy as np
import pytest

pytest.importorskip("spark_pipeline", reason="Requires the SPARK integration environment")

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from spark_lab.locomotion.unitree_g1 import train_mimic
from spark_lab.locomotion.unitree_g1.training.mimic import (
    JointTracker,
    ReferenceBatch,
    MimicTrainer,
    motor_error,
)
from spark_pipeline.autonomy.motion_cases import resolve_motion_case
from spark_pipeline.autonomy.motion_runner import replay_motion_trace
from spark_pipeline.autonomy.unitree_g1_motion.whole_body_tracking import prepare_reference, run
from spark_policy.control.whole_body.unitree_g1.mimic import G1MimicPolicy, OBS_DIM
from spark_task.autonomy.whole_body_tracking import JOINT_NAMES


def test_zero_init_and_bounded_actor():
    inputs = torch.randn(10, OBS_DIM)
    actor = JointTracker(0.1)
    assert not actor(inputs).any()
    with torch.no_grad():
        actor.net[-1].bias.fill_(-100)
    torch.testing.assert_close(actor(inputs), torch.full((10, 29), -0.1))


def test_collect_respects_clip_boundaries_and_independent_lengths(tmp_path):
    args = train_mimic._parse(
        ["--output", str(tmp_path), "--iterations", "1", "--backend", "mujoco"]
    )
    recipe = train_mimic._recipe(args, None)
    assert recipe["cases"] == ["g1_squat", "g1_side_reach"]
    with ExitStack() as stack:
        batch = ReferenceBatch(stack, recipe, None)
        state, control, following, goals, remaining = batch.collect(JointTracker(0.08), 0)
        assert state.shape == following.shape == (460, 69)
        assert goals.shape == (460, 7, 29)
        assert remaining.eq(1).sum() == 2
        torch.testing.assert_close(control, motor_error(state, goals[:, 0]))
        for clip, name in enumerate(recipe["cases"]):
            ref = resolve_motion_case(name).requirements[0]
            expected = torch.tensor(ref.targets[-1], dtype=torch.float32)
            last = goals[remaining == 1][clip]
            torch.testing.assert_close(last[1:], expected.expand_as(last[1:]))


def test_train_export_and_replay_holdout(tmp_path):
    folder = tmp_path / "training"
    command = [
        "--backend",
        "mujoco",
        "--cases",
        "g1_squat",
        "g1_side_reach",
        "--iterations",
        "1",
        "--eval-cases",
        "g1_twist",
        "--output",
        str(folder),
    ]
    assert train_mimic.main(command) == 0
    result = json.loads((folder / "result.json").read_text())
    assert result["input_dimension"] == 98 and result["action_dimension"] == 29
    assert result["new_transitions"] == 460 and result["onnx_max_abs_error"] < 1e-5
    pd, tracker = json.loads((folder / "evaluation.json").read_text())
    assert pd["passed"] and tracker["passed"]
    assert tracker["joint_rmse_rad"] < pd["joint_rmse_rad"]
    assert tracker["run"]["policy_sha256"] == result["policy_sha256"]
    trace = tmp_path / "holdout.jsonl"
    rerun = run(case="g1_twist", policy_dir=folder, trace=trace)
    assert rerun["passed"] and rerun["run"]["policy"] == "mimic"
    assert rerun["joint_rmse_rad"] == tracker["joint_rmse_rad"]
    replay = replay_motion_trace(trace)
    for key in ("verdict", "reason", "requirements", "stable", "collision"):
        assert tracker[key] == replay[key]
    with pytest.raises(SystemExit):
        train_mimic.main(command)

    spec, _, kp, kd = prepare_reference("g1_twist")
    with pytest.raises(ValueError, match="deployment"):
        G1MimicPolicy(spec.requirements[0].signal, kp * 2, kd, policy_dir=folder)
    (folder / "policy.onnx").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        G1MimicPolicy(spec.requirements[0].signal, kp, kd, policy_dir=folder)


def test_custom_clip_restore_preserves_dynamics_actor_and_random_stream(tmp_path):
    ref = resolve_motion_case("g1_squat").requirements[0]
    clip = tmp_path / "clip.npz"
    np.savez(clip, times_s=ref.times_s[:5], joint_names=JOINT_NAMES, positions_rad=ref.targets[:5])
    folder = tmp_path / "start"
    args = [
        "--motion",
        str(clip),
        "--iterations",
        "1",
        "--actor-updates",
        "2",
        "--world-updates",
        "2",
        "--backend",
        "mujoco",
        "--output",
        str(folder),
    ]
    train_mimic.main(args)
    saved = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    trainer = MimicTrainer(saved["recipe"])
    trainer.restore(saved)
    assert trainer.iteration == 1
    for module in ("actor", "world"):
        for name, value in getattr(trainer, module).state_dict().items():
            assert torch.equal(value, saved[module][name])
    assert torch.equal(torch.get_rng_state(), saved["rng_state"])
    resume = [
        "--iterations",
        "1",
        "--resume",
        str(folder / "checkpoint.pt"),
        "--output",
        str(tmp_path / "resume"),
    ]
    with pytest.raises(ValueError, match="original --motion"):
        train_mimic.main(resume)
    train_mimic.main(resume + ["--motion", str(clip)])
    assert json.loads((tmp_path / "resume/result.json").read_text())["completed_iterations"] == 2
    with pytest.raises(ValueError, match="same|original"):
        train_mimic.main(
            [
                "--iterations",
                "1",
                "--resume",
                str(folder / "checkpoint.pt"),
                "--motion",
                str(clip),
                "--horizon",
                "2",
                "--output",
                str(tmp_path / "invalid"),
            ]
        )


def test_training_and_evaluation_limit_extreme_targets(tmp_path):
    from unittest.mock import Mock
    from spark_policy.control.whole_body.unitree_g1.mimic import POSITION_BOUNDS

    args = train_mimic._parse(
        [
            "--output",
            str(tmp_path),
            "--iterations",
            "1",
            "--backend",
            "mujoco",
            "--cases",
            "g1_squat",
        ]
    )
    with ExitStack() as stack:
        batch = ReferenceBatch(stack, train_mimic._recipe(args, None), None)
        state = torch.zeros(1, 69)
        upper = batch.high.unsqueeze(0)
        torch.testing.assert_close(batch.transition_input(state, upper + 0.05), upper)
        policy = G1MimicPolicy("goal", batch.kp.numpy(), batch.kd.numpy())
        policy.max_delta_rad = 0.08
        policy.session = Mock()
        policy.session.run.return_value = (np.full((1, 29), 0.05),)
        feedback = dict(mujoco_qpos_fbk=batch.starts[0].numpy(), mujoco_qvel_fbk=np.zeros(35))
        target, _ = policy.act(feedback, {"motion_targets": {"goal": POSITION_BOUNDS[1]}})
        np.testing.assert_array_equal(target, POSITION_BOUNDS[1])


def test_invalid_device_rejected_before_constructing_worlds(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    args = train_mimic._parse(
        ["--output", str(tmp_path), "--iterations", "1", "--device", "cuda:1"]
    )
    with pytest.raises(ValueError, match="device index"):
        train_mimic._recipe(args, None)


def test_moving_windows_split_export_and_resume(tmp_path):
    from spark_utils.assets import file_sha256
    from spark_pipeline.autonomy.unitree_g1_motion.whole_body_tracking import run
    from spark_task.autonomy.reference_bank import ReferenceBank

    _, q, _, _ = prepare_reference("g1_twist")
    rows = []
    for i, split in enumerate(("train", "validation", "test")):
        path = tmp_path / f"{split}.npz"
        root = np.tile(q[:3], (13, 1))
        root[:, 0] = i + np.arange(13) * 0.001
        np.savez(
            path,
            fps=50,
            joint_names=JOINT_NAMES,
            joint_pos=np.tile(q[7:], (13, 1)),
            root_pos_w=root,
            root_quat_w=np.tile(q[3:7], (13, 1)),
        )
        rows.append(
            dict(sequence=f"bank/{split}", split=split, file=path.name, sha256=file_sha256(path))
        )
    bank = tmp_path / "manifest.json"
    bank.write_text(json.dumps(dict(motions=rows)))
    command = [
        "--manifest",
        str(bank),
        "--backend",
        "mujoco",
        "--window-steps",
        "6",
        "--iterations",
        "1",
        "--world-updates",
        "2",
        "--actor-updates",
        "2",
        "--copies",
        "2",
    ]
    folder = tmp_path / "export"
    assert train_mimic.main([*command, "--output", str(folder)]) == 0
    log = json.loads((folder / "training.jsonl").read_text())
    (window,) = log["windows"]
    assert window["sequence"] == "bank/train" and 0 <= window["first_step"] <= 6
    assert log["transitions"] == 12
    assert json.loads((folder / "result.json").read_text())["input_dimension"] == 112
    for trial in json.loads((folder / "evaluation.json").read_text()):
        assert trial["run"]["split"] == "validation"
        assert set(trial["requirements"]) == {
            "body.joint_positions",
            "base.position",
            "base.rotation_matrix",
        }
        assert trial["requirements"]["base.position"]["error"] < 0.05
        assert replay_motion_trace(folder / trial["trace"])["requirements"] == trial["requirements"]
    with pytest.raises(ValueError, match="root trajectory"):
        run(case="g1_twist", policy_dir=folder)
    continuation = tmp_path / "next"
    assert (
        train_mimic.main(
            [
                "--manifest",
                str(bank),
                "--output",
                str(continuation),
                "--iterations",
                "1",
                "--resume",
                str(folder / "checkpoint.pt"),
            ]
        )
        == 0
    )
    assert json.loads((continuation / "training.jsonl").read_text())["iteration"] == 2
    clip = ReferenceBank.from_manifest(bank).load("bank/test")
    np.testing.assert_allclose(clip.state(0)[1][:3], [0.05, 0, 0], atol=1e-6)
    result = run(motion=clip, policy_dir=continuation)
    assert result["run"]["split"] == "test"
    assert result["passed"]


def test_root_actor_and_dynamics_ignore_coordinate_conventions():
    from spark_lab.mimic import DeltaModel
    from spark_policy.control.whole_body.unitree_g1.mimic import ROOT_OBS_DIM

    actor = JointTracker(0.08, track_root=True)
    with torch.no_grad():
        actor.net[-1].weight.normal_(std=0.01)
    obs = torch.randn(20, ROOT_OBS_DIM)
    other = obs.clone()
    other[:, 1:5] *= -1
    other[:, 69:71] += 4
    other[:, 100:102] += 4
    torch.testing.assert_close(actor(obs), actor(other))
    model = DeltaModel(71, 29, invariant_dims=(-2, -1))
    state = obs[:, :71]
    control = torch.randn(20, 29)
    model.initialize(state, control, state + torch.randn_like(state) * 0.01)
    offset = torch.zeros_like(state)
    offset[:, -2:] = 10
    torch.testing.assert_close(model(state + offset, control), model(state, control) + offset)


def test_clearance_penalty_pushes_away_from_self_contact_and_ignores_safe_clips():
    from spark_lab.locomotion.unitree_g1.training.clearance import ReferenceClearance
    from spark_lab.locomotion.unitree_g1.training.mimic import _ReferenceWindows

    # First clip has torso contact at tick one. Second clip remains clear.
    targets = np.zeros((2, 3, 29), dtype=np.float32)
    targets[0, 1, 16] = -0.1
    labels = ReferenceClearance(0.005)
    labels.prepare(targets, "cpu")
    windows = _ReferenceWindows(
        torch.from_numpy(targets), torch.tensor([0, 0]), torch.tensor([0, 1]), 2
    )
    state = torch.zeros((2, 69))
    state[:, 5:34] = windows[:][:, 1]
    state.requires_grad_(True)
    loss = labels.bind(windows)(state, windows[:][:, 1], torch.tensor([0, 1]), 1)
    assert loss[0] > 0 and loss[1] == 0
    loss.sum().backward()
    assert state.grad[0, 5 + 16] < 0
    assert not state.grad[1].any()
    # No active contact anywhere is valid for training.
    labels.prepare(np.zeros_like(targets), "cpu")
    assert not labels.bind(windows)(state, windows[:][:, 1], torch.tensor([0, 1]), 1).any()


def test_clearance_training_exports_the_same_causal_contract(tmp_path):
    output = tmp_path / "clearance"
    args = [
        "--backend",
        "mujoco",
        "--iterations",
        "1",
        "--cases",
        "g1_squat",
        "--world-updates",
        "1",
        "--actor-updates",
        "1",
        "--output",
        str(output),
    ]
    assert train_mimic.main(args + ["--clearance-m", "0.005"]) == 0
    assert json.loads((output / "recipe.json").read_text())["clearance_m"] == 0.005
    assert json.loads((output / "result.json").read_text())["input_dimension"] == OBS_DIM
    assert "clearance_planes" in json.loads((output / "training.jsonl").read_text())
    _, result = json.loads((output / "evaluation.json").read_text())
    assert result["passed"]
