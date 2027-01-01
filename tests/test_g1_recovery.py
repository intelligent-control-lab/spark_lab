"""Recovery adapters see current observations, while the original task owns success."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("spark_pipeline", reason="Requires the SPARK integration environment")

pytest.importorskip("mujoco")

from spark_lab.locomotion.unitree_g1 import train_recovery
from spark_lab.locomotion.unitree_g1.training.recovery import fit_adapter
from spark_pipeline.autonomy.motion_runner import read_motion_trace
from spark_pipeline.autonomy.unitree_g1_motion.whole_body_tracking import prepare_reference
from spark_policy.control.whole_body.unitree_g1.recovery import DuckAdapter, DuckParameters
from spark_task.autonomy.recovery import recovery_task
from spark_task.autonomy.whole_body_tracking import (
    JOINT_NAMES,
    whole_body_case,
)

RECIPES = Path(train_recovery.__file__).parent / "recipes"


def test_train_recover_preserves_scoring_and_replay(tmp_path):
    path = tmp_path / "fit"
    args = [
        "--output",
        str(path),
        "--train",
        str(RECIPES / "duck_train.json"),
        "--eval",
        str(RECIPES / "duck_eval.json"),
        "--knee-rad",
        "0",
        "0.32",
        "--lead-s",
        "0.5",
    ]
    assert train_recovery.main(args) == 0
    frozen, learned = json.loads((path / "evaluation.json").read_text())
    assert frozen["reason"] == "collision" and "projectile_cross" in frozen["first_contact"]
    assert learned["passed"] and learned["rejoined_s"] >= 0.3
    assert 0 < learned["interventions"] < learned["steps"]
    assert learned["joint_rmse_rad"] < 0.05
    trace = read_motion_trace(path / learned["trace"])
    assert trace.case.requirements == whole_body_case("g1_twist").requirements
    assert trace.rescore()["requirements"] == learned["requirements"]
    assert trace.case.required_events == ("exposed_cross",)
    assert learned["events"]["exposed_cross"] == pytest.approx(0.38)
    assert DuckAdapter.load(path / "adapter.json", None).parameters == DuckParameters(0.32, 0.5)
    with pytest.raises(ValueError, match="original frozen"):
        DuckAdapter.load(path / "adapter.json", "wrong")
    with pytest.raises(SystemExit):
        train_recovery.main(args)


def test_recovery_task_selects_frames_and_holds_standing_pose(tmp_path):
    _, q, _, _ = prepare_reference("g1_twist")
    path = tmp_path / "moving.npz"
    np.savez(
        path,
        joint_names=JOINT_NAMES,
        fps=50,
        joint_pos=np.tile(q[7:], (4, 1)),
        root_pos_w=[[2 + 0.005 * i, 3, q[2]] for i in range(4)],
        root_quat_w=np.tile(q[3:7], (4, 1)),
    )
    task = tmp_path / "case.json"
    settings = {
        "task": {"family": "stand", "terminal_hold_seconds": 0.2, "maximum_steps": 25},
        "reference": {"start_frame": 1, "hold_seconds": 2},
        "throws": [],
    }
    task.write_text(json.dumps(settings))
    clip = recovery_task(task, path)["motion"]
    assert clip.duration_s == 0.5
    np.testing.assert_allclose(clip.state(0)[1], 0)
    np.testing.assert_allclose(clip.root_pos_w[:, :2], 0)
    other = tmp_path / "clear.json"
    other.write_text(
        json.dumps(
            {
                **settings,
                "throws": [
                    dict(
                        name="side",
                        duration=0.1,
                        trajectory=dict(kind="linear", position=[3, 2, 1], velocity=[0, 2, 0]),
                    )
                ],
            }
        )
    )
    train = [
        "--task-windows",
        "--motion",
        str(path),
        "--train",
        str(task),
        "--output",
        str(tmp_path / "adapter"),
        "--knee-rad",
        "0",
        "--eval",
    ]
    with pytest.raises(ValueError, match="separate"):
        train_recovery.main([*train, str(task)])
    assert train_recovery.main([*train, str(other)]) == 0


def test_custom_recovery_objective_uses_only_training_trials():
    calls = []

    def rollout(s, c):
        calls.append(s)
        return {"verdict": "pass", "effort": c * s}

    best, _ = fit_adapter(
        [2, 1],
        [3],
        make_adapter=int,
        rollout=rollout,
        objective=lambda rows: (sum(r["effort"] for r in rows),),
    )
    assert best == 1 and calls == [3, 3]
    with pytest.raises(ValueError, match="valid physical"):
        fit_adapter([1], [2], make_adapter=int, rollout=lambda *_: {"verdict": "invalid"})
