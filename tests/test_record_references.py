"""Training reference capture and split roundtrip."""

import numpy as np
import pytest

pytest.importorskip("spark_pipeline", reason="Requires the SPARK integration environment")
from scipy.spatial.transform import Rotation

from spark_task.autonomy.reference_bank import ReferenceBank
from spark_task.autonomy.whole_body_tracking import JOINT_NAMES, whole_body_case


def _native():
    pose = np.array(whole_body_case("g1_squat").requirements[0].targets[0])
    angles = pose + np.arange(3)[:, None] * np.arange(29)[None, :] * 0.001
    quat = Rotation.from_euler("z", [[170], [190], [210]], degrees=True).as_quat()[:, [3, 0, 1, 2]]
    quat[1] *= -1
    return dict(
        joint_names=np.asarray(JOINT_NAMES)[::-1],
        fps=np.array([50], np.float32),
        joint_pos=angles[:, ::-1],
        root_quat_w=quat,
        root_pos_w=np.array([[0.0, 0, 0.78], [0.01, 0, 0.78], [0.02, 0, 0.78]]),
    )


@pytest.mark.parametrize("driver", ["walking", "wbt"])
def test_record_bank_roundtrips_states_and_preserves_splits(tmp_path, monkeypatch, driver):
    from spark_lab.locomotion.unitree_g1 import record_references as recorder

    states = {}

    def measure(policy, sequence, duration, command):
        assert policy == driver
        fields = _native()
        q = np.column_stack(
            (fields["root_pos_w"], fields["root_quat_w"], fields["joint_pos"][:, ::-1])
        )
        q[1, 3:7] *= -1
        v = np.zeros((3, 35))
        v[:, 0] = command[0]
        v[:, 3] = 0.5
        states[sequence] = q, v
        return q, v, 2 / duration

    monkeypatch.setattr(recorder, "_record", measure)
    output = tmp_path / "recording"
    path = recorder.record_bank(output, driver)
    bank = ReferenceBank.from_manifest(path)
    assert bank.names("validation") == (("spark/walk2",) if driver == "walking" else ("wbt_39",))
    assert bank.names("test") == (("spark/turn1",) if driver == "walking" else ("wbt_42",))
    assert len(bank.names("train")) == (1 if driver == "walking" else 3)
    for name, (q, v) in states.items():
        clip = bank.load(name)
        pos, vel = clip.state(clip.times_s)
        np.testing.assert_allclose(pos, q, atol=1e-12)
        np.testing.assert_allclose(vel, v, atol=1e-12)
    with pytest.raises(ValueError, match="empty"):
        recorder.record_bank(output, driver)
