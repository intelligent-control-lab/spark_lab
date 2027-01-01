"""Self-contact loss for G1 reference tracking, computed from robot geometry."""

import numpy as np
import torch

from spark_policy.control.whole_body.unitree_g1.mimic import JOINTS


class ReferenceClearance:
    """Approximate local separation about each source pose in an imagined rollout.

    The signed-distance planes are labels, shared across copies. At a contact
    the hinge penalizes motion on the wrong side of the plane. Dividing by the
    gradient norm puts that cost on the same scale as joint displacement.
    Physical evaluation remains responsible for all collision decisions.
    """

    def __init__(self, clearance_m):
        from pathlib import Path
        import mujoco
        from spark_policy.control.whole_body.unitree_g1.conditioned_tracking import SelfClearance
        from spark_robot import SPARK_ROBOT_RESOURCE_DIR, UnitreeG1WholeBodyDynamic1Config

        xml = Path(SPARK_ROBOT_RESOURCE_DIR) / UnitreeG1WholeBodyDynamic1Config().mujoco_model_path
        self.geometry = SelfClearance(mujoco.MjModel.from_xml_path(str(xml)), clearance_m)

    def prepare(self, references, device):
        # Store only the active planes and gather their slots by clip and tick.
        # A zero row serves padded frames and poses without nearby self-contact.
        rows = [np.zeros(JOINTS + 1)]
        slots = []
        for clip in references:
            for pose in clip:
                indices = []
                for gradient, deficit in self.geometry.planes(pose[:JOINTS]):
                    if deficit > 0:
                        indices.append(len(rows))
                        rows.append(np.r_[gradient, deficit] / np.sqrt(1e-4 + gradient @ gradient))
                slots.append(indices)
        width = max(map(len, slots), default=0)
        index = np.zeros((len(slots), width), dtype=np.int64)
        for i, indices in enumerate(slots):
            index[i, : len(indices)] = indices
        self.frames = torch.as_tensor(
            index.reshape(len(references), len(references[0]), width), device=device
        )
        self.labels = torch.as_tensor(np.stack(rows), dtype=torch.float32, device=device)

    def bind(self, windows):
        def cost(state, reference, ids, step):
            slots = self.frames[windows.ids[ids], windows.ticks[ids] + step]
            planes = self.labels[slots]
            delta = state[:, 5 : 5 + JOINTS] - reference[:, :JOINTS]
            gain = (planes[:, :, :JOINTS] * delta[:, None, :]).sum(-1)
            deficit = torch.relu(planes[:, :, JOINTS] - gain)
            # Weight clearance four times as strongly as the same angular tracking
            # error. The nominal tracking term still penalizes large deviations.
            return (4000 / JOINTS) * deficit.square().sum(-1)

        return cost
