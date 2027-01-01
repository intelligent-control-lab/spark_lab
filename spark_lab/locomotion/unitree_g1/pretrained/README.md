# SPARK G1 training checkpoints

The walking and avoidance checkpoints correspond to the ONNX actors supplied
by `spark_policy.control.whole_body.unitree_g1.locomotion.load_pretrained`.
SPARK Isaac teachers were trained from random weights and distilled into a
walking actor. Further PPO training produced the avoidance actor.

| Preset | Checkpoint use |
| --- | --- |
| `walking` | Initialize further training with `--initialize-from`. The distilled actor has no resumable PPO optimizer. |
| `avoidance` | Resume the saved PPO recipe with `--resume`, or start a new recipe with `--initialize-from`. |

To verify the checkpoint and its training result against the manifest and print
the path to pass to the training CLI, run the following in Python.

```python
from spark_lab.locomotion.unitree_g1.pretrained import load_checkpoint

print(load_checkpoint("walking"))
```

The loader resolves both files within this package. Each rollout record in
`checkpoint.pt` and `result.json` keeps the filename, file digest and
teacher policy digest. File digests distinguish recordings that share a
filename. The exported policy and configuration digests identify the
matching inference artifacts in SPARK. See [training](../TRAINING.md) for
refinement and [validation](../VALIDATION.md) for simulation results.
