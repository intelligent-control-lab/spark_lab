# Fit a G1 safety monitor

Use the recorded state before an action to estimate future violations.
SPARK prepares the labels and evaluates the monitor. Lab fits two small
CPU networks from the training archive. This procedure leaves the
controller and the benchmark score unchanged.

Each specification has an output in each network. Both networks receive
the chosen deployment as an additional input. A filtered controller and
its nominal counterpart can therefore learn different values from the
same physical state. Deployment identity covers controller configuration,
models, observation and action contracts, and the relevant plant settings.

## Collect separate training and validation episodes

Follow the [simulation setup](../../README.md#using-spark-simulation).
The commands below start in the Lab checkout and assume a sibling
`../spark`. Use a fresh output directory. For a first run, the
expanded suite's arm case G1-096 avoids terrain policy downloads.

```bash
cd ../spark
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SPARK_WBT_ORT_THREADS=1
out="$PWD/build/g1-values"
runner=example/unitree_g1/run_unitree_g1_qualification.py
tool=example/unitree_g1/run_unitree_g1_safety_value.py
python "$runner" --suite expanded --case G1-096 --split development \
  --output "$out/development" --workers 4
python "$runner" --suite expanded --case G1-096 --split qualification \
  --exclude "$out/development/instances.json" --output "$out/qualification" --workers 4
python "$tool" prepare --study "$out/development" --split train \
  --output "$out/train.npz" --workers 4
python "$tool" prepare --study "$out/qualification" --split validation \
  --output "$out/validation.npz" --workers 4
```

For a broader study, remove the same `--case` restriction from both runs
and prepare the assets listed in SPARK's `docs/architecture/g1_qualification.md`.
Keep the split fixed before fitting. Reserve separate episodes if you need
to select hyperparameters.

## Fit in Lab and evaluate in SPARK

Run this block in the same shell. To train on another machine, transfer
only `train.npz` and `train.json` to the Lab environment. The
[`safety` extra](../../README.md#standalone-installation) suffices for the fit.

```bash
(
  cd ../spark_lab
  python -m spark_lab.locomotion.unitree_g1.train_safety_value \
    --data "$out/train.npz" --output "$out/critics.npz" \
    --steps 4000 --batch-size 512 --seed 20261230
)
python "$tool" bundle --training "$out/train.npz" \
  --validation "$out/validation.npz" --model "$out/critics.npz" \
  --output "$out/deploy"
```

Keep `critics.npz` and `critics.json` together. Follow
`docs/architecture/safety_values.md` in SPARK to inspect held-out
measurements. A positive estimate is a warning. A negative estimate
cannot certify safety, and the magnitude has no probability interpretation.
Record support, missed warnings from initially
clear states, false alarms, first-warning lead time and uncertainty for
each policy and specification. A short arm run can exercise the pipeline
while showing no examples of a fall. Such a run cannot establish the
monitor's ability to predict falls.

## Training contract

The NPZ contains exactly these arrays. Use `allow_pickle=False`.

| Array | Type and shape | Meaning |
| --- | --- | --- |
| `x` | float32, N × D | Finite pre-action features in SPARK's declared order |
| `signal` | float32, N × H | +1 for a violation during the following control interval, −1 for satisfaction |
| `valid` | bool, N × H | False for unavailable or inactive labels |
| `lengths` | int64, E | Positive transition counts summing to N, one per episode |
| `policy` | int64, E | Index of each episode's deployment |
| `policies` | Unicode, P | Unique lowercase SHA-256 deployment identifiers |
| `heads` | Unicode, H | Unique output identifiers in specification order |

The required adjacent JSON has `split` set to `train`, the archive's
`data_sha256` and a `contract_sha256` identifying the exact features,
timing and safety definitions. Production archives also carry a
`records` entry for each episode. For a SPARK `spark.g1.safety_examples.v1`
archive Lab verifies the manifest and contract digests, feature width and
output order. It checks the training split, deployment and SHA-256 of the
contiguous little-endian float32 observations for each record. A sealed
SPARK archive uses zero for every masked label. Each record also stores
one integer `reset` measurement per head (+1 violation, −1 clear, 0 unknown).
Standalone Lab archives may use other masked sentinels. SPARK checks
separation from held-out data.

Training cycles evenly through deployment and output pairs with labels,
then samples a valid transition uniformly within each pair. The target
uses the maximum signed label over a geometric horizon with λ = 0.95,
conditioned on at most 25 steps and on the uninterrupted measured interval.
With probability 0.975 raised to the sampled horizon, it also includes
the lower target critic at the following boundary when one exists.
A missing measurement cuts that output's horizon, bootstrap and successor
penalty. An episode reset cuts all outputs. An unobserved label contributes
no evidence of safety.

## NumPy inference contract

The fit record uses schema `spark.g1.safety_fit.v1`. It binds the weights
(`model_sha256`), training NPZ (`data_sha256`) and exact bytes of its
JSON sidecar (`manifest_sha256`). Preserve the original JSON, including
whitespace. This binds the fit to the episode identities used during
training. The record also lists `policies`, `heads`, `input_size`
(D), fit settings and three P × H matrices. `counts` counts valid labels,
`positives` counts violations and `episodes` counts episodes with at least
one valid label. A zero count means the output is unavailable for that
deployment. A zero positive count means that sensitivity to violations
remains untested on the training split.

Record Python, PyTorch and NumPy versions with the seed. When reproducing
a run across environments, compare the named arrays. Different Python
versions can write different ZIP headers for identical arrays. Each
manifest must travel with the exact archive it describes.

Use SPARK's bundle reader to check the policy and specification identities
and the weight digest. For a numerical parity test, take `x` in the
archive's original order, append a one-hot vector for the deployment and
evaluate both networks. The output layer is linear. The hidden layers use
ReLU. There is no additional normalization.

```python
import numpy as np


def reference_prediction(x, deployment, metadata, weights):
    policies = metadata["policies"]
    index = policies.index(deployment)
    one_hot = np.zeros((len(x), len(policies)), dtype=np.float32)
    one_hot[:, index] = 1
    inputs = np.concatenate([np.asarray(x, dtype=np.float32), one_hot], axis=1)
    estimates = []
    for critic in (1, 2):
        y = inputs
        for layer in range(3):
            y = y @ weights[f"w{critic}_{layer}"].T + weights[f"b{critic}_{layer}"]
            if layer < 2:
                y = np.maximum(y, 0)
        estimates.append(y)
    values = np.minimum(*estimates)
    values[:, np.asarray(metadata["counts"][index]) == 0] = np.nan
    return values
```

Each of the 12 float32 tensors uses the PyTorch linear layer layout.
Weight shapes in order are 64 × (D + P), 64 × 64 and H × 64. Each bias
length equals its layer's output width. The returned columns follow
`metadata["heads"]`. The earlier `train_contact_value` command keeps its
original single shared output and archive format.
