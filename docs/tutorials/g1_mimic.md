# Track a whole-body G1 reference

Run these commands from the SPARK checkout, with SPARK Lab in `../spark_lab`.

Train one tracker on a squat and a side reach. Test the exported actor on
a twist it never saw in training. All three are fixed-foot references on a
flat floor. G1 has a free base and 29 commanded joints.

## Run the PD baseline

From the checkout root, activate an existing MuJoCo environment or use the
setup below. The baseline sends the current reference to the joint PD
controllers. It needs no downloaded weights.

```bash
python example/unitree_g1/run_unitree_g1_whole_body_tracking.py --case g1_squat --viewer
python example/unitree_g1/run_unitree_g1_motion_suite.py --policy pd --output "$(mktemp -d)"
```

## Install mjlab separately

[mjlab](https://github.com/mujocolab/mjlab) provides batched MuJoCo-Warp
physics. Keep its RSL-RL version separate from the
[terrain PPO environment](g1_terrain.md). Start with the core profile so pip
resolves MuJoCo and mjlab together. These commands create a Linux CPU environment.

```bash
./install.sh --env-manager uv --path ../spark_lab/.venv-mjlab --python 3.12 --profile core --torch-cpu --learned
source ../spark_lab/.venv-mjlab/bin/activate
python -m pip install -e 'module/spark_agent[mujoco,mjlab]' -e '../spark_lab[export]'
```

For CUDA 12.8, use the following setup **instead** in a new environment.

```bash
uv venv --seed --python 3.12 ../spark_lab/.venv-mjlab
source ../spark_lab/.venv-mjlab/bin/activate
python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
./install.sh --env-manager uv --path ../spark_lab/.venv-mjlab --python 3.12 --profile core --learned
python -m pip install -e 'module/spark_agent[mujoco,mjlab]' -e '../spark_lab[export]'
```

## Train and compare

```bash
work=$(mktemp -d)
trainer=spark_lab.locomotion.unitree_g1.train_mimic
python -m "$trainer" --backend mjlab --device cpu --copies 1 \
  --cases g1_squat g1_side_reach --iterations 2 --output "$work/tracker" \
  --eval-cases g1_squat g1_side_reach g1_twist
echo "$work"
```

For the measured GPU run use `--device cuda:0 --copies 4 --iterations 6`.
Warp compiles kernels on first use. In a standard learned-policy MuJoCo
environment with `spark_lab[export]`, `--backend mujoco --device cpu`
collects data with scalar SPARK agents and needs no mjlab installation.

| Clip | Direct PD | Trained tracker | Training data |
| --- | ---: | ---: | --- |
| `g1_squat` | 0.0192 | 0.0062 | Yes |
| `g1_side_reach` | 0.0192 | 0.0079 | Yes |
| `g1_twist` | 0.0178 | 0.0105 | Held out |

Values are joint RMSE in radians from seed 0, 11,040 training transitions
and a fresh scalar MuJoCo evaluation at 50 Hz. Both controllers passed every
clip. Passing requires the full duration, aggregate RMSE at most 0.05 rad,
stability and no forbidden contact. The scorer uses measured joint angles,
with an equal weight for each joint. Inspect individual errors and contacts
in `evaluation.json`. These results cover three slow, grounded movements.

## Resume and replay

```bash
python -m "$trainer" --resume "$work/tracker/checkpoint.pt" \
  --iterations 1 --output "$work/continued" --eval-cases g1_twist

python example/unitree_g1/run_unitree_g1_motion_suite.py \
  --policy mimic --policy-dir "$work/tracker" --output "$work/results"

python -m spark_pipeline.autonomy.motion_cases \
  --replay "$work/results/g1_twist/seed_0/trace.jsonl"
```

The checkpoint preserves both networks, both optimizers and random states.
Each preset starts from the first pose. Keep `policy.onnx`, `deploy.yaml`
and `validation.json` together for inference. Add `--video` to the suite for
one MP4 per reference, or pass `--policy-dir` to the single-case viewer.

## Use your own motion

Replace `--cases` in training or `--case` in the viewer with `--motion clip.npz`.
Supply the same file when resuming. The archive needs three arrays.

| Array | Contents |
| --- | --- |
| `joint_names` | 29 unique G1 joint names, any column order, stored as strings |
| `times_s` | Increasing timestamps in seconds starting at zero |
| `positions_rad` | One row per timestamp, one angle per joint, within robot limits |

SPARK reorders columns by name, interpolates angles and grounds the first
pose with an upright pelvis at rest. For a measured base trajectory, include
`root_pos_w` and `root_quat_w` in world coordinates, with scalar-first quaternions.

## Train on walking motions

Record a small motion bank from SPARK's local walking policy. Each file stores
the measured free-base state and 29 joints at 50 Hz. The optional
`--policy wbt` records five shorter starts with the WBT controller.

```bash
source ../spark_lab/.venv-mjlab/bin/activate
work=$(mktemp -d)
lab=spark_lab.locomotion.unitree_g1
player=example/unitree_g1/run_unitree_g1_whole_body_tracking.py
python -m "$lab.record_references" --output "$work/bank"
bank="$work/bank/motion_manifest.json"
python -m "$lab.train_mimic" --manifest "$bank" --backend mjlab \
  --device cuda:0 --copies 24 --window-steps 48 --iterations 12 \
  --output "$work/walk"
python "$player" --manifest "$bank" --sequence spark/turn1 \
  --policy-dir "$work/walk" --viewer
```

For a small CPU check, use `--backend mujoco --device cpu --copies 1`.
Keeping 24 copies and 12 iterations on that CPU backend gave 13,824 training
transitions from `spark/walk1` at seed 0. The exported tracker passed
`spark/walk2` with 0.0222 rad joint RMSE and 5.03 cm position RMSE. Direct
PD lost balance at 1.60 s.

The manifest lists a relative file path, sequence, split and SHA-256 per motion.
Training samples up to `--clips-per-round 8` train sequences per iteration,
with windows up to 128 control steps by default for moving references.
Every window starts at the recorded pose and velocity. Evaluation runs full
clips in scalar MuJoCo. The default split is `validation`. Use
`--eval-split test` for final evaluation or `--eval-split train` for an
in-sample check. Supply the original manifest again when resuming.

| Measured clip | Direct PD | Learned tracker | Joint RMSE | Base position RMSE |
| --- | --- | --- | ---: | ---: |
| `spark/walk2` · validation | Lost balance | Passed | 0.0255 rad | 12.7 cm |
| `spark/turn1` · test | Collision | Passed | 0.0184 rad | 5.2 cm |

The table shows the batched mjlab run
for the exported tracker after 13,824 transitions from
`spark/walk1` at seed 0. These two short clips test tracking of measured motion.
The turn command produced little heading change. Longer walks and substantial
turns need separate tests. A moving clip adds two gates to the joint and safety
checks. Base position RMSE must stay within 15 cm. Rotation uses the RMS
Frobenius distance between rotation matrices with a threshold equivalent to a
constant 0.25 rad error.

### Bring a motion bank

RecoveryMimic native NPZ files use `fps`, `joint_names`, `joint_pos`,
`root_pos_w` and `root_quat_w` (wxyz). Supply `joint_vel`, `root_lin_vel_w`
and `root_ang_vel_w` when available. SPARK estimates missing velocities.
Headerless retargeted CSV uses xyz, **xyzw**, then the 29 angles in SPARK
body order. The default is 30 Hz. Use the row's `fps` field to override it
in a manifest. Use consistent root fields across a training run.

For a visible interruption during tracking, [fit a recovery adapter](g1_recovery.md).

## Train with a self-contact penalty

Add `--clearance-m 0.006` to request 6 mm of separation. Lab uses the G1
collision model to estimate which joint changes separate nearby body parts
at each training pose. The loss penalizes predicted motion toward contact.
The labels stay in Lab. The exported tracker has the same inputs as before.

The following CPU check creates two independent shoulder sweeps. The validation
sweep differs in duration and amplitude. Run from SPARK with Lab installed.

```bash
work=$(mktemp -d)
python - "$work" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from spark_pipeline.autonomy.unitree_g1_motion.whole_body_tracking import prepare_reference
from spark_task.autonomy.whole_body_tracking import JOINT_NAMES

folder = Path(sys.argv[1])
_, start, _, _ = prepare_reference("g1_squat")
rows = []
for i, (split, duration, amplitude) in enumerate([
    ("train", 2.5, 0.11), ("validation", 2.8, 0.09)
]):
    t = np.arange(0, duration + 1e-4, 0.02)
    q = np.tile(start[7:], (len(t), 1))
    q[:, 15:22] = 0
    q[:, 16] = 0.25 - (0.25 + amplitude) * np.sin(t / duration * np.pi)**2
    path = folder / f"sweep{i}.npz"
    np.savez(path, times_s=t, positions_rad=q, joint_names=JOINT_NAMES)
    rows.append(dict(file=path.name, sequence=path.stem, split=split,
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
bank = dict(schema="spark.g1_motion_bank.v1", coordinate_frame="world_z_up",
            quaternion_order="wxyz", motions=rows)
(folder / "bank.json").write_text(json.dumps(bank))
PY

python -m spark_lab.locomotion.unitree_g1.train_mimic \
  --manifest "$work/bank.json" --backend mujoco --device cpu \
  --copies 2 --iterations 24 --max-delta-rad 0.14 --clearance-m 0.006 \
  --output "$work/clearance"
```

At seed 0 the direct PD tracker hit the torso. The exported tracker completed
the 2.8 s validation sweep with 0.0080 rad joint RMSE. This is a synthetic
training check outside the benchmark catalog. Inspect `clearance_planes`
in `training.jsonl` for the number of active separation constraints. A zero
count means that batch received no self-contact penalty. The local model
cannot guarantee clearance between poses or protect against scene obstacles.
Use `evaluation.json` and the physical traces to check each clip.

## What the trainer learns

Inspired by [SuperMimic](https://arxiv.org/abs/2610.28480), SPARK Lab alternates
simulation, fitting a differentiable dynamics model, and optimizing a tracker
through six predicted steps. One model learns the state change from the current
state and PD error across all selected clips. A linear fit initializes the
response and a neural network learns nonlinear corrections.

The tracker receives the current joint reference, root height and
orientation, joint angles and velocities, and base velocity. A moving reference also supplies
world XY and the current root target. The actor adds up to
0.08 rad per target by default. Commands are clipped to joint limits.
Training penalizes predicted tracking error, tilt and correction size.
The random transition split reported in `training.jsonl` diagnoses the model
fit. Only physical evaluation determines collision, stability and benchmark
success. The tracker has no obstacle perception. The optional
[self-contact loss](#train-with-a-self-contact-penalty) depends only on
training references and robot geometry.
