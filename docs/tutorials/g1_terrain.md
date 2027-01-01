# Train a G1 terrain policy

Run these commands from the SPARK checkout, with SPARK Lab in `../spark_lab`.

Start with a pretrained gait, learn a small correction to each joint target
and test it on a new SPARK MuJoCo course.
The same simulator, contact rules, stability checks and deadlines apply during
training and evaluation.

## Choose a starting gait

These runs used seed 0, MuJoCo 3.8.0, reactive guidance at 0.40 m/s,
200 Hz physics and 50 Hz control. Counts cover 48 navigation and terrain
cases. Each policy uses its own neutral pose, gains and command interface.

| Policy | Passed | What to try |
| --- | ---: | --- |
| `wbt` | 36/48 | Default benchmark controller with stride timing and overhead posture control |
| `hiking` | 32/48 | Climbed the 10 cm and 16 cm stairs |
| `php` | 9/48 | Climbed and descended the 20 cm box |
| `walking` | 4/48 | Bundled joint policy for testing the training workflow offline |

WBT is an evaluation reference. The other three support residual training.
[Hiking](https://github.com/Haydenil/Hiking_deploy/tree/01d22aa1768d9eba199c7c98f2c818e6c5fa24a1)
uses depth history. The [PHP student](https://github.com/amazon-far/php_parkour/releases/tag/student-assets-v1)
uses discrete direction commands in its low speed mode. Guidance speed does
not guarantee equal walking speeds. The depth camera casts rays into the live
scene and works headlessly.

## Set up once

Run from the SPARK checkout. A Linux CPU is sufficient. If you already have
the MuJoCo learned-policy environment, activate it and start with the pip command.

```bash
./install.sh --env-manager uv --path ../spark_lab/.venv-terrain --profile mujoco --torch-cpu --learned
source ../spark_lab/.venv-terrain/bin/activate
python -m pip install -e '../spark_lab[ppo,export]'
python -m spark_policy.control.whole_body.unitree_g1.terrain.assets --policies hiking php
```

Skip the last command for `walking`. Downloads are verified with pinned
SHA-256 hashes in `build/g1_policy_candidates`. Set `SPARK_G1_TERRAIN_ROOT`
to change this location. Use `--verify-only` to check installed models offline.

## Compare before training

```bash
work=$(mktemp -d)
suite=example/unitree_g1/run_unitree_g1_motion_suite.py
for policy in hiking php
do
  python "$suite" --policy "$policy" --cases g1_stairs_16cm g1_box_20cm \
    --output "$work/$policy"
done
echo "$work"
```

Inspect each `summary.csv`, then the first contact and support events in
`metrics.json`. Add `--video` with ffmpeg installed. Each output directory
must be new or empty. Keep the same shell for the remaining commands.

## Train, resume and test a taller flight

```bash
trainer=spark_lab.locomotion.unitree_g1.train_terrain
python -m "$trainer" --base-policy hiking --seed 0 \
  --cases g1_stairs_10cm g1_stairs_16cm --steps-per-env 64 \
  --iterations 40 --output "$work/start"

python -m "$trainer" --resume "$work/start/checkpoint.pt" \
  --iterations 60 --output "$work/stairs" \
  --eval-cases g1_stairs_10cm g1_stairs_16cm g1_stairs_20cm

python example/unitree_g1/run_unitree_g1_safe_navigation.py \
  --policy lab --policy-dir "$work/stairs" --case g1_stairs_20cm --viewer
```

Omit `--viewer` for headless evaluation. If GLX fails to create a window
on Linux with Mesa installed, prefix the viewer command with
`__GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1`.

Each update collects 64 steps per case in separate CPU worlds. This example
uses 12,800 transitions. Resume restores the optimizer, networks, recipe and
update count. It restarts the courses and random streams, so the split matters.
Load only trusted PyTorch checkpoints.

The first 40 updates lost the 16 cm pass. After resuming, the export cleared
all three flights. On the 20 cm flight, frozen Hiking hit the third tread at
3.94 s. The export reached all four treads in order and finished in 6.00 s.
It hit a tread at both 0.38 and 0.42 m/s.

At 0.40 m/s the export passed 34/48 cases, retaining Hiking's 32 passes and
adding `g1_stairs_20cm` and `g1_gap_log`. Repeating the split run on the
same machine reproduced the ONNX file byte for byte. Test additional speeds
and layouts before treating that gain as robust.

## Transfer and benchmark

```bash
python -m "$trainer" --initialize-from "$work/stairs/checkpoint.pt" \
  --cases g1_stair_variable g1_steps_log --iterations 10 --output "$work/transfer" \
  --eval-cases g1_stairs_16cm g1_steps_log

python "$suite" --policy lab --policy-dir "$work/transfer" \
  --cases g1_stairs_16cm g1_steps_log g1_maze_seeded --seeds 0 1 \
  --speed 0.40 --output "$work/scores"
```

Transfer keeps the networks, gait and correction bound and starts a new
optimizer. Match training `--speed` and `--seed` with suite `--speed` and
`--seeds` for direct comparisons. Only generated mazes vary with seed in
these 48 cases. Omit `--cases` from the suite to run all 48.

| Output | Use |
| --- | --- |
| `recipe.json`, `result.json`, `episodes.json` | Inspect settings, updates, new transitions and completed training episodes |
| `checkpoint.pt` | Resume or transfer training |
| `policy.onnx`, `deploy.yaml`, `validation.json` | Keep together for inference alongside the installed frozen gait |
| `evaluation.json`, `traces/` | Compare the base and exported policy when using `--eval-cases` |

## What PPO learns

The deterministic correction starts at zero. PPO explores bounded changes
to 29 joint targets using `max_delta_rad * tanh(action)`, defaulting to
0.1 rad. Its 224 inputs include body motion, gravity, the current velocity
command, joint state, nominal targets, previous correction and a 12 × 8
depth image. The frozen actor retains its gains and history.

Reward favors progress toward the current waypoint and newly earned course
events. Time, tilt, correction magnitude and changes incur penalties.
A pass earns 10 and a failure costs 10. Judge the policy by the exported
actor's physical trial results. A high training return alone cannot certify
collision avoidance or stability.

## Optional mjlab course rollouts

Activate the [separate mjlab environment](g1_mimic.md#install-mjlab-separately).
This CPU example holds two G1s at their initial joint targets on the same
course and launches a physical ball only in the second world.

```python
from contextlib import closing
import numpy as np
from spark_agent.simulation.mjlab import G1MjlabBatch
from spark_robot import UnitreeG1WholeBodyDynamic1Config
from spark_task.scenario.navigation import navigation_case, prepare_navigation_case

_, course = prepare_navigation_case(navigation_case("g1_navigation_mixed"))
cfg = UnitreeG1WholeBodyDynamic1Config()
q = np.tile([cfg.DefaultDoFVal[d] for d in cfg.DoFs], (2, 1))
kp = [cfg.MujocoMotorKps[m] for m in cfg.MujocoMotors]
kd = [cfg.MujocoMotorKds[m] for m in cfg.MujocoMotors]
with closing(G1MjlabBatch(2, course=course, enable_dynamic_ball=True, record_contacts=True)) as sim:
    sim.reset(q, np.zeros((2, 35)))
    sim.set_ball_state([[0.5, 0, 0.8]], [[-6, 0, 0]], env_ids=[1])
    hits = sim.feedback()["ball_contact"]
    for _ in range(5):
        sim.step(q[:, 7:], kp, kd)
        hits |= sim.feedback()["ball_contact"]
    print(hits.tolist())  # [False, True]
```

Each contact flag covers one 20 ms control interval. Use the scalar MuJoCo
motion suite above to score course completion, loaded landings and stability.
