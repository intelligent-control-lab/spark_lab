# Recover after a throw

Run these commands from the SPARK checkout, with SPARK Lab in `../spark_lab`.

Keep G1 on a timed twist while a ball crosses at head height. The unmodified
controller collides. A small adapter bends the legs before the crossing and
returns to the original reference. Training and evaluation use different
throws, with the evaluation ball travelling in the opposite direction.

## Fit and replay

Activate the [G1 tracking environment](g1_mimic.md#install-mjlab-separately).
This example runs in scalar MuJoCo on CPU. It uses the direct PD controller
by default and needs no external dataset.

```bash
source ../spark_lab/.venv-mjlab/bin/activate
work=$(mktemp -d)
recipes=../spark_lab/spark_lab/locomotion/unitree_g1/recipes
player=example/unitree_g1/run_unitree_g1_whole_body_tracking.py
python -m spark_lab.locomotion.unitree_g1.train_recovery \
  --case g1_twist --train "$recipes/duck_train.json" \
  --eval "$recipes/duck_eval.json" --output "$work/duck"
python "$player" --case g1_twist --projectiles "$recipes/duck_eval.json" \
  --adapter "$work/duck/adapter.json" --viewer
```

Drop `--adapter` to see the collision. For an offscreen recording replace
`--viewer` with `--video "$work/duck.mp4"`. Add the same `--policy-dir` to
both commands to fit and replay over a [frozen ONNX tracker](g1_mimic.md).

The trainer searches knee bend and lead time in physical rollouts. It first
minimizes failed trials, then joint error on successful trials. The example
selected a 0.32 rad bend with 0.50 s lead time. The held-out throw passed
with 0.0406 rad joint RMSE. This baseline targets high, visible crossings.
Low shots and late reveals can still cause contact.

| File in the run directory | What to inspect |
| --- | --- |
| `training.json` | Parameters, training schedules and per-trial scores |
| `adapter.json` | Selected parameters and frozen tracker digest |
| `evaluation.json` | Frozen and adapted outcomes for each unseen throw |
| `000_recovery.jsonl` | Original motion, visible projectile samples, adapted targets and actions |

All throws must enter the scene. The robot must stay stable, avoid forbidden
contacts and meet the original tracking tolerances through the entire motion.
For the final `--hold-s` seconds (default 0.3), every sample must also be
within tolerance after the last projectile leaves. The reference clock keeps
running during avoidance.

## Import a RecoveryMimic task

Use `--projectiles task.json` to place only its explicit throws over any
motion. Use `--recovery-task` with a rooted clip to import the stand or
walking window, local XY origin, final pose hold and step budget too.
This example uses a sibling checkout and its short public stand fixture.

```bash
repo=../recoverymimic
tasks="$repo/configs/tasks/projectiles"
motion="$repo/docs/results/baselines/p4-evidence/g1_public_knees_bent.npz"
python "$player" --motion "$motion" \
  --recovery-task "$tasks/stand_two_balls.json" --viewer
```

Use `--task-windows --motion "$motion"` with the trainer to import windows
from each training and evaluation JSON. Supply a full walking clip for
walking tasks. SPARK validates the requested frame range. Robot assets,
weights, random throw samplers and external success criteria stay separate.

## Customize the policy

- Edit a recipe's `throws` list to combine linear, ballistic and rolling
  paths. Set `visible_from` in seconds on the episode clock. Hidden projectiles
  still collide. Paths are prescribed through impact. For a free sphere, see
  [mjlab course rollouts](g1_terrain.md#optional-mjlab-course-rollouts).
- Pass a callable with `reset()` to the whole-body runner's `adapter` argument.
  It receives time, qpos, qvel, the current reference and visible projectile
  rows. Each row contains XYZ, velocity, radius, visibility and timestamp.
  Hidden rows are zero. Return 29 joint targets in SPARK order.
- Use `spark_lab.locomotion.unitree_g1.training.recovery.fit_adapter` with
  your own candidates, adapter factory, rollout and objective. To train the
  underlying tracker, `MimicTrainer` takes an actor factory and differentiable
  cost. Keep evaluation motions and throws separate from training.
