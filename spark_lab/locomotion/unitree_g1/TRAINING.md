# Train G1 locomotion in SPARK Lab

Run from the Lab checkout. Examples assume SPARK is in `../spark`.
Complete [environment setup and preflight](#environment-and-preflight) first.

This workflow requires SPARK and its Isaac installation. It does not import
`unitree_rl_lab-lambda`, `unitree_mujoco-lambda`, `hj_humanoid` or `lambda_reach`,
and from-scratch training does not load or download a released policy.

| Component | SPARK owner |
| --- | --- |
| Built-in 29-DoF G1, PhysX articulation, PD and contact sensors | `spark_robot` / `spark_agent` |
| Batched task, noisy actor/privileged critic observations, rewards, resets, events | `spark_task.simulation.isaac_locomotion_training` |
| Task defaults, reward weights, PPO settings and JSON recipes | G1 `training/config.py` and `recipes/` |
| Command/ball curriculum implementation | `spark_task.utils.locomotion_curriculum` |
| Seeded startup material/mass properties | `spark_agent.simulation.isaac.unitree_g1.locomotion_randomization` |
| Generic PPO, resume, supervised fitting and ONNX export | Optional `spark_lab` package using RSL-RL 3.0.1 |
| G1 checkpoint contracts and teacher workflow | G1 `training/` integration and launchers |
| Deterministic actor evaluation and trajectory output | `run_benchmark.py`, `spark_pipeline.locomotion_evaluation` |

The [generic training library](../../../README.md) is robot/task agnostic. It
receives environments, runner configuration and teacher batches from the caller.
G1-specific defaults, observation transfer, teacher selection and qualification
criteria stay in this workflow. The launchers have moved to
`spark_lab/locomotion/unitree_g1/`. Schema-1 checkpoints remain compatible.

## Qualified walking workflow — 2026-10-05

The successful local recipe trains two PPO teachers in SPARK Isaac, then
distills their standing and walking behavior into **one** deployed actor:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train_walking.py \
  --output outputs/locomotion/my_walking_run
```

Defaults are 4,096 environments, 1,801 standing-teacher PPO updates, 1,001
walking-teacher PPO updates, and 6,000 supervised distillation updates. Both
teachers start from random weights. The standing teacher uses the reference
nominal task; the walking teacher uses the optional gait clock and full
straight-line commands without initial pushes or startup randomization.
Distillation uses their SPARK MuJoCo observations, augments commands and the
standing clock, and queries the frozen SPARK teachers for action targets.
No released actor weights are used. Deployment loads one 512-input actor;
there is no runtime teacher selection or scripted standing controller.

The workflow gates each teacher's required behavior, then requires eight
randomized 20-second episodes per command (0, +.3, −.3 m/s) in **both** engines.
Distillation data use seed 71000 and final qualification uses 97031. A failed
gate stops the workflow and records `status.json`; iteration counts do not
guarantee convergence. Logs, teachers, rollouts and the final `actor/` stay
under the selected output directory. The lower-level original recipes below
remain available for comparison and component training.

The policy package includes the qualified walking actor. The
[training checkpoint](pretrained/README.md) supports initialization for
further training. The actor passed all 48 held-out trials
with no falls; standing RMSE was .016–.019 m/s and walking RMSE .076–.098 m/s.
See [validation results](VALIDATION.md). To view forward walking:

```bash
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/run_benchmark.py \
  --pretrained walking --backend mujoco --viewer --no-download \
  --velocity-command 0.3 0 0 --episodes 2 --steps 1000 \
  --output outputs/locomotion/walking_viewer.hdf5
```

Choose a fresh output filename on subsequent runs. This is a nominal walking
actor using the avoidance-compatible observation layout. The separately
qualified avoidance actor also ships with the policy package.
See [validation results](VALIDATION.md) for its evaluation and lineage.

The selected avoidance refinement settings are preserved in
`recipes/avoidance_refinement.json`: self-collisions enabled, the corrected
ball angular limit, 70% ball episodes, 40% standing commands, full training
disturbances, collision weight −100, termination weight −1000 and the optional
ball-free standing weight −.02. The final stage used 4,096 environments,
fixed learning rate 1e-4, entropy coefficient .0003 and preserved learned
exploration noise. For further refinement of the qualified SPARK actor:

```bash
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --initialize-from spark_lab/locomotion/unitree_g1/pretrained/avoidance/checkpoint.pt \
  --recipe spark_lab/locomotion/unitree_g1/recipes/avoidance_refinement.json \
  --num-envs 4096 --iterations 1000 \
  --learning-rate .0001 --learning-rate-schedule fixed --entropy-coef .0003 \
  --output outputs/locomotion/my_avoidance_refinement
```

This preset was verified as refinement within the saved SPARK lineage, not
as a standalone guarantee of convergence from fresh nominal weights. The
earlier teachers predate the self-collision correction; their saved checkpoints
retain that training provenance, while final Isaac qualification enables
self-collisions. New actors must pass the gates.

`distill.py` also accepts existing complete teacher runs and recorded rollouts.
It verifies checkpoint, actor, config and trajectory hashes and shared motor/
observation contracts. Distilled checkpoints record supervised updates
separately from their PPO teacher lineage. Their critic is inherited and PPO
optimizer state is fresh: use `--initialize-from` for subsequent PPO training;
`--resume` deliberately rejects these checkpoints. `--learning-rate` and
`--learning-rate-schedule fixed` allow conservative refinement; ordinary PPO
defaults remain 0.001 with the reference adaptive schedule.

The lower-level `train.py` initializes from scratch unless `--resume` or
`--initialize-from` is supplied. The
default exported actor uses the existing 480-input (`push`) or 510-input (`avoid`)
deployment contract, 29 actions, 5 ms physics and 20 ms control. The asymmetric
critic has 15 additional base-linear-velocity history entries.

`--initialize-from` provides a separate warm-start operation using a SPARK
checkpoint: actor/critic weights are loaded, while optimizer and curriculum
restart. Learned per-joint exploration noise is preserved unless
`--initial-noise-std` explicitly replaces it. Parent checkpoint hashes and
initialization choices are saved in every subsequent checkpoint.
Replace `base_warmup` below with your own avoidance warm-up run.

```bash
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --initialize-from outputs/locomotion/base_warmup/checkpoint.pt \
  --reset-ball-inputs --initial-noise-std 0.3 --entropy-coef 0.001 \
  --ball-warmup-iterations 300 --iterations 1000 \
  --output outputs/locomotion/avoid_finetune
```

New avoidance runs with a ball-free warm-up initialize the 30 ball-input
columns of the actor and critic to zero. Otherwise those unused, random
columns can abruptly disrupt the learned controller when balls first become
visible. `--reset-ball-inputs` applies this initialization when loading an
older warm-up checkpoint. Ball inputs receive ordinary PPO gradients once
enabled. This changes initialization, not deployment observations.

`recipes/nominal_native.json` instead trains the original 480-input nominal
task (`family: push`), with reference disturbances and curriculum sampling.
It has no physical ball. Train that recipe with
`--output outputs/locomotion/native_nominal` and qualify the walking actor.
Then use `--extend-ball-inputs` to transfer the checkpoint into the 510-input
avoidance layout.

```bash
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --initialize-from outputs/locomotion/native_nominal/checkpoint.pt \
  --extend-ball-inputs --recipe spark_lab/locomotion/unitree_g1/recipes/avoidance.json \
  --iterations 1000 --output outputs/locomotion/native_avoidance
```

The transfer checks that motor targets and all shared observation transforms
match. It appends 30 zero-weight ball-history columns to both actor and critic,
preserving their outputs and the learned exploration noise before fine-tuning.
Observation normalization is currently unsupported for this transfer. Metadata
records the parent checkpoint and extension; the continuation script selects
the extension automatically for a qualified 480-input actor. This capability
does not establish that an unqualified nominal checkpoint can walk.

The separate gait-clock experiment uses a 512-input actor. It adds sine/cosine
of the 0.8-second gait phase to the avoidance layout, exposing the phase used
by the existing foot-contact reward. Unitree provides this observation function
but leaves it disabled in the reference nominal recipe. This is a task
adaptation for training, not a correction to that reference recipe. All 29
motor actions still come from the learned actor. The initial task uses full
forward/backward commands without pushes or startup randomization:

```bash
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --recipe spark_lab/locomotion/unitree_g1/recipes/nominal_phase.json \
  --config ../spark/module/spark_policy/spark_policy/control/whole_body/unitree_g1/locomotion/resources/configs/avoid_phase.yaml \
  --num-envs 4096 --iterations 4000 --output outputs/locomotion/phase_nominal
```

Both arguments are needed: the recipe sets the task, and the deploy config
enables the clock. Deployment advances it once per 50 Hz policy action and
resets it per episode, matching training. Random initial training episode
lengths refresh the clock observation before the first action. Existing
480/510-input policies retain their original observations. Qualify this actor
before fine-tuning with the avoidance recipe.

Task JSON recipes can override named `reward_weights`, for example
`{"reward_weights": {"track_linear": 3.0, "termination": -1000.0}}`.
Overrides are validated and stored with the checkpoint. The command curriculum
checks progress once per nominal episode period. The reference nominal recipe
uses `command_curriculum_sampling: "boundary"`: like Unitree, it samples only
episodes resetting on that exact step. The legacy/default `"window"` mode
averages all episodes completed during the period. These schedules can promote
at different times. Partial-period sums are checkpointed in window mode, and
checkpoints without this setting retain window mode on resume. The score
is logged as `Curriculum/tracking_score`. For staged training, set `--ball-warmup-iterations` above
the first run's length, check actual command tracking, then initialize the
avoidance stage from the selected SPARK checkpoint.

`run_benchmark.py --family avoid --no-ball` checks command tracking without a
physical obstacle. It uses explicit zero ball observations, matching warm-up,
and records this condition in the trajectory metadata. Run ball trials as well:
tracking error in those trials includes intentional evasion.

## Environment and preflight

Start with a working SPARK 3.0.0 Isaac installation on Linux x86-64 with
an NVIDIA GPU. Run SPARK's Isaac checks first. In a **Conda or system**
installation, use the Isaac interpreter to create a separate training
environment that inherits SPARK and Isaac.

```bash
bash tools/setup_locomotion_env.sh /path/to/isaac/environment/bin/python
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py --preflight-only
```

If SPARK and Isaac are in a **dedicated uv or venv environment**, activate it
and install Lab there directly. A nested virtual environment cannot inherit
the parent environment's local packages. Use the activated `python` in place
of `.venv-locomotion/bin/python` throughout this guide.

```bash
python -m pip install -e '.[g1,ppo,distillation,export]'
python -m spark_lab.locomotion.unitree_g1.train --preflight-only
```

Validated package interfaces: Python 3.12, Isaac Sim 6.0.0.1, IsaacLab 13.0.0
development checkout, Torch 2.11.0+cu128, RSL-RL 3.0.1, TensorDict 0.14.2,
ONNX 1.21.0, ONNX Runtime 1.29.0. The backend uses this Isaac installation's
Warp tensor API; other Isaac major versions are not claimed compatible.

Preflight checks package versions and CUDA availability without launching
Isaac. Run the four-environment smoke test below before a long training job.

## Smoke test, then train

Run from the SPARK Lab repository root. Every output directory must be new.
Start with four environments and three PPO iterations to exercise physical
stepping, partial resets, both warm-up phases, training and export.

```bash
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --family avoid --smoke --output outputs/locomotion/avoid_smoke
```

The smoke preset uses 0.4-second episodes and a 32/32 network. It enables
the ball after 24 control steps. These settings exercise the software paths
and cannot learn a useful walking policy.

The following commands exercise the original nominal recipe and later
avoidance handoff. Use the qualified workflow above for the tested walking
route on the built-in model:

```bash
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --recipe spark_lab/locomotion/unitree_g1/recipes/nominal.json \
  --num-envs 4096 --iterations 1000 --output outputs/locomotion/nominal
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/qualify.py \
  --policy-run outputs/locomotion/nominal --output outputs/locomotion/nominal_check
```

Continue only after qualification passes.

```bash
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --initialize-from outputs/locomotion/nominal/checkpoint.pt \
  --recipe spark_lab/locomotion/unitree_g1/recipes/avoidance.json \
  --reset-ball-inputs \
  --num-envs 1024 --iterations 1000 --output outputs/locomotion/avoidance
```

The nominal recipe retains the 510-input actor for later avoidance, with zero
ball observations and no avoidance termination penalty. It uses the reference
locomotion rewards and lateral/yaw command training. The avoidance recipe
restores avoidance rewards and the full forward/backward command range without
restarting a narrow curriculum. Iteration budgets do not establish convergence.

New training and Isaac evaluation use implicit PhysX position drives with
the reference 29-DoF motor torque/speed limits, armature .01 and zero joint
friction. Generic SPARK backend defaults remain unchanged. Training randomizes
initial episode lengths, as the original Unitree launcher does. Old checkpoints
retain their explicit-PD / initial-phase semantics on resume. To evaluate those
with the previous Isaac plant, pass `--isaac-actuator-mode legacy_explicit` to
`run_benchmark.py`. Changing actuator mode during checked resume is rejected;
use explicit weight initialization for a changed recipe.

`qualify.py` runs eight seeded randomized resets per command in each simulator;
it rejects any falls, short trajectories, standing RMSE >.05 m/s or walking
RMSE >.2 m/s at ±.3 m/s. The general benchmark exposes these resets through
`--randomize-reset`; its default remains the fixed nominal pose for historical
comparisons. `diagnose_training.py` evaluates an ONNX actor inside the training
environment, including weighted reward contributions, without performing PPO.

To train either family from scratch, choose one of the commands below.

```bash
# Normal training from scratch (cost depends on GPU and environment count).
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --family avoid --num-envs 1024 --iterations 5000 \
  --output outputs/locomotion/avoid_seed42

# Locomotion without a ball, including lateral/yaw commands.
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --family push --num-envs 1024 --iterations 50000 \
  --output outputs/locomotion/push_seed42
```

Normal training uses 512/256/128 networks, 24 rollout steps per
environment, 20-second episodes and four PPO minibatches. Iteration counts are
training budgets, not evidence that the resulting policies have converged.

The default training recipe includes:

- Seeded friction buckets in [0.3, 1.0], zero restitution, and torso mass offset
  in [-1, 3] kg with proportional inertia scaling. The training floor uses
  multiplicative friction combination so its coefficient 1 does not mask the
  robot randomization. This is startup randomization, not a per-step operation.
- Root XY/yaw reset randomization, zero reset joint velocity, observation noise, and
  planar velocity pushes in [-0.5, 0.5] m/s every five seconds.
  Zero joint velocity matches Unitree's multiplicative reset of its zero
  defaults; `reset_joint_velocity` specifies optional absolute perturbations.
- Commands resampled every ten seconds, with 2% standing commands. The command
  range starts at ±0.1 and expands by 0.1 after sufficiently good completed
  episodes, bounded by the family ranges. Tracking accumulated before an early
  fall is normalized by the full episode length, so short falls do not advance
  the curriculum. The nominal recipe selects the reference manager's sampling
  schedule; other recipes can retain the legacy window average explicitly.
- For avoidance, zero ball observations/rewards and a physically parked ball
  during warm-up, followed by physical launches every 3–5 seconds. Sampling
  stays on the simulation device. Standing-ball hits do not terminate an
  episode; falling does. Time limits are supplied separately to RSL for its
  timeout bootstrap handling.

Use `--ball-warmup-iterations 0`, `--no-curriculum` or `--no-randomization` to
disable the corresponding feature. `--recipe recipe.json` overrides task
fields; for example `{"standing_probability": 0.1, "push_interval": 8.0}`.
`ball_episode_probability` defaults to 1.0. Setting it to 0.8 samples a physical
ball for 80% of avoidance episodes and reserves 20% for ball-free locomotion.
Absent balls are parked away from the robot; both actor/critic ball histories
and all three avoidance rewards are zero for those episodes. The per-episode
choice persists across launch intervals and changes only on that row's reset.
This is an optional training adaptation to retain behavior when no ball is
present, separate from the initial global warm-up.
An optional `reward_weights` entry such as `"stand_still": -0.02` penalizes
squared joint velocity only when the command norm is at most 0.1 and the
episode has no ball. It leaves physical-ball evasion and walking unpenalized
by this term. It is disabled in the default recipe.
The avoidance recipe also sets `ball_max_angular_velocity_deg_s` to about
5729.58 (100 rad/s), matching the PhysX default used by the original avoidance
asset. The explicit unit matters: 100 degrees/s artificially limits a 10 cm
ball to about 0.175 m/s when rolling. Pre-correction checkpoints preserve that
old physics on resume; use the current avoidance recipe and `--initialize-from`
to train under the corrected dynamics. Isaac deployment uses the corrected
locomotion setting as well.
Locomotion training and Isaac deployment enable robot self-collisions, matching
the original Unitree task and the built-in MuJoCo model. The shared backend's
default remains unchanged for other SPARK policies. Older checkpoints without
`allow_self_collision` retain `false` on resume; use the current recipe with
`--initialize-from` to continue under the corrected plant.
Set `push_interval` to zero to disable pushes. A zero `push_velocity` range
instead sets horizontal velocity to zero at each event, which brakes the robot.
`--print-config` resolves the full recipe without launching Isaac.

## Checkpoints, resume and export

Training writes `training_config.json`, `deploy.yaml`, TensorBoard events,
periodic `model_N.pt`, final `checkpoint.pt`, `policy.onnx`, `validation.json`
and `result.json`. Metadata records package versions, deployment/URDF hashes,
startup property statistics, training counts and export error. RSL also saves
the source Git diff in the run directory. `model_N` follows RSL's zero-based
iteration naming; the checkpoint metadata records completed iterations.

```bash
# Recipe, PPO optimizer and curriculum continue in a new run directory.
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --resume outputs/locomotion/avoid_seed42/checkpoint.pt --iterations 1000 \
  --output outputs/locomotion/avoid_continued

# Export any periodic checkpoint on CPU, without launching Isaac.
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/export.py \
  --checkpoint outputs/locomotion/avoid_seed42/model_100.pt \
  --output outputs/locomotion/avoid_iter100_export
```

Resume restores policy, critic, optimizer, adaptive learning rate and task
curriculum/counters. Physics episodes and RNG streams restart: this is not
bit-for-bit continuation of the simulator. For custom runs, keep `deploy.yaml` beside the
checkpoint or supply it with `--config`. The two bundled checkpoints resolve
their matching configuration from the policy package. Incompatible task/PPO/deploy recipes
are rejected. Legacy checkpoints lacking SPARK metadata are not accepted by
the checked-resume path.

ONNX includes the actor normalizer and deterministic mean action, with dynamic
batch size. Export checks batch sizes 1 and 7 plus current observations against
Torch at 1e-5 absolute/relative tolerance. The critic is not needed for deployment.

## Evaluate an exported policy

```bash
.venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/run_benchmark.py \
  --family avoid --backend mujoco --episodes 10 --steps 1000 --seed 100 \
  --policy outputs/locomotion/avoid_seed42/policy.onnx \
  --config outputs/locomotion/avoid_seed42/deploy.yaml \
  --velocity-command 0.3 0 0 --no-download \
  --output outputs/locomotion/avoid_seed42_mujoco.hdf5
```

Use `--backend isaac` for Isaac evaluation; `--viewer` shows the run.
MuJoCo supports `--software-rendering` if required by the local display.
Custom actor execution with the built-in scene does not download or require
the released actor cache. Repeat evaluation at zero/forward/backward commands,
and across held-out seeds. For `push`, also test lateral/yaw commands.

Alongside HDF5, `.summary.json` contains episode terminations and measured
throughput; `.metrics.json` contains tracking RMSE, fall fraction, episode
duration and ball-contact frame fraction. Contact counts are the existing
height-filtered simulator signal, not a paper safety score. Compare seeds and
commands before calling the policy reliable; a successful export is insufficient.

## Validation status (2026-09-24)

The CPU tests execute both task families using an explicitly synthetic simulator
fixture, real RSL PPO updates, checked resume, checkpoint export, ONNX inference,
partial resets, physical-terminal versus timeout handling, ball warm-up,
command bounds, analytical projectile trajectories and property-write contracts.
They validate implementation interfaces and do not establish Isaac physics or
trained locomotion quality. A fresh Isaac GPU smoke run completed on 2026-09-24,
including randomization and PPO/ONNX export. A direct physical check found that
the built-in URDF's eight fixed toe/heel links carry ground forces; the task now
groups these with each ankle for gait/slide rewards and excludes them from
undesired contacts. The regression fixture includes these actual link names.
Longer retraining and held-out rollout checks determine policy quality.
