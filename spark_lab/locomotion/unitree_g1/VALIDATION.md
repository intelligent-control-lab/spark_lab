# Historical G1 locomotion validation

This record describes the original training and deployment experiments.
Use the [release checks](../../../docs/RELEASE.md) for current package tests.

## Master integration and bundled policies — 2026-10-05

The original SPARK integration added support in Isaac for dynamic balls,
contact feedback, configurable actuators and materials, state resets and
body velocities used by locomotion.

The qualified ONNX actors and deployment configurations now ship with
`spark_policy`. See [pretrained](pretrained/README.md) for the corresponding
checkpoints. The public checkpoints keep the trained weights and use
portable filenames for the original training recordings.

The clean checkout passed 106 targeted tests. Both presets completed
1,000-step MuJoCo runs without falls. Repeating the 128-episode disturbed Isaac
avoidance evaluation at seed 130051 produced exactly the prior per-command
metrics, including 1/128 falls. The bundled avoidance checkpoint also resumed
for one PPO update and exported successfully into a separate test directory.
WBT and SPORT each completed four-environment, 1,000-step Isaac runs with zero
falls and exact matches to the prior state/control/stability summary metrics.
Logs remain under `outputs/locomotion/release_validation/` on the release host.

## SPARK Lab extraction — 2026-10-05

Reusable PPO lifecycle, checkpoint handling, supervised fitting and ONNX export
now live in `spark_lab`. G1 recipes, PPO settings, observation transfer and
teacher selection live in the G1 workflow’s `training/` directory.

Validation after extraction:

- 66 locomotion, migration, avoidance-evaluation and Isaac-composition tests passed.
- Five library tests passed, including real PPO/resume/export on a two-action
  tensor environment, exact supervised-update equivalence, and imports with
  robot/task/simulator modules blocked.
- 35 runtime architecture, G1 asset/agent, native SONIC and WBT tests passed.
- A fresh four-environment Isaac run completed three PPO updates; the qualified
  avoidance checkpoint resumed for one update into a separate output directory.
- Re-exporting the qualified checkpoint produced the identical ONNX SHA-256
  and exactly equal actions for batches of 1, 7 and 128 observations.
- Online MuJoCo monitoring completed 100 steps without a fall in the inference
  environment, which has no `spark_lab` installation.

The optional library also built successfully as a wheel. Artifacts and logs are
under `outputs/locomotion/lab_refactor_20261005/`. These are refactor regression
checks; the qualified policy and monitor artifacts were not replaced or retrained.

## Qualified SPARK-trained walking — 2026-10-05

The built-in 29-DoF G1 now has a qualified nominal actor, trained entirely with
SPARK infrastructure. The selected pipeline trains fresh standing and walking
PPO teachers in Isaac, then distills both behaviors into one 512-input,
29-action actor using SPARK MuJoCo observations. The source teachers have
1,801 and 1,001 PPO updates at 4,096 environments and 24 steps/update
(275,447,808 transitions in the selected teacher lineage). Distillation uses
6,000 supervised updates of 512 samples. No released training weights are used.

The final artifact is `outputs/locomotion/spark_g1_walk_20261005`. Its policy
SHA-256 is `f27744c41475a7fa746b117d234ee47d36dbc1ca5abd8ef39baddc60475feb04`.
The production `distill.py` reproduced exactly the same actor/config hashes
with networking, both legacy repositories, the research repository and the
released cache hidden. Torch/ONNX maximum absolute error was 9.54e-7.

Eight randomized 20-second trials per command and backend, seed 97031:

| Backend | Stand RMSE (m/s) | +.3 m/s RMSE | −.3 m/s RMSE | Falls |
|---|---:|---:|---:|---:|
| SPARK MuJoCo | .0163 | .0762 | .0826 | 0/24 |
| SPARK Isaac | .0187 | .0868 | .0980 | 0/24 |

All trials completed 1,000 control steps at 50 Hz. This is an engineering
qualification, not a paper reproduction or broad disturbance guarantee.
An additional eight 50-second MuJoCo trials, seed 98047, changed commands
through 0 → +.3 → 0 → −.3 → 0 every ten seconds, with no falls. Transient
braking is included in their report; average standing RMSE after the first two
seconds of each stop was .0425 m/s after forward motion and .0138 after backward.

Kinematic replay confirms alternating walking steps. After two seconds of
settling, all eight zero-command trials had no foot landings and a 1st–99th
percentile foot-height range below .076 mm. The artifact's
`gait_inspection.json` records geometric support and motion, not contact forces.

Training observations used for distillation came from seed 71000. Candidate
screening used 96017; neither is the final qualification seed. Full records,
lineage and hashes are in the artifact's `manifest.json`, `qualification.json`
and `command_transitions.json`. Raw trials and experiment records remain in
`outputs/locomotion/debug_20261005`.

The source audit found/reset-tested the reference's zero joint-velocity reset,
added an explicit way to disable push events, and tested original reward
and physical-state collection parity. All 20 checked reward terms matched
64 independently evaluated reference states; frame calculations matched 4,800
physical states within 5.41e-7. Original-recipe training still learned standing
within the tested budget. Exposing gait phase enabled sustained walking; its
zero-command stepping was resolved by distilling the separately learned
SPARK standing behavior. This does not establish one exclusive cause for the
original convergence failure.

Final tests: 52 SPARK locomotion tests and 17 research integration, continuation
and value-benchmark tests passed. The new workflow orchestrator is unit-tested;
its individual training, distillation and qualification stages were executed
during the investigation. The full expensive workflow was not rerun after
packaging the orchestrator.

Run the complete workflow using [train_walking.py](train_walking.py), described
in [TRAINING.md](TRAINING.md). This nominal actor supplies walking behavior.
The separately qualified avoidance actor and its matching monitor are described
in the later qualification sections below.

## Historical validation — 2026-09-22 onward

## Training pipeline extension — 2026-09-24

The [training plan](TRAINING_PLAN.md) is implemented in SPARK; the
[training guide](TRAINING.md) documents recipes, installation, resume/export,
evaluation and the boundary with the research value model. The original Lambda
infrastructure repositories were not edited or imported by this workflow.

New validation used SPARK's own `.venv-locomotion`, inheriting its existing
Isaac environment and installing the pipeline training extras. All 34 targeted
tests passed: the nine new CPU tests plus existing locomotion and viewer tests.
The new tests exercise the real task code with an explicit synthetic agent
fixture and real RSL PPO for push/avoid, including optimizer updates, resume
iteration/curriculum continuity, incompatible-recipe rejection, partial resets,
fall/timeout separation, ballistic trajectories, startup property writes and
ONNX export at multiple batch sizes. This is not an Isaac physics run.

A fixture-generated avoidance actor was then executed in real SPARK MuJoCo
with an empty released-asset cache and `--no-download`. Both 100-step-bounded
episodes correctly stopped on falls at step 73; all 146 transitions and
evaluation metrics were saved. This verifies the export/execution boundary,
not walking quality: the actor was trained on synthetic fixture data.
The export's maximum Torch/ONNX error was `1.49e-7`.
The same actor also passed the research collector handoff with an empty cache:
73 transitions with finite safety labels and a complete episode, with no value
checkpoint attached. Its trace is in the research repository's ignored
`logs/safety_analysis/spark_29dof/training_pipeline_contract/` directory.

The new Isaac smoke invocation was attempted:

```bash
OMP_NUM_THREADS=1 .venv-locomotion/bin/python spark_lab/locomotion/unitree_g1/train.py \
  --family avoid --smoke --output outputs/locomotion/isaac_training_validation
```

It returned status 1 at the CUDA preflight. Torch reports error 804;
`nvidia-smi` reports a driver/library mismatch (NVML 580.178). Kit/PhysX was
therefore not started. The smoke recipe and failure report are preserved in
that output directory. No new GPU-trained robot policy or convergence result
is claimed. The historical Isaac smoke runs below predate this extension.

The CPU fixture checkpoint, export and MuJoCo interoperability trace were
generated separately from the qualified pretrained actors.

## Earlier migration validation

The baseline for the migration experiments was SPARK revision
`26920156dd8c1d991cf8205f653ae24529898595`.

| Check actually executed | Result | Interpretation |
| --- | --- | --- |
| Native C++ fixture → SPARK observation/action adapter | 32 sequential push samples; observations, actor outputs and joint targets match at 1e-6 tolerance | Fixed-state numerical parity |
| NumPy/Torch actor histories | Both 480/510-input families, partial resets, exact equality | Training/deployment layout parity |
| New contract suite | 22 passed across both repositories | Includes ball free flight, contact reset, reward checks, episode boundaries, data splitting and λ cutoff behavior |
| Existing SPARK regression subset | 154 passed | Task/environment/policy/runtime/MuJoCo and dodgeball observations |
| Released push actor, MuJoCo | 300 steps with 0.2 m/s forward command, no fall | Execution smoke test |
| Released avoid actor, MuJoCo labelled collection | 4 × 1,000 steps, 53 unsafe-signal frames, no falls | Final accepted dataset |
| Released avoid actor + λ monitor, MuJoCo | 4 × 1,000 steps, no falls | Research wrapper and legacy export run |
| Released avoid actor + λ monitor, Isaac | 2 × 1,000 steps, 13 unsafe-signal frames, no falls | Sim 6 path; original 200-update value checkpoint |
| SPARK avoidance PPO | 4 environments, 3 × 24 steps, 0.4-second episodes; finite updates and checkpoint | Reset/training path only |
| SPARK push PPO | 4 environments, 2 × 24 steps; finite updates and checkpoint | Training path only |
| PPO actor ONNX exports | Maximum absolute error 5.96e-8 for final push/avoid runs | Export round trip |
| One-update actor → MuJoCo | Runs, then falls at steps 61 and 60 | Interface validation, not useful policy learning |
| λ, DPE, supervised values from SPARK data | 200 updates each, checkpoints and evaluation files produced | Reduced research training paths |
| λ value Torch/ONNX | 32 random inputs; max absolute error 2.38e-7; policy lineage preserved | Shared-loader/export round trip |
| Existing paper evaluation on accepted MuJoCo data | 23 segments, 3 unsafe; recall .2334, detection 2/3, MSE .1843, invariant accuracy .9030, FPR .8957 | Too small and inaccurate to claim monitoring quality or paper reproduction |
| Assets downloaded into a fresh cache | All 41 files verified against manifest hashes | No auxiliary checkout needed at runtime |
| Wheel builds | Policy/task/pipeline wheels built; packaged metadata and license checked | Packaging smoke test |
| Isaac failure handling | Deliberately missing config returns status 1 and a failure file | Kit fast shutdown no longer hides errors |

### Built-in SPARK G1 scene follow-up

The MuJoCo runs above used the original Unitree scene, now available through
`--mujoco-scene released`. The benchmark and research monitor now default to
SPARK's built-in `UnitreeG1WholeBodyDynamic1Config` scene and robot model.
The controller's deployment gains and observation contract remain unchanged.

The built-in model completed four 1,000-step monitored avoidance episodes at
seed 62 without a physical termination. All 4,000 learned values were finite;
55 frames had a positive measured safety signal. Native viewer runs completed
500 and 3,000 steps with live signal/value readouts; a captured window confirmed the
standard white background and grid floor. The locomotion, research integration
and viewer-info suites passed 30 tests, including ball free flight and reset
checks on both models. The built-in model also completed a 300-step push run
at 0.2 m/s without falling, and the released-scene monitor option completed
a 100-step compatibility run.

Artifacts are in the research repository's ignored
`logs/safety_analysis/spark_29dof/builtin_scene_validation/` directory.
These runs establish execution on the built-in model. The copied value model
was trained on released-scene data; its earlier accuracy measurements do not
establish accuracy on the built-in SPARK dynamics.

The implementation corrects two explicit behaviors: SPARK λ datasets distinguish
physical endpoints from event/time cutoffs (legacy mode remains available), and
a ball teleport clears stale contact history before the next observation. The
second issue was found by inspecting recorded launch events; both simulators
were rerun and every launch boundary had zero inherited ball force. Earlier
diagnostic datasets remain separate from accepted results.

The research archive stored accepted datasets and value checkpoints under
`logs/safety_analysis/spark_29dof/{data,results}/`. The `provenance/`
subdirectory recorded commands, environment inventories, acceptance
summaries and value-export validation. The runtime runs independently of
these historical paths.

This establishes the 29-DoF execution and data paths and initial training
integration. The original study left reward and plant parity, multi-seed
learning, the 37-action suite, paper tables and hardware checks open.

## Controlled replacement verification — 2026-09-23

The research repository's `docs/SPARK_REPLACEMENT_VALIDATION.md` records a
comparison using original C++ controller headers and the original simulator's
motor torque expression under deterministic fixture IO. It includes 80 cohort
runs, 512 fixed-state samples, repeated native runs and target replays.
The same observation produces identical actor outputs and value predictions
within 2.384e-7. All tested fall outcomes agree. However, avoidance observations
differ beyond the native 5 m MoCap range, and native sensor-buffer timing
differs from SPARK's current-state PD loop. Synchronizing the reference's timing
with SPARK yields exactly matching position and velocity target replays.
The built-in model also has different physical parameters. These results do
not establish native deployment equivalence or reliable value monitoring.
No production behavior was changed by this verification; its artifacts live
under the research repository's ignored `logs/safety_analysis/spark_29dof/`.

## Isaac policy and simulator checks — 2026-10-05

The current replacement target is the built-in 29-DoF G1. The qualified quiet
walking actor is `outputs/locomotion/spark_g1_walk_20261005`; its two teachers
were trained from scratch with SPARK Isaac, then distilled into one deployable
actor. The research repository's `docs/SPARK_TRAINING_PARITY.md` records that
completed experiment. The avoidance actor has now passed its separate policy
gates, as recorded below; its matching monitor has also passed qualification.

All artifacts for the follow-up are under
`outputs/locomotion/replacement_20261005/`. Its `plan.json` records the gates
before final evaluation. Development seeds are separate from the final paired
avoidance cohort. `evaluate_avoidance.py` compares the same actor with observed
versus masked ball inputs while retaining physical projectiles in both arms.
It requires 32 twenty-second episodes each at 0 and ±0.3 m/s, at most 5% falls,
at least a 50% reduction in contacted flights relative to the masked actor,
and at most 25% contacted flights while standing. The final partial flight is
included in the denominator; bootstrap intervals resample paired episodes.
Quiet standing/walking retention is tested separately in both engines.

The nominal actor's quiet gate does not imply disturbance robustness: under
training material/mass randomization, noisy observations and ±0.5 m/s planar
velocity pushes every five seconds, it fell in 61/64 development episodes.
The released avoidance actor, used only as a diagnostic, fell in 0/64 episodes
with those perturbations plus physical balls. This demonstrates that the plant
can execute robust avoidance, while our new actor still needs training.

Existing simulator regressions use the public benchmark launcher and actual
Isaac physics. The same seeds and commands were replayed with the backend file
from pre-migration HEAD, mounted read-only inside the test process.

| Policy path | Executed checks | Result |
| --- | --- | --- |
| WBT | Four robots, 1,000 control steps each, base and arm goals | Zero falls, six successful goal resets; all recorded state/control/stability summaries equal the original backend |
| SPORT | Four robots with hands, 1,000 steps each, base and arm goals | Zero falls, two successful goal resets; all recorded summaries equal the original backend |
| Native SONIC | Eight static and 24 motion execution probes using real encoder, decoder and planner assets | 32/32 stable; all root/joint/target traces in the 24 motion probes exactly equal the original backend |

These checks include finite state and active control, not just imports. WBT
also had one goal timeout and SPORT two; they do not prove universal goal
completion. SONIC probes include warm-up and motion prefixes but are short
execution probes, not twenty-second robustness trials. The separate C++ SONIC
server launcher could not start because its external deployment binary/assets
are absent on this host. That path is explicitly unverified. Exact commands,
logs and comparison JSON are under `replacement_20261005/compatibility/`.

### Ball angular-speed correction

Matched-seed traces exposed a locomotion setup error after impact: the shared
Isaac backend's 100-degree/s ball limit capped a 0.1 m sphere's rolling speed
at approximately 0.175 m/s. The same MuJoCo ball continued rolling at several
metres per second. Thus the new actor's Isaac training rarely exposed it to
the distant, departing balls seen at deployment. In development seed 111071,
the 301-update mixed actor stayed upright in Isaac but fell after 10.48 seconds
in MuJoCo, following large reactions to departing balls and respawns. This
is evidence of a distribution mismatch, not proof that it explains every fall.

The original avoidance asset does not override angular speed. The installed
PhysX schema defaults to 5729.58 degrees/s (100 radians/s). Locomotion training
and Isaac deployment now explicitly use that limit. The existing shared
backend default remains 100 degrees/s, preserving other SPARK scenarios;
`ball_max_angular_velocity_deg_s` makes the unit explicit. Checkpoint resume
preserves the old value when metadata predates the field. A changed recipe
requires explicit weight initialization, with parent provenance retained.

An actual Isaac rolling test launched a stationary-spin sphere at 6 m/s on a
flat floor. The corrected setup settled at 4.28575 m/s and 42.8576 rad/s,
matching the solid-sphere prediction of 30/7 m/s. See
`replacement_20261005/check_ball_rolling.{py,json,log}`. Repeating the same test
with the old 100-degree/s limit settled at 0.17452 m/s and 1.74522 rad/s
(`check_ball_rolling_legacy.json`), isolating the velocity cap. The affected training,
deployment and Isaac-composition suites passed 62 tests. The `avoidance_full`
and `avoidance_mixed` experiments above predate this correction; their results
are diagnostic history. `avoidance_rolling` continued from the saved mixed
checkpoint with corrected physics and a fresh optimizer. Its 1,001-update
checkpoint had no falls in 48 MuJoCo development trials, but contacted 85% of
standing flights and retained 74% of the masked actor's overall contact rate.
It was paused to focus on learning stronger avoidance.

The stronger-cost `avoidance_balanced` continuation learns a clearer response:
at 301 updates its observed/masked contact-rate ratio was 0.486, but it fell
in 12/48 MuJoCo trials. The same checkpoint fell in 1/64 quiet Isaac trials
and 7/64 disturbed Isaac trials. At 501 updates it fell in 7/48 MuJoCo trials,
still above the acceptance limit. Three recorded failures occurred during or
after evasion without an impact at the fall, indicating a balance/recovery
problem. These were development results before the first held-out avoidance
attempt described below. A larger-batch continuation adds the optional ball-free
`stand_still` reward. Its real Isaac integration smoke completed two updates,
3,072 transitions, zero physical terminations and an ONNX error of 1.79e-6.

### Robot self-collision correction

A further audit found that locomotion inherited the shared Isaac backend's
disabled robot self-collisions. Both the original Unitree 29-DoF task and
SPARK's built-in MuJoCo model enable them. Replay of recorded failure states
found wrist/hip and shoulder/torso intersections, with some leg intersections.
A controlled MuJoCo experiment changed only robot/robot collision masks while
preserving robot/ball/ground contacts. On the same 48 development trials, the
301-update balanced actor fell 12 times with the normal model and twice with
self-collisions disabled. This supports the mismatch as a contributor to the
transfer gap; disabling deployment collisions is not the correction.

Locomotion training and deployment now explicitly enable self-collisions.
The shared backend default remains unchanged, preserving WBT/SPORT/SONIC.
Old checkpoints resume with their old setting; switching requires explicit
weight initialization. The affected training/migration/Isaac-composition
suites passed 64 tests, and a real two-update Isaac smoke completed 3,072
transitions with no physical termination and ONNX error 1.79e-6.
The `avoidance_self` continuation starts from the retained `still_500` actor.
Its parent had zero falls in 96 MuJoCo trials but 30.7% standing contacted
flights, so remains unqualified. Earlier Isaac results in this follow-up used
disabled self-collisions. The nominal actor passed the corrected-plant recheck:
zero falls in 24 Isaac trials, with standing/forward/backward RMSE
0.0173/0.0894/0.0917 m/s. Its canonical manifest now references
`qualification_self_collision_isaac.json`, whose plant settings were verified
against the recorded HDF5 metadata. The older `still_500` avoidance parent
fell in 4/64 corrected-plant disturbed trials, compared with 1/64 when
self-collisions were disabled. At that stage, avoidance and its new monitor
had not yet qualified.
Artifacts are `self_collision_replay.json`,
`balanced_300_no_self/`, `self_collision_smoke/` and `nominal_self_check/`.

### First corrected-plant candidate: held-out rejection

The `self_800` candidate retained quiet MuJoCo walking and passed its
development avoidance cohort: 0/96 falls, 22.73% contacted standing flights,
and an overall observed/masked contact-rate ratio of .314. Disturbed Isaac
development trials had 1/64 falls. Its identity was frozen before opening the
reserved final cohort (`frozen_policy_selection.json`).

The reserved paired test, seed 120031, had 0/96 falls and a contact-rate ratio
of .355, but 50/182 standing flights made contact (27.47%), exceeding the
unchanged 25% limit. The separate reserved disturbed Isaac test had 2/64
falls. This candidate is rejected and no monitor was trained for it. The
full reports are in `lambda_reach/logs/safety_analysis/spark_29dof/`
`spark_replacement_20261005/`.

A contact-source audit replayed all 32 standing trials without changing
physics or the actor. Every one of the 50 scored flights included an actual
robot contact; none was solely a ground-contact artifact. The production
height-filtered contact definition remains unchanged. See
`replacement_20261005/contact_source_audit.json`.

Training continued from the saved PPO state with the corrected plant and
unchanged reward. New development cohorts used 64 episodes per command,
seed 114071. Before selecting another candidate, new final cohorts were
reserved at seeds 130011 (quiet), 130031 (128 paired episodes per command),
and 130051 (32 disturbed Isaac episodes per command). Acceptance limits are
unchanged. The exposed first test remains a failed historical result, rather
than being reused as an independent qualification set. The current plan and
checkpoint hashes remain under `replacement_20261005/`.

### Qualified avoidance actor

`outputs/locomotion/spark_g1_avoid_20261005` packages the selected actor,
checkpoint, deploy configuration, hash-verified training lineage and all policy
qualification reports. Its SHA-256 is
`90735dd9f346ab99365ffbaf047bde219ad99df8129b2e3e976dbc21408eca54`.
It is the 1,001-update corrected-self-collision checkpoint, including a checked
PPO resume after update 801. It inherits only the earlier SPARK-trained stages;
released actors supplied no weights. The selected avoidance lineage contains
290,537,472 transitions, in addition to the nominal teachers' 275,447,808.
These counts exclude discarded experiments and distillation updates.

The enlarged development cohort had 0/192 MuJoCo falls and 20.92% standing
contacted flights; disturbed Isaac development had 1/64 falls. A later checkpoint
had similar standing contacts and more MuJoCo falls. Selection was frozen in
`frozen_policy_selection_v2.json` before the new reserved tests were run.

| Reserved check | Result |
| --- | --- |
| Quiet MuJoCo, 8 episodes each at 0 and ±.3 m/s | 0/24 falls; RMSE .0214 / .1395 / .1395 m/s |
| Quiet Isaac, same commands and counts, self-collisions enabled | 0/24 falls; RMSE .0177 / .1293 / .1474 m/s |
| Paired MuJoCo physical-ball trials, 128 episodes per command | 3/384 observed falls; standing contacted-flight rate 19.91%; overall contact-rate ratio .306 against masked observations |
| Disturbed Isaac, 32 episodes each at 0, ±.3 and .6 m/s | 1/128 falls with physical balls, full training randomization/noise and five-second pushes |

Every policy gate passed. The paired test retains 384 masked-observation control
trials and episode-bootstrap intervals. Exact reports are also under
`lambda_reach/logs/safety_analysis/spark_29dof/spark_replacement_20261005_v2/`.
Fresh monitor collection/training used these exact policy bytes. The separate
value qualification and online checks have now passed as well.

### Qualified monitor and retirement checks

The new bundle lives in
`lambda_reach/logs/safety_analysis/spark_29dof/spark_replacement_20261005_v2/monitor/`.
Collection used 1,638 training, 410 validation and 512 test episodes in SPARK
MuJoCo, with whole-episode seed separation. Three λ seeds and three supervised
baselines trained for 2,000 updates each. Validation selected λ seed 2 and froze
its hash before test predictions. All three λ seeds passed the test gates.

The selected monitor achieved 97.76% temporal recall, 3.69% false-safe rate,
11.00% false-alarm rate and .1347 sample-value error on 512 held-out episodes.
The research training audit reports episode-bootstrap intervals and similarly
performing supervised baselines. These measurements apply to the stated
MuJoCo rollout distribution, not to disturbed Isaac accuracy.

The saved pair ran online for four 20-second episodes in each engine, with
4,000 finite predictions and zero falls per backend. Policy/value hashes matched
the bundle. Headless throughput was 223.5 wall-clock control Hz in MuJoCo and
32.6 in scalar Isaac deployment; simulation control remains 50 Hz with 200 Hz
physics. The updated live viewer launcher ran at 49.9 control Hz with software
rendering and a 20 FPS display in a 100-step check.

After the legacy repositories were archived, an offline monitor check passed
with the old paths absent. WBT and SPORT then repeated the four-robot,
1,000-step Isaac runs with exactly matching reported state and control metrics.
Native SONIC repeated all 32 stable probes, with its 24 motion traces matching
exactly.
The previously unavailable separate SONIC C++ server remains unverified.

Post-archive verification passed all 64 targeted SPARK locomotion and
composition tests and 44 research qualification, selection and continuation
tests. The measurements above refer to this historical experiment.
