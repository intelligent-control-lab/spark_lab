# G1 locomotion and moving-obstacle benchmark

To train a policy-conditioned monitor from SPARK rollouts, see
[G1 safety values](../../../docs/tutorials/g1_safety_values.md).
The `train_safety_value` module uses only a training archive, NumPy
and PyTorch. Use `train_contact_value` to reproduce a legacy contact-only fit.

For synthetic navigation, stairs, boxes and gaps, see
[G1 terrain training](../../../docs/tutorials/g1_terrain.md). The
`train_terrain` module uses CPU MuJoCo and the shared SPARK Lab PPO runner.

For [whole-body joint tracking](../../../docs/tutorials/g1_mimic.md),
`train_mimic` trains a dynamics model and tracker on named G1 clips.
Use a separate environment for the optional mjlab backend. Record moving
references with `record_references` and [fit a recovery adapter](../../../docs/tutorials/g1_recovery.md)
with `train_recovery`.

## Walking and ball avoidance

This SPARK Lab workflow trains walking and avoidance actors with Isaac PPO,
distills them, exports ONNX policies and evaluates trajectories in Isaac or
MuJoCo. See the [training guide](TRAINING.md), [measured results](VALIDATION.md)
and [provenance](PROVENANCE.md).

For a short run with the installed policy, copy the
walking example in SPARK at `example/unitree_g1/run_unitree_g1_locomotion.py`.
The full evaluation launcher here also handles released reference policies,
randomized resets, ball input ablations, metrics and HDF5 export.

## Install

Install SPARK using its root instructions. MuJoCo execution additionally needs
`onnxruntime`, `PyYAML`, and `h5py`. `spark_pipeline[trajectory]` declares the HDF5
extra. The tested migration environment used Python 3.12.13, NumPy 2.3.1,
MuJoCo 3.8.0, ONNX Runtime 1.29.0 and h5py 3.16.0. NumPy must also satisfy SPARK's
Numba version constraint; an unconstrained upgrade to NumPy 2.5 is incompatible
with the Numba installation used for validation.

Training additionally requires SPARK's Isaac setup plus
`spark_lab[ppo,distillation,export]` (RSL-RL 3.0.1, TensorDict, TensorBoard and
ONNX tools). Validation used Isaac Sim 6.0.0.1, an IsaacLab development checkout
reporting package version 13.0.0, Torch 2.11.0+cu128, and TensorDict 0.14.2.
These are the local tested versions, not a claim of compatibility with all
IsaacLab releases. The launchers start `isaaclab.app.AppLauncher` before importing
Isaac components. A plain `SimulationApp` selected incompatible Warp/physics
settings in the tested environment.

Run the following from the SPARK Lab repository root with the selected environment's
Python. Output paths must be new; existing datasets and training directories
are protected against accidental replacement.

## Execute the bundled SPARK-trained policies

The policy package ships the verified ONNX and deployment files.
SPARK Lab holds the corresponding [training checkpoints](pretrained/README.md).
Run either command from the repository root.

```bash
python spark_lab/locomotion/unitree_g1/run_benchmark.py \
  --pretrained walking --backend mujoco --viewer --velocity-command 0.3 0 0 \
  --episodes 1 --steps 1000 --output outputs/locomotion/walking.hdf5

python spark_lab/locomotion/unitree_g1/run_benchmark.py \
  --pretrained avoidance --backend mujoco --viewer --velocity-command 0.3 0 0 \
  --episodes 1 --steps 1000 --output outputs/locomotion/avoidance.hdf5
```

Use `--backend isaac` with the Isaac environment, omit `--viewer` for headless
execution, or add `--software-rendering` for the MuJoCo software renderer. These
presets verify local artifacts and do not download released policies. The
walking preset disables balls and avoidance enables them.

## Execute the original released reference policies

```bash
python spark_lab/locomotion/unitree_g1/run_benchmark.py \
  --family avoid --backend mujoco --episodes 4 --steps 1000 --seed 52 \
  --output outputs/locomotion/avoid.hdf5

python spark_lab/locomotion/unitree_g1/run_benchmark.py \
  --family avoid --backend isaac --episodes 2 --steps 1000 --seed 62 \
  --output outputs/locomotion/avoid_isaac.hdf5
```

Use `--family push` for velocity tracking without a ball, `--viewer` for rendering,
and `--policy actor.onnx --config deploy.yaml` for a different compatible actor.
MuJoCo defaults to `--mujoco-scene spark`: the built-in
`UnitreeG1WholeBodyDynamic1Config` and `unitree_g1/mjcf/g1_29dof_whole_body.xml`,
including the standard white background and grid floor. The adapter derives the
free robot root from the named joints and adds a physical ball for avoidance.
Actor observation history, PD gains and default joint positions still come from
the actor's deployment configuration.

Use `--mujoco-scene released` to reproduce the original Unitree scene used by
the initial migration validation. This selects a different robot model as well
as different visuals; existing learned value accuracy does not automatically
transfer between them. The scene profile, robot config, XML path and XML SHA256
are recorded in trajectory metadata. The XML hash covers the selected file;
the external manifest separately identifies released meshes and included XMLs.

Viewer runs are paced against simulation time. Closing the window truncates the
current episode and stops collection; headless runs remain unpaced.
`--velocity-command VX VY YAW_RATE` sets a fixed body velocity command (default zero).
The Python factory also accepts task/agent overrides.
Both CLIs use 5 ms physics and a 20 ms policy period.

The default scene uses SPARK's installed robot assets and downloads only the
selected released actor. `--mujoco-scene released` also resolves its original
scene, meshes and license from the manifest (41 files including both actors,
about 22 MB). Downloads use fixed Git commits and are verified against SHA256. Assets live under
`~/.cache/spark/g1-locomotion-v1`; `--cache-dir` or `SPARK_ASSET_CACHE` changes the
parent cache directory. `--no-download` verifies and uses an existing cache.
See [PROVENANCE.md](PROVENANCE.md) and the policy resource manifest for licenses
and exact source identities. Neither auxiliary λ repository is imported.

## Train and export

```bash
python spark_lab/locomotion/unitree_g1/train.py \
  --family avoid --num-envs 4 --iterations 3 --steps-per-env 24 \
  --episode-seconds 0.4 --hidden-dims 32 32 --seed 42 \
  --output outputs/locomotion/ppo_smoke

python spark_lab/locomotion/unitree_g1/run_benchmark.py \
  --family avoid --backend mujoco --episodes 2 --steps 100 \
  --policy outputs/locomotion/ppo_smoke/policy.onnx \
  --config outputs/locomotion/ppo_smoke/deploy.yaml \
  --output outputs/locomotion/ppo_smoke_mujoco.hdf5
```

The 0.4-second episode setting deliberately exercises automatic resets. It is a
code-path test, not a policy-learning recipe. Normal episodes default to 20 seconds;
normal networks default to 512/256/128. Training emits RSL `model_N.pt`, resolved
`training_config.json`, `deploy.yaml`, and an ONNX actor with numerical round-trip
results in `validation.json`. `--resume model_N.pt` restores RSL policy/optimizer
state into a new output directory. Simulator state and RNG streams are restarted.

The task implements noisy actor and clean privileged-critic histories, velocity
tracking, 5-second velocity pushes, named-joint PD, ball launches every 3–5 seconds,
and the Unitree reward equations. Avoidance uses forward/backward commands.
Startup friction/torso-mass randomization, bounded command progression and a
configurable ball warm-up are now implemented. Normal avoidance training starts
with 500 iterations of ball-free balance/locomotion; `--ball-warmup-iterations 0`
enables the ball immediately. `--no-curriculum` uses final command ranges.
These are explicit SPARK training choices, not a claim of exact original-recipe
or learning parity. The [training guide](TRAINING.md) covers validation limits.

## Interfaces and schema

`spark_pipeline.locomotion.make_locomotion_environment` composes the existing
`DirectPipeline`, G1 robot config, simulator agent, and `MovingObstacleTask`.
`UnitreeLocomotionPolicy` implements SPARK's `BasePolicy`. It validates named
joints and deploy metadata, computes body-frame ball observations using full
WXYZ attitude, and repeats the first observation across history after reset.
Histories are oldest-first within each term, then concatenated by term.

`EpisodeWriter` writes `spark.trajectory.v1` HDF5:

| Location | Rows | Contents |
| --- | --- | --- |
| root attributes | — | Schema, alignment, JSON run metadata, model/config/asset hashes and package versions |
| `episodes/episode_N/states` | T+1 | Time, WXYZ root pose, velocities, named joints, optional ball state, height/tilt/contact measurements |
| `.../transitions` | T | Applied `policy_obs`, raw action, joint target, physical termination, truncation, event onset/ID |
| `.../derived` | T | Optional observer measurements of the post-action state |

The alignment is `policy_obs[t], action[t], state[t+1], derived[t]`.
Joint names and episode seed are stored as episode attributes. A dataset is
marked complete only after an explicit terminal or truncation boundary; an
exception leaves an incomplete episode. Collection limits are truncations.

The benchmark terminates at height below 0.2 m or tilt above 0.8 rad. Avoidance
also terminates on torso contact while height is below 0.4 m; standing ball hits
do not terminate. Ball/torso force fields summarize contacts over physics
substeps. Ball force includes ground contact, allowing an observer to choose
its own ground filter. MuJoCo reports peak individual contact force; Isaac
reports peak net sensor force. These measurements are not numerically identical
in simultaneous-contact cases. Research thresholds belong in the observer.

`collect_episodes(..., observer=...)` accepts a passive callback receiving the
previous output, applied policy information, and following output. Its returned
numeric fields are saved under `derived`. The callback does not select controls.

## Tests and validation scope

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider \
  tests/test_locomotion_training.py tests/test_pretrained_locomotion.py
```

SPARK runtime tests in `tests/test_locomotion_migration.py` compare saved native C++ observations/actions/targets, NumPy and Torch
histories including partial reset, named-joint permutations, full quaternion
rotation, ball free flight, termination semantics, and HDF5 boundaries.
Release/physical tests require the verified asset cache; otherwise they skip.
The installed ROS pytest plugin was unrelated and incompatible with this Python
environment, hence the explicit plugin-autoload setting.

The maintained replacement target is the user-selected built-in 29-DoF G1.
Its policy and existing-simulator gates are recorded in the validation
report. Exact paper reproduction would additionally require the original
37-action flat/rough/collision profiles, experiment manifests and hardware
checks. Those are separate from this 29-DoF replacement; these examples do not
command a real robot.
