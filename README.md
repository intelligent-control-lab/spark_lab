# SPARK Lab

<p align="center">
  <a href="CHANGELOG.md"><img alt="SPARK Lab 1.0.0" src="https://img.shields.io/badge/SPARK%20Lab-1.0.0-087E72"></a>
  <a href="#standalone-installation"><img alt="Python 3.10 or newer" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="#using-spark-simulation"><img alt="SPARK 3.0.0 for G1 simulation" src="https://img.shields.io/badge/SPARK-3.0.0-3159AA"></a>
  <a href="docs/tutorials/g1_mimic.md#install-mjlab-separately"><img alt="Optional mjlab 1.4.0" src="https://img.shields.io/badge/mjlab-1.4.0-087E72"></a>
  <a href="spark_lab/locomotion/unitree_g1/TRAINING.md#environment-and-preflight"><img alt="Optional Isaac Sim 6.0.0.1" src="https://img.shields.io/badge/Isaac%20Sim-6.0.0.1-548600?logo=nvidia&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-496879"></a>
</p>

<p align="center">
  <a href="https://intelligent-control-lab.github.io/spark/">SPARK website</a> ·
  <a href="https://github.com/intelligent-control-lab/spark">Runtime</a> ·
  <a href="docs/tutorials/">Tutorials</a> ·
  <a href="https://intelligent-control-lab.github.io/spark/research/">Research and courses</a>
</p>

SPARK Lab trains and exports policies and safety monitors for
[SPARK](https://github.com/intelligent-control-lab/spark). Lab owns recipes,
training and checkpoints. SPARK owns the robot, simulation, benchmark
definitions, inference and evaluation.

| G1 tutorial | What you can run |
| --- | --- |
| [Learn safety values](docs/tutorials/g1_safety_values.md) | Fit one λ output per safety specification, conditioned on the deployed policy. Compare predictions with measured violations in SPARK. |
| [Terrain locomotion](docs/tutorials/g1_terrain.md) | Train a CPU PPO residual and compare it with its starting gait on the same courses. |
| [Whole-body tracking](docs/tutorials/g1_mimic.md) | Learn a dynamics model and tracker from MuJoCo or batched mjlab rollouts. |
| [Recovery](docs/tutorials/g1_recovery.md) | Fit a projectile avoidance adapter while keeping the underlying controller frozen. |
| [Standing](docs/tutorials/g1_standing.md) | Run a batched mjlab update with optional torso depth and check the export in scalar MuJoCo. |
| [Walking and avoidance](spark_lab/locomotion/unitree_g1/README.md) | Inspect the bundled [checkpoints](spark_lab/locomotion/unitree_g1/pretrained/README.md), train with Isaac and export ONNX actors. |

## Standalone installation

From the Lab checkout, use Python 3.10 or newer and a compatible PyTorch
build. A safety monitor can train on an existing SPARK archive without a
simulator or a live SPARK installation.

```bash
python -m venv .venv-lab
source .venv-lab/bin/activate
python -m pip install -e '.[safety,test]'
python -m spark_lab.locomotion.unitree_g1.train_safety_value --help
python -m pytest -q tests/test_g1_safety_value.py tests/test_g1_contact_value.py
```

Add the reusable PPO, distillation and ONNX tools as needed.

```bash
python -m pip install -e '.[ppo,distillation,export,test]'
python -m pytest -q tests/test_spark_lab.py
```

## Training library

| Component | Responsibility |
| --- | --- |
| `spark_lab.ppo.PPORunner` | RSL-RL PPO, configuration checks, checkpoint lifecycle, resume |
| `spark_lab.ppo.train_ppo` | Run updates, save a checkpoint, export the deterministic actor |
| `spark_lab.distillation.fit_actor` | Supervised fitting from caller-supplied observations and teacher targets |
| `spark_lab.mimic` | Dynamics fitting and short differentiable rollouts for reference tracking |
| `spark_lab.export.export_actor` | ONNX export and numerical checks with inferred input/action dimensions |
| `spark_lab.preflight.training_preflight` | Check requested packages and device without launching a simulator |

## Using SPARK simulation

SPARK Lab and SPARK release independently. Standalone training on recorded
data does not require the SPARK runtime.

| SPARK Lab | SPARK runtime for G1 simulation |
| --- | --- |
| 1.0.0 | 3.0.0 |

Install the matching SPARK runtime first. The `g1` extra adds trajectory support.
For CPU MuJoCo on Linux x86-64, run these commands from the Lab root with
sibling checkouts named `spark` and `spark_lab` and `python3.10` on PATH.
For Python 3.12, add `--python 3.12` to the installer command.

```bash
( cd ../spark && ./install.sh --env-manager venv --path ../spark_lab/.venv \
    --profile mujoco --learned --torch-cpu --dev )
source .venv/bin/activate
python -m pip install -e '.[g1,safety,ppo,distillation,export,test]'
python -m pip check
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python -m spark_lab.locomotion.unitree_g1.train_terrain --help
```

Use the [mjlab setup](docs/tutorials/g1_mimic.md#install-mjlab-separately)
for batched tracking. It uses a different RSL-RL version from terrain PPO.
For Isaac locomotion, see [environment and preflight](spark_lab/locomotion/unitree_g1/TRAINING.md#environment-and-preflight).
To deploy a baseline, pass the exported policy directory to SPARK. Keep the
training checkpoints and run logs in Lab.

## Starting a PPO run

The library consumes an RSL-RL `VecEnv` and a runner configuration. The caller
constructs and seeds the environment and starts the simulator.

```python
from spark_lab.ppo import PPORunner, train_ppo

runner = PPORunner(env, runner_config, output, device=device)
result = train_ppo(runner, output=output, iterations=iterations)
```

Create the output directory first. `train_ppo` closes its logging writer.
The caller remains responsible for closing the environment. A subclass can
extend `checkpoint_metadata`, `validate_resume`, and `restore_metadata` to
save and validate task state. `PPORunner` restores optimizer learning rates
and continues at the next iteration. Restoring random state and resuming a
physical episode require support from the environment.

## Unitree G1 locomotion

The [G1 workflow](spark_lab/locomotion/unitree_g1/README.md) combines these utilities with
SPARK's robot, task and simulator implementations. The [training guide](spark_lab/locomotion/unitree_g1/TRAINING.md)
covers setup, recipes, checkpoint compatibility and qualification. Launchers
support both direct execution and module invocation, for example

```bash
python -m spark_lab.locomotion.unitree_g1.train --family avoid --smoke --print-config
```

The full evaluation command, including the ball observation ablation, is
`python -m spark_lab.locomotion.unitree_g1.run_benchmark`. Existing schema-1
checkpoints remain compatible. Runtime examples and policy inference can run
without installing SPARK Lab.

See the [release checks](docs/RELEASE.md) for standalone packaging and
integration tests and the [changelog](CHANGELOG.md) for release scope.
