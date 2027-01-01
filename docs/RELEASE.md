# SPARK Lab release checks

SPARK Lab 1.0.0 targets SPARK 3.0.0 for G1 simulations. The
standalone tools install independently. Prepare the release in a clean
Lab checkout. The Lab package version in
`pyproject.toml` and `spark_lab/__init__.py` must agree. Match the
`g1` extra's `spark_pipeline` pin to the SPARK runtime used for integration
and record changes in [the changelog](../CHANGELOG.md). Keep a record
of both revisions, Python and PyTorch versions, test outcomes and archive
digests for each candidate. Use the Lab version for the Git tag. CI checks
that a tag such as `v1.0.0` matches the installed Lab wheel.

## Verify the standalone distributions

Use Python 3.10 or 3.12 in an isolated build environment. Run the commands
from the Lab root. The temporary directory holds the isolated installation
and both archives. CI repeats these checks on each supported test interpreter.

```bash
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
release="$(mktemp -d)"
python -m pip install build twine
python -m build --outdir "$release/dist"
python -m twine check --strict "$release"/dist/*
python -m venv "$release/base"
py="$release/base/bin/python"
"$py" -m pip install --no-index --no-deps "$release"/dist/*.whl
"$py" -I tools/check_package.py --dist "$release/dist"
"$py" -m pip check
sha256sum "$release"/dist/*
```

The wheel must import offline in an empty environment. The checker reads
each recipe and verifies the packaged walking and avoidance checkpoints
and training records against their manifest. It also compares all Lab
source and asset bytes in the two distributions. Keep training outputs,
generated critics, virtual environments and logs out of both archives.

## Exercise the installed CPU training tools

Continue from the same shell. These tests run the installed wheel with
the local checkout excluded from Python's import path.

```bash
python -m venv "$release/cpu"
py="$release/cpu/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.11.0+cpu torchvision==0.26.0+cpu
wheel=("$release"/dist/*.whl)
"$py" -m pip install "${wheel[0]}[safety,ppo,distillation,export,test]"
"$py" -m pip check
"$release/cpu/bin/ruff" check spark_lab tests tools
"$release/cpu/bin/ruff" format --check spark_lab tests tools
"$py" -I -m spark_lab.locomotion.unitree_g1.train_safety_value --help
"$py" -I -m pytest -q -ra tests/test_spark_lab.py tests/test_avoidance_evaluation.py \
  tests/test_g1_contact_value.py tests/test_g1_safety_value.py
```

## Verify compatibility with SPARK

1. Follow the [sibling checkout setup](../README.md#using-spark-simulation).
   Run `python -m pip check` and `python -m pytest -q -ra tests` in that
   environment. Record all skips. Require `tests/test_pretrained_locomotion.py`
   to run and match the SPARK ONNX and deployment configuration digests.
2. Exercise the [safety value tutorial](tutorials/g1_safety_values.md).
   Check that validation episodes remain held out and that the deployed
   NumPy monitor agrees with the fitted PyTorch model. Record the fitted
   model digest, policy identities, specification names and evaluation
   coverage, including outputs with no violations.
3. Verify the relevant simulator paths separately for claims about
   [mjlab](tutorials/g1_mimic.md) or
   [Isaac](../spark_lab/locomotion/unitree_g1/TRAINING.md). Report checks
   that could not run on the release host. A CPU unit test cannot establish
   stability, robustness or safety of a policy.

## Verify NVIDIA training and export

In the [Isaac training environment](../spark_lab/locomotion/unitree_g1/TRAINING.md),
check driver discovery and launch a computation on the selected GPU.

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv
python -m spark_lab.locomotion.unitree_g1.train --preflight-only --device cuda:0
```

The preflight checks the matrix product on the requested device. Verify the
camera separately with the [standing pilot](tutorials/g1_standing.md) in its
mjlab environment. Interrupt after the first update, resume, and compare the
ONNX export to its recorded inputs. In SPARK's Isaac environment, run the
depth check in the SPARK release checklist with that export. Report these
compatibility tests separately from task scores.

Review the [bundled model provenance](../spark_lab/locomotion/unitree_g1/pretrained/README.md)
and the scope of any accompanying figures or data before distribution.
These checks create local artifacts only.
