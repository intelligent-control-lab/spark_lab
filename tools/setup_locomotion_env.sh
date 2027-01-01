#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
isaac_python="${1:-python}"
training_python="$repo_root/.venv-locomotion/bin/python"

check_isaac_environment() {
    "$1" -IB - "$2" <<'PYTHON'
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

if sys.argv[1] == "base" and sys.prefix != sys.base_prefix:
    raise SystemExit(
        "A nested venv cannot inherit packages installed in an Isaac uv/venv environment. "
        "Use the Conda or system interpreter, or activate a dedicated Isaac venv and run "
        "python -m pip install -e '.[g1,ppo,distillation,export]' from the Lab root."
    )
for package in ("isaaclab", "isaacsim", "spark_pipeline", "spark_agent"):
    if find_spec(package) is None:
        raise SystemExit(f"Missing {package} in {sys.executable}. Check the SPARK Isaac installation.")
try:
    runtime = version("spark_pipeline")
except PackageNotFoundError:
    runtime = "uninstalled"
if runtime != "3.0.0":
    raise SystemExit(
        f"Found spark_pipeline {runtime} in {sys.executable}. "
        "Install the SPARK 3.0.0 Isaac profile before setting up Lab."
    )
PYTHON
}

check_isaac_environment "$isaac_python" base
"$isaac_python" -m venv --system-site-packages "$repo_root/.venv-locomotion"
# Check the child's actual import paths before resolving any training extras.
check_isaac_environment "$training_python" overlay
"$training_python" -m pip install \
    -e "$repo_root[g1,ppo,distillation,export]"
echo "Training Python: $training_python"
