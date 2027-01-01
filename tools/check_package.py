"""Check an installed SPARK Lab wheel without SPARK, a simulator or PyTorch."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

import spark_lab
from spark_lab.locomotion.unitree_g1 import train_walking
from spark_lab.locomotion.unitree_g1.pretrained import load_checkpoint


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def check_installed():
    package = Path(train_walking.__file__).resolve().parent
    _require(spark_lab.__version__ == version("spark_lab"), "Installed version mismatch")
    source = Path(__file__).resolve().parents[1] / "spark_lab"
    _require(not package.is_relative_to(source), "Install a wheel outside the source tree")
    for launcher in ("terrain", "mimic", "standing", "recovery", "contact_value", "safety_value"):
        _require((package / f"train_{launcher}.py").is_file(), f"Missing {launcher} launcher")
    _require((package / "training/reachability.py").is_file(), "Missing critic trainer")
    for recipe in (
        "nominal",
        "nominal_native",
        "nominal_phase",
        "avoidance",
        "avoidance_refinement",
        "duck_train",
        "duck_eval",
    ):
        config = json.loads((package / "recipes" / f"{recipe}.json").read_text())
        _require(isinstance(config, dict) and config, f"Invalid {recipe} recipe")
    for actor in ("walking", "avoidance"):
        path = load_checkpoint(actor)
        _require(path.is_relative_to(package), f"External checkpoint for {actor}")
    print(f"Verified SPARK Lab {spark_lab.__version__} recipes and checkpoints in {package}")


def check_distributions(folder):
    """Compare the packaged training code and assets byte-for-byte across formats."""
    tag = f"spark_lab-{spark_lab.__version__}"
    (wheel,) = folder.glob(tag + "-*.whl")
    sdist = folder / f"{tag}.tar.gz"
    with ZipFile(wheel) as binary, open_tar(sdist, "r:gz") as source:
        root = tag + "/"
        for member in source.getmembers():
            _require(
                member.uid == member.gid == 0
                and member.uname in ("", "root")
                and member.gname in ("", "root"),
                f"Unexpected account metadata in sdist: {member.name}",
            )
        contents = {name.removeprefix(root) for name in source.getnames()}
        for required in (
            "LICENSE",
            "CHANGELOG.md",
            "docs/RELEASE.md",
            "docs/tutorials/g1_safety_values.md",
            "tests/test_g1_safety_value.py",
            "tools/check_package.py",
        ):
            _require(required in contents, f"Missing from sdist: {required}")
        for name in [*contents, *binary.namelist()]:
            _require(
                not any(
                    part in ("build", "runs", "outputs", "__pycache__") for part in name.split("/")
                ),
                f"Unexpected generated artifact: {name}",
            )
        packaged = {name for name in binary.namelist() if name.startswith("spark_lab/")}
        sources = {
            m.name.removeprefix(root)
            for m in source.getmembers()
            if m.isfile() and m.name.startswith(root + "spark_lab/")
        }
        _require(packaged == sources, f"Package data mismatch: {packaged ^ sources}")
        for name in sorted(packaged):
            with source.extractfile(root + name) as stream:
                _require(binary.read(name) == stream.read(), f"Different package bytes: {name}")
    print(f"Verified {len(packaged)} package files in {wheel.name} and {sdist.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dist", type=Path, help="Directory containing one wheel and source archive"
    )
    args = parser.parse_args()
    check_installed()
    if args.dist:
        check_distributions(args.dist)


if __name__ == "__main__":
    main()
