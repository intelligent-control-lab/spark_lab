"""Export a SPARK locomotion checkpoint to ONNX without starting Isaac."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from spark_lab.locomotion.unitree_g1.training.runner import export_checkpoint

    print(json.dumps(export_checkpoint(args.checkpoint, args.output)), flush=True)


if __name__ == "__main__":
    main()
