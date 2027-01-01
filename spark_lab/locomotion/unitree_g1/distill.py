"""Distill SPARK-trained standing and walking teachers into one deployed actor."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standing-run", type=Path, required=True)
    parser.add_argument("--walking-run", type=Path, required=True)
    parser.add_argument("--standing-rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--walking-rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=83051)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    from spark_lab.locomotion.unitree_g1.training.distillation import distill_standing_and_walking

    result = distill_standing_and_walking(**vars(args))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
