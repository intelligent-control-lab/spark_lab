"""Fit a passive G1 contact monitor from a training-only archive of complete traces.

Each row of x contains pre-action measurements. Its signed signal is +1 for a
forbidden contact during the ensuing control interval and -1 otherwise. Split
by trajectory before building this archive. No evaluation data are loaded here.

Use the minimum of the two exported ReLU critics as a warning indicator.
The stochastic absorption and bootstrap make this a learned value estimate,
with no probability interpretation or fixed time-to-contact guarantee.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from spark_lab.artifacts import file_sha256
from spark_lab.locomotion.unitree_g1.training.reachability import (
    LAMBDA,
    MAX_HORIZON,
    SURVIVAL,
    critic as _critic,
    fit_critics,
    horizons as _horizons,
    targets_for as _targets,
)


def load_training(path):
    with np.load(path, allow_pickle=False) as archive:
        x, signal, lengths = (archive[k] for k in ("x", "signal", "lengths"))
    if (
        x.ndim != 2
        or min(x.shape) < 1
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or signal.shape != (len(x),)
        or signal.dtype != np.float32
        or not np.isin(signal, [-1, 1]).all()
        or lengths.ndim != 1
        or lengths.dtype != np.int64
        or (lengths < 1).any()
        or sum(lengths.tolist()) != len(x)
    ):
        raise ValueError(
            "Expected finite float32 features, signed labels and exact episode lengths"
        )
    end = np.repeat(lengths.cumsum(), lengths)
    return torch.from_numpy(x), torch.from_numpy(signal), torch.from_numpy(end)


def fit(path, *, steps=4000, batch_size=512, seed=20261230):
    """Train two CPU critics with sampled n-step lambda reachability targets."""
    x, signal, ends = load_training(path)

    def draw(size):
        start = torch.randint(len(x), (size,))
        return start, ends[start], None, None

    return fit_critics(x, signal, draw, steps=steps, batch_size=batch_size, seed=seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Training NPZ with x, signal, lengths"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New critic NPZ and adjacent JSON fit record"
    )
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args(argv)
    record = args.output.with_suffix(".json")
    if record == args.output or args.output.exists() or record.exists():
        parser.error("Choose unused paths for the critic NPZ and adjacent JSON fit record")
    data_sha256 = file_sha256(args.data)
    torch.set_num_threads(1)
    weights = fit(args.data, steps=args.steps, batch_size=args.batch_size, seed=args.seed)
    if data_sha256 != file_sha256(args.data):
        raise ValueError("Training archive changed during fitting")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez(stream, **weights)
    provenance = dict(
        schema="spark.g1.contact_fit.v1",
        data_sha256=data_sha256,
        model_sha256=file_sha256(args.output),
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        lambda_param=LAMBDA,
        survival=SURVIVAL,
        max_horizon=MAX_HORIZON,
    )
    with record.open("x", encoding="utf8") as stream:
        json.dump(provenance, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
