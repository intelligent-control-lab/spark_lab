"""Fit policy-conditioned λ values for independent G1 safety specifications.

Give this trainer a training-only NPZ and its adjacent JSON manifest. It
does not read validation or replay archives. Each output corresponds to
one specification. A deployment's one-hot vector follows the state features.
See docs/tutorials/g1_safety_values.md for the inference and masking contract.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch

from spark_lab.artifacts import file_sha256
from spark_lab.locomotion.unitree_g1.training.reachability import (
    LAMBDA,
    MAX_HORIZON,
    SURVIVAL,
    fit_critics,
)


@dataclass(frozen=True)
class TrainingSet:
    x: np.ndarray
    signal: np.ndarray
    valid: np.ndarray
    lengths: np.ndarray
    policy: np.ndarray
    policies: list[str]
    heads: list[str]
    data_sha256: str
    manifest_sha256: str
    contract_sha256: str


def _digest(key):
    return isinstance(key, str) and re.fullmatch(r"[0-9a-f]{64}", key) is not None


def _json_digest(record):
    return sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _check_contract(meta, width, heads):
    """Check the full SPARK manifest when training on a sealed study."""
    if not any(k in meta for k in ("schema", "sha256", "contract")):
        return  # Standalone training archives can use just the contract digest.
    if meta.get("schema") != "spark.g1.safety_examples.v1":
        raise ValueError("Unknown safety training manifest schema")
    payload = {k: v for k, v in meta.items() if k != "sha256"}
    if meta.get("sha256") != _json_digest(payload):
        raise ValueError("Training manifest digest mismatch")
    contract = meta.get("contract")
    if (
        not isinstance(contract, dict)
        or _json_digest(contract) != meta["contract_sha256"]
        or contract.get("heads") != heads
        or not isinstance(contract.get("features"), dict)
        or contract["features"].get("input_size") != width
        or not {"policies", "heads", "records"} <= meta.keys()
    ):
        raise ValueError("Training archive does not match the study contract")


def _names(array, key):
    if array.ndim != 1 or not array.size or array.dtype.kind != "U":
        raise ValueError(f"Expected a nonempty Unicode vector for {key}")
    names = array.tolist()
    if len(names) != len(set(names)) or any(not s or s.strip() != s for s in names):
        raise ValueError(f"Expected distinct nonempty {key}")
    return names


def _check_records(data, records, *, sealed):
    if not isinstance(records, list) or len(records) != len(data.lengths):
        raise ValueError("Training records must align with episode lengths")
    start = 0
    for i, (row, length) in enumerate(zip(records, data.lengths, strict=True)):
        if not isinstance(row, dict) or row.get("split") != "train":
            raise ValueError(f"Non-training record in episode {i}")
        if row.get("deployment") != data.policies[data.policy[i]]:
            raise ValueError(f"Deployment mismatch in episode {i}")
        if sealed:
            reset = row.get("reset")
            if (
                not isinstance(reset, list)
                or len(reset) != len(data.heads)
                or any(type(s) is not int or s not in (-1, 0, 1) for s in reset)
            ):
                raise ValueError(f"Invalid signed reset measurements in episode {i}")
        end = start + int(length)
        obs = np.ascontiguousarray(data.x[start:end], dtype="<f4")
        if row.get("observations") != sha256(obs).hexdigest():
            raise ValueError(f"Observations mismatch in episode {i}")
        start = end


def load_training(path):
    """Check the split and array identities before constructing any targets."""
    path = Path(path)
    manifest = path.with_suffix(".json").read_bytes()
    meta = json.loads(manifest)
    if not isinstance(meta, dict) or meta.get("split") != "train":
        raise ValueError("Expected a training-only archive with split='train'")
    if not _digest(meta.get("contract_sha256")):
        raise ValueError("Missing or invalid training contract digest")
    if file_sha256(path) != meta.get("data_sha256"):
        raise ValueError("Training archive digest mismatch")

    keys = ("x", "signal", "valid", "lengths", "policy", "policies", "heads")
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(keys):
            raise ValueError(f"Expected exactly these training arrays: {keys}")
        x, signal, valid, lengths, policy, policies, heads = (archive[k] for k in keys)
    policies, heads = _names(policies, "policies"), _names(heads, "heads")
    if not all(map(_digest, policies)):
        raise ValueError("Each policy must be a deployment SHA-256 digest")
    if meta.get("policies", policies) != policies or meta.get("heads", heads) != heads:
        raise ValueError("Policy or head order differs from training metadata")
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected finite float32 features of shape [transitions, features]")
    _check_contract(meta, x.shape[1], heads)
    if (
        valid.shape != (len(x), len(heads))
        or valid.dtype != np.bool_
        or not valid.any()
        or signal.shape != valid.shape
        or signal.dtype != np.float32
        or not np.isin(signal[valid], [-1.0, 1.0]).all()
    ):
        raise ValueError("Expected aligned signed float32 labels and nonempty boolean validity")
    if (
        lengths.ndim != 1
        or lengths.dtype != np.int64
        or (lengths < 1).any()
        or sum(lengths.tolist()) != len(x)
        or policy.dtype != np.int64
        or policy.shape != lengths.shape
        or (policy < 0).any()
        or (policy >= len(policies)).any()
    ):
        raise ValueError("Expected exact positive episode lengths and one policy index per episode")
    # Sealed SPARK archives encode unknown labels as zero. Standalone archives
    # may choose their own masked sentinel. Neither enters a training target.
    sealed = "schema" in meta
    if sealed and not np.array_equal(valid, signal != 0):
        raise ValueError("SPARK mask differs from signed labels")
    signal[~valid] = 0
    data = TrainingSet(
        x,
        signal,
        valid,
        lengths,
        policy,
        policies,
        heads,
        meta["data_sha256"],
        sha256(manifest).hexdigest(),
        meta["contract_sha256"],
    )
    if "records" in meta:
        _check_records(data, meta["records"], sealed=sealed)
    return data


class EpisodeSampler:
    """Sample uniformly within each supported (deployment, specification) pair.

    Cycle through a random permutation of pairs. Their update counts differ
    by at most one, even if their episode lengths differ substantially.
    """

    def __init__(self, data):
        rows = np.repeat(data.policy, data.lengths)
        episode_ends = data.lengths.cumsum()
        episode_starts = episode_ends - data.lengths
        shape = (len(data.policies), len(data.heads))
        self.counts = np.zeros(shape, dtype=np.int64)
        self.positives = np.zeros_like(self.counts)
        self.episodes = np.zeros_like(self.counts)
        counts = np.add.reduceat(data.valid, episode_starts, axis=0)
        np.add.at(self.counts, data.policy, counts)
        np.add.at(self.episodes, data.policy, counts > 0)
        np.add.at(
            self.positives, data.policy, np.add.reduceat(data.signal > 0, episode_starts, axis=0)
        )

        # Exclusive stop for each start and head. A gap in one channel
        # must not truncate the future available to the other channels.
        ends = np.where(data.valid, len(rows), np.arange(len(rows))[:, None])
        np.minimum.accumulate(ends[::-1], axis=0, out=ends[::-1])
        np.minimum(ends, np.repeat(episode_ends, data.lengths)[:, None], out=ends)
        self.ends = torch.from_numpy(ends)

        policies = np.split(
            np.argsort(rows, kind="stable"), np.bincount(rows, minlength=shape[0]).cumsum()[:-1]
        )
        active = np.argwhere(self.counts)
        self.pairs = torch.from_numpy(active)
        self.sizes = torch.from_numpy(self.counts[self.counts > 0])
        self.offsets = self.sizes.cumsum(0) - self.sizes
        self.indices = torch.from_numpy(
            np.concatenate([policies[p][data.valid[policies[p], h]] for p, h in active])
        )
        self.order = None
        self.position = 0

    def __call__(self, size):
        if self.order is None:
            self.order = torch.randperm(len(self.pairs))
        group = self.order[(torch.arange(size) + self.position) % len(self.order)]
        self.position = (self.position + size) % len(self.order)
        within = (torch.rand(size, dtype=torch.float64) * self.sizes[group]).long()
        start = self.indices[self.offsets[group] + within]
        policy, head = self.pairs[group].unbind(1)
        return start, self.ends[start, head], head, policy


def fit(path, *, steps=4000, batch_size=512, seed=20261230):
    """Return NumPy weights and a JSON-compatible training support record."""
    if steps < 1 or batch_size < 1 or not 0 <= seed < 2**63:
        raise ValueError("Expected positive steps and batch size and a nonnegative int64 seed")
    path = Path(path)
    manifest = path.with_suffix(".json")
    data = load_training(path)
    sampler = EpisodeSampler(data)
    if steps * batch_size < len(sampler.pairs):
        raise ValueError("Too few draws to train every supported policy and head")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.device("cpu"):
            weights = fit_critics(
                torch.from_numpy(data.x),
                torch.from_numpy(data.signal),
                sampler,
                steps=steps,
                batch_size=batch_size,
                seed=seed,
                policy_count=len(data.policies),
            )
    finally:
        torch.set_num_threads(threads)
    if data.manifest_sha256 != file_sha256(manifest) or data.data_sha256 != file_sha256(path):
        raise ValueError("Training archive or manifest changed during fitting")
    return weights, dict(
        schema="spark.g1.safety_fit.v1",
        data_sha256=data.data_sha256,
        manifest_sha256=data.manifest_sha256,
        contract_sha256=data.contract_sha256,
        input_size=data.x.shape[1],
        policies=data.policies,
        heads=data.heads,
        counts=sampler.counts.tolist(),
        positives=sampler.positives.tolist(),
        episodes=sampler.episodes.tolist(),
        seed=seed,
        steps=steps,
        batch_size=batch_size,
        lambda_param=LAMBDA,
        max_horizon=MAX_HORIZON,
        survival=SURVIVAL,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Training NPZ with JSON sidecar")
    parser.add_argument(
        "--output", required=True, type=Path, help="Fresh critic NPZ and adjacent JSON"
    )
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args(argv)
    output = args.output
    record = output.with_suffix(".json")
    if output.suffix != ".npz" or output.exists() or record.exists():
        parser.error("Choose unused .npz and adjacent .json output paths")
    weights, meta = fit(args.data, steps=args.steps, batch_size=args.batch_size, seed=args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        checkpoint = Path(stage) / output.name
        np.savez(checkpoint, **weights)
        meta["model_sha256"] = file_sha256(checkpoint)
        sidecar = checkpoint.with_suffix(".json")
        sidecar.write_text(json.dumps(meta, sort_keys=True, indent=2, allow_nan=False) + "\n")
        # Publish each complete file exclusively and expose the manifest last.
        output.hardlink_to(checkpoint)
        try:
            record.hardlink_to(sidecar)
        except OSError:
            output.unlink()
            raise


if __name__ == "__main__":
    main()
