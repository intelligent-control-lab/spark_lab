"""The G1 monitor predicts post-action contact from causal features."""

from hashlib import sha256
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spark_lab.locomotion.unitree_g1 import train_contact_value as train


def test_geometric_horizon_respects_short_episodes_and_cap():
    remaining = torch.tensor([1, 2, 3, 100, 100])
    quantiles = torch.tensor([0.999, 0.51, 0.99, 0.5, 0.999])
    chosen = train._horizons(remaining, quantiles)
    for n, limit, p in zip(chosen.tolist(), remaining.tolist(), quantiles.tolist(), strict=True):
        normalizer = 1 - train.LAMBDA ** min(limit, train.MAX_HORIZON)
        assert (1 - train.LAMBDA ** (n - 1)) / normalizer <= p
        assert p < (1 - train.LAMBDA**n) / normalizer


def test_bootstrap_and_absorption_keep_physical_episode_boundaries():
    # The third action makes forbidden contact, and the fourth starts a new episode.
    x = torch.tensor([[-0.5], [0.5], [0.7], [2.5], [0.3]])
    targets = (torch.nn.Identity(), lambda a: a + 0.3)
    count = torch.tensor([0, 0, 0, 1, 1, 1])
    observed = train._targets(
        targets,
        x,
        count,
        start=torch.tensor([0, 0, 0, 0, 1, 2, 3]),
        end=torch.tensor([3, 3, 3, 3, 3, 3, 5]),
        horizon=torch.tensor([1, 2, 3, 1, 1, 1, 2]),
        survival_draw=torch.tensor([0, 0, 0, 0.99, 0, 0, 0]),
    )
    # x[3] must never raise the last target of episode one. x[5] is absent.
    torch.testing.assert_close(observed, torch.tensor([0.5, 0.7, 1, -1, 0.7, 1, -1]))


@pytest.mark.parametrize(
    "key,invalid",
    [
        ("x", np.full((4, 2), np.nan, np.float32)),
        ("signal", np.array([1, 0, 1, 1], np.float32)),
        ("lengths", np.array([0, 4], np.int64)),
        ("lengths", np.array([2, 3], np.int64)),
    ],
)
def test_reject_invalid_traces(tmp_path, key, invalid):
    training = dict(
        x=np.eye(4, dtype=np.float32),
        signal=np.ones(4, dtype=np.float32),
        lengths=np.array([2, 2], np.int64),
    )
    training[key] = invalid
    path = tmp_path / "train.npz"
    np.savez(path, **training)
    with pytest.raises(ValueError):
        train.load_training(path)


def test_reproducibility_and_numpy_inference(tmp_path):
    # Each episode has one measured transition and no available next state.
    train_file = tmp_path / "train.npz"
    np.savez(
        train_file,
        x=np.array([[-1], [1]], dtype=np.float32),
        signal=np.array([-1, 1], dtype=np.float32),
        lengths=np.array([1, 1], dtype=np.int64),
    )
    files = [tmp_path / name for name in ("a.npz", "b.npz")]
    threads = torch.get_num_threads()
    rng = torch.random.get_rng_state()
    try:
        for path in files:
            train.main(["--data", str(train_file), "--output", str(path), "--steps", "100"])
    finally:
        torch.set_num_threads(threads)
    assert files[0].read_bytes() == files[1].read_bytes()
    assert torch.equal(rng, torch.random.get_rng_state())
    with np.load(files[0], allow_pickle=False) as net:
        assert len(net.files) == 12
        for i in [1, 2]:
            x = np.array([[-1], [1]], dtype=np.float32)
            for j in range(3):
                x = x @ net[f"w{i}_{j}"].T + net[f"b{i}_{j}"]
                if j < 2:
                    x = np.maximum(0, x)
            assert x.shape == (2, 1)
            assert x[0, 0] < 0 < x[1, 0]


def test_cli_fit_record_binds_raw_archive_and_network(tmp_path):
    features = tmp_path / "training.npz"
    output = tmp_path / "model.npz"
    np.savez(
        features,
        x=np.eye(2, dtype=np.float32),
        signal=np.array([-1, 1], dtype=np.float32),
        lengths=np.array([2], dtype=np.int64),
    )
    args = [
        "--data",
        str(features),
        "--output",
        str(output),
        "--steps",
        "2",
        "--seed",
        "13",
        "--batch-size",
        "4",
    ]
    threads = torch.get_num_threads()
    try:
        train.main(args)
    finally:
        torch.set_num_threads(threads)
    record = tmp_path / "model.json"
    assert json.loads(record.read_bytes()) == {
        "schema": "spark.g1.contact_fit.v1",
        "data_sha256": sha256(features.read_bytes()).hexdigest(),
        "model_sha256": sha256(output.read_bytes()).hexdigest(),
        "seed": 13,
        "steps": 2,
        "batch_size": 4,
        "lambda_param": 0.95,
        "survival": 0.975,
        "max_horizon": 25,
    }
    output.unlink()
    with pytest.raises(SystemExit):
        train.main(args)
    assert not output.exists()
