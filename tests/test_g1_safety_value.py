"""Deployment identity, independent safety heads and replay-safe exports."""

from hashlib import sha256
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from spark_lab.locomotion.unitree_g1 import train_safety_value as train
from spark_lab.locomotion.unitree_g1.training.reachability import targets_for


def _data():
    observed = np.array(
        [[-1, 1, 0], [0, -1, 0], [1, 0, 0], [1, 0, -1], [-1, 0, -1], [1, 1, 0]],
        dtype=np.float32,
    )
    return dict(
        x=np.arange(12, dtype=np.float32).reshape(-1, 2),
        valid=observed != 0,
        signal=observed,
        lengths=np.array([3, 1, 2], np.int64),
        policy=np.array([1, 0, 1], np.int64),
        policies=np.array(["d" * 64, "a" * 64]),
        heads=np.array(["contact", "stability", "limits"]),
    )


def _write(folder, data, *, records=False, **metadata):
    source = folder / "train.npz"
    np.savez(source, **data)
    info = dict(
        split="train", data_sha256=sha256(source.read_bytes()).hexdigest(), contract_sha256="c" * 64
    )
    if records:
        info["records"] = []
        i = 0
        for p, n in zip(data["policy"], data["lengths"], strict=True):
            obs = np.ascontiguousarray(data["x"][i : i + n], dtype="<f4")
            info["records"].append(
                dict(
                    split="train",
                    deployment=data["policies"][p],
                    observations=sha256(obs).hexdigest(),
                )
            )
            i += n
    info.update(metadata)
    source.with_suffix(".json").write_text(json.dumps(info))
    return source


def test_sampler_tracks_per_policy_support_masks_and_horizons(tmp_path):
    data = train.load_training(_write(tmp_path, _data(), records=True))
    sampler = train.EpisodeSampler(data)
    assert sampler.counts.tolist() == [[1, 0, 1], [4, 3, 1]]
    assert sampler.positives.tolist() == [[1, 0, 0], [2, 2, 0]]
    assert sampler.episodes.tolist() == [[1, 0, 1], [2, 2, 1]]
    assert sampler.ends.tolist() == [
        [1, 2, 0],
        [1, 2, 1],
        [3, 2, 2],
        [4, 3, 4],
        [6, 4, 5],
        [6, 6, 5],
    ]
    starts, ends, heads, policies = sampler(50)
    assert (starts < ends).all()
    assert data.valid[starts.numpy(), heads.numpy()].all()
    actual = np.repeat(data.policy, data.lengths)[starts.numpy()]
    np.testing.assert_array_equal(actual, policies.numpy())
    # Each minibatch contains both deployments and exactly the supported pairs.
    assert torch.bincount(3 * policies + heads).tolist() == [10, 0, 10, 10, 10, 10]


def test_bootstrap_uses_the_selected_policy_and_head_only():
    x = torch.tensor([[0.0], [0.25], [10.0], [0.5]])
    context = torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1], [1, 0]], dtype=torch.float32)

    def critic(u):
        return u[:, 0:1] + u[:, 1:]

    contacts = torch.tensor([[0, 0], [0, 0], [0, 1], [1, 1], [1, 1]])
    values = targets_for(
        (critic, lambda u: critic(u) + 3),
        x,
        contacts,
        start=torch.tensor([0, 0, 0, 0, 0]),
        end=torch.tensor([2, 2, 1, 2, 2]),
        horizon=torch.tensor([1, 1, 1, 2, 2]),
        survival_draw=torch.zeros(5),
        head=torch.tensor([0, 0, 0, 1, 0]),
        context=context,
    )
    # The high value at x[2] lies beyond the observed interval.
    torch.testing.assert_close(values, torch.tensor([0.25, 1.25, -1, 1, -1]))


def test_unknown_span_equals_an_explicit_episode_boundary(tmp_path):
    data = _data()
    data["valid"][1] = False
    data["signal"][~data["valid"]] = np.nan
    data["x"][1] = 9000
    masked, _ = train.fit(_write(tmp_path, data), steps=25, batch_size=32)
    # Removing the gap and splitting the recording gives identical training.
    # This also tests the successor penalty, which must not cross the gap.
    for key in ("valid", "signal", "x"):
        data[key] = np.delete(data[key], 1, axis=0)
    data["signal"][~data["valid"]] = 1
    data["lengths"] = np.array([1, 1, 1, 2], np.int64)
    data["policy"] = np.array([1, 1, 0, 1], np.int64)
    separate, _ = train.fit(_write(tmp_path, data), steps=25, batch_size=32)
    for key in masked:
        np.testing.assert_array_equal(masked[key], separate[key])


def test_deterministic_conditioned_fit_and_numpy_inference(tmp_path):
    # Identical observations with opposite safety labels for each controller.
    data = _data()
    data.update(
        x=np.zeros((2, 2), np.float32),
        lengths=np.ones(2, np.int64),
        policy=np.array([1, 0], np.int64),
        signal=np.array([[-1, 1, 0], [1, -1, 0]], np.float32),
        valid=np.array([[True, True, False], [True, True, False]]),
    )
    source = _write(tmp_path, data, records=True)
    files = [tmp_path / name for name in ("a.npz", "b.npz")]
    args = ["--data", str(source), "--steps", "180", "--batch-size", "64", "--output"]
    threads, rng = torch.get_num_threads(), torch.random.get_rng_state()
    for f in files:
        train.main([*args, str(f)])
    assert torch.get_num_threads() == threads and torch.equal(rng, torch.random.get_rng_state())
    assert files[0].read_bytes() == files[1].read_bytes()
    meta = json.loads(files[0].with_suffix(".json").read_text())
    assert meta == json.loads(files[1].with_suffix(".json").read_text())
    assert meta["schema"] == "spark.g1.safety_fit.v1"
    assert meta["input_size"] == 2
    assert meta["policies"] == data["policies"].tolist()
    assert meta["heads"] == data["heads"].tolist()
    assert meta["counts"] == meta["episodes"] == [[1, 1, 0], [1, 1, 0]]
    assert meta["positives"] == [[1, 0, 0], [0, 1, 0]]
    assert meta["data_sha256"] == sha256(source.read_bytes()).hexdigest()
    assert meta["manifest_sha256"] == sha256(source.with_suffix(".json").read_bytes()).hexdigest()
    assert meta["contract_sha256"] == "c" * 64
    assert meta["model_sha256"] == sha256(files[0].read_bytes()).hexdigest()
    estimates = []
    with np.load(files[0], allow_pickle=False) as net:
        assert len(net.files) == 12
        assert all(np.isfinite(v).all() and v.dtype == np.float32 for v in net.values())
        for i in (1, 2):
            x = np.column_stack([data["x"], np.eye(2, dtype=np.float32)[data["policy"]]])
            for j in range(3):
                x = x @ net[f"w{i}_{j}"].T + net[f"b{i}_{j}"]
                if j < 2:
                    x = np.maximum(x, 0)
            estimates.append(x)
    # The never-observed third head is intentionally unsupported.
    assert np.minimum(*estimates).shape == (2, 3)
    np.testing.assert_array_equal(np.sign(np.minimum(*estimates)[:, :2]), data["signal"][:, :2])
    files[0].unlink()
    with pytest.raises(SystemExit):
        train.main([*args, str(files[0])])
    assert not files[0].exists()


@pytest.mark.parametrize(
    "bad",
    [
        dict(signal=np.ones((6, 3))),
        dict(signal=np.zeros((6, 3), np.float32)),
        dict(valid=np.zeros((6, 3), bool)),
        dict(valid=np.ones((6, 3), np.uint8)),
        dict(valid=np.ones((5, 3), bool)),
        dict(x=np.full((6, 2), np.inf, np.float32)),
        dict(lengths=np.array([1, 2, 2])),
        dict(lengths=np.array([3, 0, 3])),
        dict(policy=np.array([1, 0])),
        dict(policy=np.array([1, 2, 1])),
        dict(policy=np.array([1, -1, 0])),
        dict(policy=np.array([1, 0, 0], np.int32)),
        dict(policies=np.array(["d" * 64] * 2)),
        dict(policies=np.array(["first", "second"])),
        dict(heads=np.array(["a", "a", "b"])),
        dict(heads=np.array(["a", "", "b"])),
        dict(test_labels=np.ones(5)),
    ],
)
def test_reject_bad_archive(tmp_path, bad):
    with pytest.raises(ValueError):
        train.load_training(_write(tmp_path, dict(_data(), **bad)))


@pytest.mark.parametrize(
    "change",
    [
        dict(split="holdout"),
        dict(data_sha256="0" * 64),
        dict(contract_sha256="wrong"),
        dict(heads=["limits", "contact", "stability"]),
        dict(policies=["a" * 64, "d" * 64]),
    ],
)
def test_reject_mismatched_manifest(tmp_path, change):
    with pytest.raises(ValueError):
        train.load_training(_write(tmp_path, _data(), **change))


@pytest.mark.parametrize(
    "key,value",
    [
        ("split", "validation"),
        ("observations", "0" * 64),
        ("deployment", "a" * 64),
    ],
)
def test_reject_mixed_episode(tmp_path, key, value):
    path = _write(tmp_path, _data(), records=True)
    sidecar = path.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    meta["records"][1][key] = value
    sidecar.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="episode 1"):
        train.load_training(path)


def test_verify_sealed_spark_contract_before_fitting(tmp_path):
    def digest(value):
        return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

    data = _data()
    path = _write(tmp_path, data, records=True)
    sidecar = path.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    contract = dict(features={"input_size": data["x"].shape[1]}, heads=data["heads"].tolist())
    for record in meta["records"]:
        record["reset"] = [-1, 1, 0]
    meta.update(
        schema="spark.g1.safety_examples.v1",
        contract=contract,
        contract_sha256=digest(contract),
        policies=data["policies"].tolist(),
        heads=data["heads"].tolist(),
    )

    def seal():
        sidecar.write_text(json.dumps(dict(meta, sha256=digest(meta))))

    seal()
    assert train.load_training(path).contract_sha256 == digest(contract)
    first, info = train.fit(path, steps=2, batch_size=8)
    assert info["manifest_sha256"] == sha256(sidecar.read_bytes()).hexdigest()
    # The manifest identity covers exact bytes, including whitespace. The
    # model depends only on the observations, signed labels and grouping.
    sidecar.write_bytes(sidecar.read_bytes() + b"\n")
    second, revised = train.fit(path, steps=2, batch_size=8)
    assert revised["manifest_sha256"] != info["manifest_sha256"]
    assert revised == dict(info, manifest_sha256=sha256(sidecar.read_bytes()).hexdigest())
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    modified = json.loads(sidecar.read_text())
    modified["records"][0]["seed"] = 7
    sidecar.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="manifest digest"):
        train.load_training(path)
    for bad in ([], [-1, 2, 0], [-1, True, 0], [-1, 1.0, 0]):
        meta["records"][1]["reset"] = bad
        seal()
        with pytest.raises(ValueError, match="reset measurements in episode 1"):
            train.load_training(path)
    meta["records"][1]["reset"] = [-1, 1, 0]
    # Even a freshly sealed record must bind the actual input and output layout.
    contract["features"]["input_size"] += 1
    meta["contract_sha256"] = digest(contract)
    seal()
    with pytest.raises(ValueError, match="contract"):
        train.load_training(path)
    contract["features"]["input_size"] -= 1
    contract["heads"].reverse()
    meta["contract_sha256"] = digest(contract)
    seal()
    with pytest.raises(ValueError, match="contract"):
        train.load_training(path)
    contract["heads"].reverse()
    meta["contract_sha256"] = digest(contract)
    data["signal"][~data["valid"]] = 1
    np.savez(path, **data)
    meta["data_sha256"] = sha256(path.read_bytes()).hexdigest()
    seal()
    with pytest.raises(ValueError, match="SPARK mask"):
        train.load_training(path)


def test_export_stays_float32_and_training_preserves_caller_state(tmp_path):
    path = _write(tmp_path, _data())
    dtype = torch.get_default_dtype()
    state = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    try:
        torch.set_default_dtype(torch.float64)
        weights, _ = train.fit(path, steps=3, batch_size=8)
        assert all(w.dtype == np.float32 for w in weights.values())
        assert torch.get_default_dtype() == torch.float64
        assert torch.equal(state, torch.random.get_rng_state())
        assert torch.get_num_threads() == threads
    finally:
        torch.set_default_dtype(dtype)


def test_insufficient_training_or_changed_data_cannot_publish(tmp_path, monkeypatch):
    path = _write(tmp_path, _data(), records=True)
    with pytest.raises(ValueError, match="Too few draws"):
        train.fit(path, steps=1, batch_size=1)

    def change_metadata(*args, **kwargs):
        path.with_suffix(".json").write_text("{}")
        return {}

    monkeypatch.setattr(train, "fit_critics", change_metadata)
    output = tmp_path / "unsafe.npz"
    with pytest.raises(ValueError, match="changed"):
        train.main(["--data", str(path), "--output", str(output)])
    assert not output.exists() and not output.with_suffix(".json").exists()
