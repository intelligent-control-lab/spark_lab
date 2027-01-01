"""Run a bounded PPO pilot for the standing G1 with independent mjlab worlds."""

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import resource
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch

from spark_lab.artifacts import file_sha256
from spark_lab.export import export_actor
from spark_pipeline.autonomy.unitree_g1_motion.standing_batch import MODES, specification
from spark_pipeline.autonomy.unitree_g1_motion.study import runtime_identity
from spark_policy.control.whole_body.unitree_g1 import standing_residual as residual

from .training.standing import Agent, StandingEnv, collect, optimize


def _canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"


def _publish(path, data):
    """Write an immutable, self-contained record. Reject conflicting resumes."""
    text = _canonical(data)
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"Existing artifact differs at {path}")
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _runtime():
    import spark_lab

    source = Path(spark_lab.__file__).resolve().parent
    return dict(
        spark=runtime_identity(),
        lab={str(p.relative_to(source)): file_sha256(p) for p in sorted(source.rglob("*.py"))},
        versions={
            name: metadata.version(name)
            for name in ("torch", "mjlab", "mujoco-warp", "warp-lang", "onnx")
        },
    )


def _seed_block(cfg, update):
    # Reserve disjoint seeds even if every world terminates on every step.
    begin = cfg["seed"] + update * (cfg["horizon"] + 1) * cfg["worlds"]
    return list(range(begin, begin + cfg["worlds"]))


def _rng(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def _checkpoint(path, agent, optimizer, generator, signature, index):
    torch.save(
        dict(
            signature=signature,
            next_update=index + 1,
            model=agent.state_dict(),
            optimizer=optimizer.state_dict(),
            sampling=generator.get_state(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if generator.device.type == "cuda" else [],
        ),
        path,
    )


def _restore(path, agent, optimizer, generator, signature, index):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["signature"] != signature or data["next_update"] != index + 1:
        raise ValueError("Checkpoint does not correspond to the requested study")
    agent.load_state_dict(data["model"], strict=True)
    optimizer.load_state_dict(data["optimizer"])
    generator.set_state(data["sampling"])
    torch.set_rng_state(data["torch_rng"])
    if data["cuda_rng"]:
        torch.cuda.set_rng_state_all(data["cuda_rng"])


@torch.no_grad()
def _export(out, model, batch, plan, index, result):
    spec = plan["specification"]
    device = batch["obs"].device
    indices = (
        torch.linspace(0, len(batch["obs"]) - 1, min(96, len(batch["obs"])), device=device)
        .round()
        .long()
    )
    sample = batch["obs"].index_select(0, indices).clone()
    nominal = batch["nominal"].index_select(0, indices).clone()
    raw = model.actor(sample)
    target = residual.correction(nominal, raw)[0]
    restored = Agent(spec).to(device)
    opt = torch.optim.Adam(restored.parameters(), lr=plan["config"]["lr"])
    generator = _rng(device, 0)
    _restore(out / "checkpoint.pt", restored, opt, generator, result["signature"], index)
    if not torch.equal(raw, restored.actor(sample)):
        raise RuntimeError("Checkpoint reload changed deterministic actions")
    export = out / "export"
    export.mkdir()
    training = dict(
        update=index + 1,
        checkpoint_sha256=file_sha256(out / "checkpoint.pt"),
        seed=plan["config"]["seed"],
        run_sha256=result["signature"],
        scope="simulation smoke",
    )
    _publish(export / "deploy.yaml", dict(**spec, training=training))
    np.savez_compressed(
        export / "samples.npz",
        actor=sample.cpu().numpy(),
        nominal=nominal.cpu().numpy(),
        raw=raw.cpu().numpy(),
        target=target.cpu().numpy(),
    )
    return export_actor(restored, sample, export, export / "deploy.yaml")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _complete(directory, signature, index):
    report = directory / "report.json"
    seal = directory / "report.sha256"
    if file_sha256(report) != seal.read_text().strip():
        raise ValueError("Rollout report digest mismatch")
    row = json.loads(report.read_text())
    if row["signature"] != signature or row["update"] != index + 1:
        raise ValueError("Run signature or update number changed")
    files = {
        str(p.relative_to(directory)): file_sha256(p)
        for p in directory.rglob("*")
        if p.is_file() and p not in (report, seal)
    }
    if not files or files != row["checksums"]:
        raise ValueError("Checkpoint, rollout or export digest mismatch")
    return row


def _learn(out, plan, index, env, model, optimizer, generator, signature, init_time):
    cfg = plan["config"]
    device = env.device
    n = cfg["worlds"] * cfg["horizon"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    begin = perf_counter()
    batch, stats = collect(env, model, generator)
    _sync(device)
    rollout_s = perf_counter() - begin
    start = perf_counter()
    learning = optimize(
        model, optimizer, batch, generator, epochs=cfg["epochs"], minibatch=cfg["minibatch"]
    )
    _sync(device)
    optimize_s = perf_counter() - start
    _checkpoint(out / "checkpoint.pt", model, optimizer, generator, signature, index)
    host = {k: v.cpu().numpy() for k, v in stats.items()}
    if (
        sum(ep["end_tick"] for ep in env.episodes) != n * env.batch.plant.control_decimation
        or not (host["terminated"][-1] | host["truncated"][-1]).all()
    ):
        raise RuntimeError("Incomplete training episode ledger")
    np.savez_compressed(out / "evidence.npz", **host)
    _publish(out / "episodes.json", env.episodes)
    plant = env.batch.plant
    episode_rows = sum(1 for ep in env.episodes if ep["input"]["enabled"])
    result = dict(
        signature=signature,
        update=index + 1,
        rollout_s=rollout_s,
        initialization_s=init_time,
        optimize_s=optimize_s,
        worlds=cfg["worlds"],
        control_transitions=n,
        transitions_per_s=n / rollout_s,
        physics_substeps_per_s=n * plant.control_decimation / rollout_s,
        control_period=plant.control_period,
        physics_dt=plant.physics_dt,
        reset_z_offset_m=float(env.batch.reset_z_offset_m),
        host_tolerance=float(plant.model.opt.tolerance),
        warp_tolerance=float(plant.sim.wp_model.opt.tolerance.numpy().reshape(-1)[0]),
        capacity=plant.capacity(),
        episodes=len(env.episodes),
        threat_episodes=episode_rows,
        quiet_episodes=len(env.episodes) - episode_rows,
        total_launches=int(host["launches"].sum()),
        terminated=int(host["terminated"].sum()),
        truncated=int(host["truncated"].sum()),
        contact_columns=["legal sole", "forbidden ground", "self", "projectile"],
        point_samples=host["contacts"].sum((0, 1, 2)).tolist(),
        position_limited=int(host["limited"].sum()),
        reward_mean=float(host["reward"].mean()),
        optimizer=learning,
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device)
        if device.type == "cuda"
        else None,
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    result["export"] = _export(out, model, batch, plan, index, result)
    result["reload_identical"] = True
    result["checksums"] = {
        str(p.relative_to(out)): file_sha256(p) for p in out.rglob("*") if p.is_file()
    }
    _publish(out / "report.json", result)
    (out / "report.sha256").write_text(file_sha256(out / "report.json") + "\n")
    return result


def train(output, config, *, stop_after=None):
    """Resume at a sealed rollout boundary. A new iteration always starts fresh worlds."""
    cfg = dict(config)
    output = Path(output)
    for key in ("worlds", "horizon", "epochs", "minibatch", "updates"):
        if type(cfg[key]) != int or cfg[key] < 1:
            raise ValueError(f"Choose a positive {key}")
    if cfg["worlds"] * cfg["horizon"] < 2 or cfg["horizon"] > 325:
        raise ValueError("Need at least two transitions and a horizon within 325 decisions")
    if type(cfg["seed"]) != int or cfg["seed"] < 0 or not np.isfinite(cfg["lr"]) or cfg["lr"] <= 0:
        raise ValueError("Expected nonnegative seed and positive learning rate")
    if type(cfg["quiet"]) != int or not 0 <= cfg["quiet"] <= cfg["worlds"]:
        raise ValueError("Quiet world count is outside the batch")
    if stop_after is not None and (type(stop_after) != int or stop_after < 1):
        raise ValueError("Choose a positive number of updates before stopping")
    device = torch.device(cfg["device"])
    if device.type not in ("cpu", "cuda") or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Choose cpu or available cuda device")
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.allow_tf32 = False
    plan = dict(
        config=cfg,
        runtime=_runtime(),
        specification=specification(cfg["mode"]),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        initial_seeds=[_seed_block(cfg, i) for i in range(cfg["updates"])],
        resume="Reload model, Adam and generator at a completed rollout. Next rollout starts a fresh, disjoint seed block.",
    )
    signature = hashlib.sha256(_canonical(plan).encode()).hexdigest()
    output.mkdir(exist_ok=True, parents=True)
    if not (output / "plan.json").exists() and any(output.iterdir()):
        raise ValueError("Cannot resume a nonempty directory without its original plan")
    _publish(output / "plan.json", plan)
    model = Agent(plan["specification"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    generator = _rng(device, cfg["seed"])
    enabled = [i < cfg["worlds"] - cfg["quiet"] for i in range(cfg["worlds"])]
    env = None
    reports = []
    try:
        for index, seeds in enumerate(plan["initial_seeds"]):
            if stop_after is not None and index >= stop_after:
                break
            folder = output / f"update-{index + 1:04d}"
            if folder.exists():
                reports.append(_complete(folder, signature, index))
                _restore(folder / "checkpoint.pt", model, optimizer, generator, signature, index)
                print("verified", folder, flush=True)
                continue
            if any(p.name > folder.name for p in output.glob("update-*")):
                raise ValueError("Missing earlier rollout")
            pending = Path(mkdtemp(prefix=f".pending-{index + 1}-", dir=output))
            start = perf_counter()
            if env is None:
                env = StandingEnv(
                    seeds, mode=cfg["mode"], device=device, enabled=enabled, horizon=cfg["horizon"]
                )
            else:
                env.reset(seeds, enabled=enabled)
            _sync(device)
            result = _learn(
                pending,
                plan,
                index,
                env,
                model,
                optimizer,
                generator,
                signature,
                perf_counter() - start,
            )
            os.rename(pending, folder)
            reports.append(_complete(folder, signature, index))
            print(
                "completed",
                folder,
                round(result["transitions_per_s"], 1),
                "transitions/s",
                "actor change",
                result["optimizer"]["actor_l2_update"],
                flush=True,
            )
    finally:
        if env is not None:
            env.close()
    if len(reports) == cfg["updates"]:
        _publish(
            output / "summary.json",
            dict(
                signature=signature,
                completed=len(reports),
                reports=[
                    file_sha256(output / f"update-{i + 1:04d}" / "report.json")
                    for i in range(len(reports))
                ],
            ),
        )
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=MODES, default="depth")
    parser.add_argument("--worlds", type=int, default=2)
    parser.add_argument("--quiet", type=int, default=1, help="Keep last N rows free of launches")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--horizon", type=int, default=325)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument(
        "--stop-after", type=int, help="Save and exit after this many complete updates"
    )
    args = vars(parser.parse_args(argv))
    root = args.pop("output")
    stop = args.pop("stop_after")
    if stop is not None and stop < 1:
        parser.error("--stop-after must be positive")
    train(root, args, stop_after=stop)


if __name__ == "__main__":
    main()
