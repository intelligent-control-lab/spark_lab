"""Offline distillation of SPARK standing/walking teachers into one G1 actor.

Uses recorded SPARK observations and explicit command/clock augmentation. No
simulator, released actor, or legacy repository is loaded during distillation.
"""

import copy
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.modules import ActorCritic

from spark_policy.control.whole_body.unitree_g1.locomotion import LocomotionConfig
from spark_policy.control.whole_body.unitree_g1.locomotion.observations import ObservationHistory
from spark_utils.assets import file_sha256
from spark_lab.export import export_actor
from spark_lab.distillation import fit_actor


def _teacher(run, width, device):
    run = Path(run)
    result = json.loads((run / "result.json").read_text())
    for name, key in (
        ("checkpoint.pt", "checkpoint_sha256"),
        ("policy.onnx", "policy_sha256"),
        ("deploy.yaml", "config_sha256"),
    ):
        if file_sha256(run / name) != result[key]:
            raise ValueError(f"Teacher export hash mismatch: {run / name}")
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    saved = (checkpoint.get("infos") or {}).get("spark_locomotion")
    if not saved or saved.get("schema") != 1 or saved["deploy_sha256"] != result["config_sha256"]:
        raise ValueError("Teachers must be SPARK checkpoints with matching deployment metadata")
    config = LocomotionConfig.load(run / "deploy.yaml")
    if ObservationHistory(config).dimension != width:
        raise ValueError(f"Expected a {width}-input teacher")
    settings = copy.deepcopy(saved["runner"]["policy"])
    if settings.pop("class_name") != "ActorCritic" or any(
        settings.get(key, False) for key in ("actor_obs_normalization", "critic_obs_normalization")
    ):
        raise ValueError("Distillation requires unnormalized SPARK ActorCritic teachers")
    obs = TensorDict(
        {"policy": torch.zeros(1, width), "critic": torch.zeros(1, width + 15)}, batch_size=[1]
    )
    model = ActorCritic(obs, saved["runner"]["obs_groups"], 29, **settings).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint, config, result


def _observations(paths, result, width, device, provenance):
    arrays = []
    for path in map(Path, paths):
        with h5py.File(path) as stream:
            metadata = json.loads(stream.attrs["metadata_json"])
            if (
                stream.attrs.get("schema_version") != "spark.trajectory.v1"
                or metadata["policy_sha256"] != result["policy_sha256"]
                or metadata["config_sha256"] != result["config_sha256"]
                or metadata.get("ball_enabled", True)
            ):
                raise ValueError(f"Rollout does not match the ball-free teacher: {path}")
            for episode in stream["episodes"].values():
                if not episode.attrs.get("complete", False):
                    raise ValueError(f"Incomplete training episode: {path}")
                values = episode["transitions/policy_obs"][:]
                if values.ndim != 2 or values.shape[1] != width or not np.isfinite(values).all():
                    raise ValueError(f"Invalid teacher observations: {path}")
                arrays.append(values)
        provenance.append(
            dict(
                path=path.name,
                sha256=file_sha256(path),
                policy_sha256=result["policy_sha256"],
            )
        )
    if not arrays or not sum(len(a) for a in arrays):
        raise ValueError("Nonempty teacher rollouts are required")
    return torch.tensor(np.concatenate(arrays), device=device, dtype=torch.float32)


def distill_standing_and_walking(
    *,
    standing_run,
    walking_run,
    standing_rollouts,
    walking_rollouts,
    output,
    updates=6000,
    batch_size=512,
    learning_rate=1e-4,
    seed=83051,
    device="cuda:0",
):
    """Fit one actor; the critic is inherited and PPO optimizer state is fresh.

    The output supports explicit weight initialization for subsequent PPO, not
    checked PPO resume. Supervised updates are recorded separately from PPO.
    """
    if updates < 1 or batch_size < 2 or batch_size % 2 or seed < 0:
        raise ValueError("Positive updates, an even batch size and nonnegative seed are required")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(seed)
    np.random.seed(seed)
    walk, checkpoint, config, walk_result = _teacher(walking_run, 512, device)
    stand, standing_checkpoint, stand_config, stand_result = _teacher(standing_run, 480, device)
    student = copy.deepcopy(walk)
    for model in (walk, stand):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    for field in (
        "joint_names",
        "default_position",
        "stiffness",
        "damping",
        "action_offset",
        "action_scale",
        "action_clip",
        "control_dt",
    ):
        if not np.array_equal(getattr(config, field), getattr(stand_config, field)):
            raise ValueError(f"Teacher motor/action contracts differ: {field}")
    if (
        list(config.observations.items())[: len(stand_config.observations)]
        != list(stand_config.observations.items())
        or list(config.observations)[-1] != "gait_phase"
    ):
        raise ValueError(
            "Walking observations must extend the standing prefix with ball history and gait phase"
        )
    offset = 0
    command_slice = None
    for name, term in config.observations.items():
        width = ObservationHistory.widths[name] * term.get("history_length", 1)
        if name in ("velocity_commands", "keyboard_velocity_commands"):
            command_slice = slice(offset, offset + width)
        offset += width
    if command_slice is None or command_slice.stop - command_slice.start != 15:
        raise ValueError("Expected five three-component command frames")
    low, high = checkpoint["infos"]["spark_locomotion"]["task"]["command_x"]
    if low > -0.11 or high < 0.11:
        raise ValueError("Walking teacher must support both command directions beyond 0.1 m/s")
    provenance = []
    moving_data = _observations(walking_rollouts, walk_result, 512, device, provenance)
    stationary_data = _observations(standing_rollouts, stand_result, 480, device, provenance)
    stationary_data = torch.cat(
        [stationary_data, torch.zeros(len(stationary_data), 32, device=device)], dim=1
    )
    all_data = torch.cat([stationary_data, moving_data])
    output.mkdir(parents=True, exist_ok=False)
    half = batch_size // 2

    def sample_batch():
        stopped = all_data[torch.randint(len(all_data), (half,), device=device)].clone()
        stopped[:, command_slice] = 0.0
        phase = torch.rand(half, device=device) * torch.pi * 2
        stopped[:, -2:] = torch.stack([phase.sin(), phase.cos()], dim=-1)
        moving = moving_data[torch.randint(len(moving_data), (half,), device=device)].clone()
        commands = torch.zeros(half, 3, device=device)
        commands[:, 0] = torch.where(
            torch.rand(half, device=device) < 0.5,
            -0.11 - (abs(low) - 0.11) * torch.rand(half, device=device),
            0.11 + (high - 0.11) * torch.rand(half, device=device),
        )
        moving[:, command_slice] = commands[:, None, :].expand(-1, 5, -1).reshape(half, -1)
        with torch.no_grad():
            target = torch.cat([stand.actor(stopped[:, :480]), walk.actor(moving)])
        observation = torch.cat([stopped, moving])
        return observation, target, {"standing": slice(0, half), "walking": slice(half, None)}

    losses, observation = fit_actor(
        student.actor,
        sample_batch,
        updates=updates,
        learning_rate=learning_rate,
        on_log=lambda row: print(json.dumps(row), flush=True),
    )
    saved = checkpoint["infos"]["spark_locomotion"]
    initialization = dict(
        method="supervised_distillation",
        seed=seed,
        supervised_updates=updates,
        batch_size=batch_size,
        learning_rate=learning_rate,
        walking_checkpoint_sha256=walk_result["checkpoint_sha256"],
        standing_checkpoint_sha256=stand_result["checkpoint_sha256"],
        walking_parent_completed_iterations=saved["completed_iterations"],
        standing_parent_completed_iterations=standing_checkpoint["infos"]["spark_locomotion"][
            "completed_iterations"
        ],
        parent_initialization=saved.get("initialization"),
        standing_parent_initialization=standing_checkpoint["infos"]["spark_locomotion"].get(
            "initialization"
        ),
        optimizer="fresh PPO state; supervised Adam state not resumed",
        data=provenance,
    )
    checkpoint["model_state_dict"] = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    checkpoint["optimizer_state_dict"]["state"] = {}
    checkpoint["iter"] = 0
    saved.update(
        completed_iterations=0,
        training_method="supervised_distillation",
        initialization=initialization,
    )
    saved["state"]["completed_episodes"] = saved["state"]["physical_terminations"] = 0
    for name in saved["state"]["curriculum"]:
        saved["state"]["curriculum"][name] = 0
    torch.save(checkpoint, output / "checkpoint.pt")
    result = export_actor(
        student, observation[:7].detach(), output, Path(walking_run) / "deploy.yaml"
    )
    result.update(
        checkpoint_sha256=file_sha256(output / "checkpoint.pt"),
        completed_iterations=0,
        supervised_updates=updates,
        training_method="supervised_distillation",
        initialization=initialization,
    )
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "distillation.json").write_text(
        json.dumps(dict(losses=losses, **initialization), indent=2) + "\n"
    )
    return result
