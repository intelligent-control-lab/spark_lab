"""Supervised actor fitting with task-owned batch generation and teacher targets."""

import math

import torch


def fit_actor(
    actor, sample_batch, *, updates, learning_rate, max_grad_norm=1.0, log_interval=100, on_log=None
):
    """Fit an actor to ``(observations, targets, named_slices)`` batches.

    The caller owns teacher selection, data loading, augmentation and seeding.
    Optional named batch slices produce per-group MSE metrics. Returns the
    logged losses and last observation batch for downstream export checks.
    """
    if updates < 1 or log_interval < 1:
        raise ValueError("Updates and log interval must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("Gradient norm must be finite and positive")
    optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate)
    losses = []
    for update in range(1, updates + 1):
        observation, target, groups = sample_batch()
        prediction = actor(observation)
        if prediction.shape != target.shape:
            raise ValueError("Teacher and student action shapes differ")
        error = (prediction - target.detach()).square()
        loss = error.mean()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite distillation loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
        optimizer.step()
        if update % log_interval == 0 or update == updates:
            row = dict(update=update, mse=float(loss.detach()))
            row.update(
                {
                    f"{name}_mse": float(error[indices].mean().detach())
                    for name, indices in groups.items()
                }
            )
            losses.append(row)
            if on_log is not None:
                on_log(row)
    return losses, observation
