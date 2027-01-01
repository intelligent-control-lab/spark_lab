"""Short imagined rollouts for differentiable, reference-conditioned control.

Simulator calls produce detached transitions. The tracker gets gradients
through a learned next-state model, never through the physical simulator.
"""

import torch
from torch import nn


class DeltaModel(nn.Module):
    """Learn a local linear response plus nonlinear state increments."""

    def __init__(self, state_dim, input_dim, *, invariant_dims=()):
        super().__init__()
        features = state_dim + input_dim
        # Absolute coordinates may be irrelevant to local dynamics. Predict
        # their increments and add them to the original, unmasked state.
        mask = torch.ones(state_dim)
        for i in invariant_dims:
            mask[i] = 0
        self.register_buffer("state_mask", mask, persistent=False)
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.register_buffer("delta_center", torch.zeros(state_dim))
        self.register_buffer("delta_scale", torch.ones(state_dim))
        self.linear = nn.Linear(features, state_dim, bias=False)
        self.residual = nn.Sequential(nn.Linear(features, 128), nn.ELU(), nn.Linear(128, state_dim))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @torch.no_grad()
    def initialize(self, state, control, following):
        """Estimate first-order dynamics from the first simulator batch."""
        x = torch.cat((state * self.state_mask, control), dim=-1)
        y = following - state
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0, correction=0).clamp_min(0.01))
        self.delta_center.copy_(y.mean(0))
        self.delta_scale.copy_(y.std(0, correction=0).clamp_min(0.001))
        x = (x - self.center) / self.scale
        y = (y - self.delta_center) / self.delta_scale
        # Ridge regularization keeps rarely excited degrees of freedom bounded.
        gram = x.T @ x
        gram.diagonal().add_(0.002 * len(x))
        self.linear.weight.copy_(torch.linalg.solve(gram, x.T @ y).T)

    def forward(self, state, control):
        x = (torch.cat((state * self.state_mask, control), dim=-1) - self.center) / self.scale
        delta = (self.linear(x) + self.residual(x)) * self.delta_scale + self.delta_center
        return state + delta


def _update(loss, optimizer, module):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def fit_dynamics(model, optimizer, state, control, following, *, initialize, updates, batch_size):
    """Fit on real transitions. Reserve a subset for one-step diagnostics."""
    if len(state) < 3:
        raise ValueError("At least three physical transitions are needed to fit dynamics")
    order = torch.randperm(len(state), device=state.device)
    check, train = order.tensor_split([max(1, len(order) // 10)])
    model.requires_grad_(True)
    if initialize:
        model.initialize(state[train], control[train], following[train])
    for _ in range(updates):
        ids = train[torch.randint(len(train), (batch_size,), device=state.device)]
        prediction = model(state[ids], control[ids])
        loss = ((prediction - following[ids]) / model.delta_scale).square().mean()
        _update(loss, optimizer, model)
    # The model stays differentiable in its inputs during tracker training.
    model.requires_grad_(False)
    with torch.no_grad():
        error = model(state[check], control[check]) - following[check]
        return (error / model.delta_scale).square().mean().sqrt().item()


def fit_tracker(
    actor,
    optimizer,
    model,
    states,
    references,
    remaining,
    *,
    transition,
    cost,
    updates,
    batch_size,
    command=torch.add,
    auxiliary_cost=None,
):
    """Optimize a causal actor by backpropagating through predicted states.

    references[i, 0] is the current target. Later targets only become
    available to the actor on subsequent simulated steps. Stop the loss at
    the end of each clip, even in a batch of unequal-length references.
    An optional auxiliary cost may index training-only labels by the sampled
    transition IDs and rollout step. Labels never enter the actor input.
    """
    horizon = references.shape[1] - 1
    losses = []
    for _ in range(updates):
        ids = torch.randint(len(states), (batch_size,), device=states.device)
        state = states[ids]
        goals = references[ids]
        duration = remaining[ids].clamp(max=horizon)
        loss = 0.0
        for t in range(horizon):
            correction = actor(torch.cat((state, goals[:, t]), dim=-1))
            control = transition(state, command(goals[:, t], correction))
            state = model(state, control)
            step_loss = cost(state, goals[:, t + 1], correction)
            if auxiliary_cost is not None:
                step_loss = step_loss + auxiliary_cost(state, goals[:, t + 1], ids, t + 1)
            loss = loss + torch.where(t < duration, step_loss, 0.0)
        loss = (loss / duration).mean()
        _update(loss, optimizer, actor)
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()
