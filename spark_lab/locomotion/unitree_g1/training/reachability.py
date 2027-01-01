"""Shared CPU trainer for signed, episodic λ-reachability values.

Each draw selects one observed transition and one output. All future reads
stop at its exclusive end, including the monotonicity penalty and bootstrap.
The sampler supplies these boundaries because each specification can have
different gaps in its measurements.
"""

from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LAMBDA = 0.95
MAX_HORIZON = 25
SURVIVAL = 0.975


def critic(width, heads=1):
    net = nn.Sequential(
        nn.Linear(width, 64, dtype=torch.float32),
        nn.ReLU(),
        nn.Linear(64, 64, dtype=torch.float32),
        nn.ReLU(),
        nn.Linear(64, heads, dtype=torch.float32),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.constant_(net[-1].bias, -2.0)
    return net


def horizons(remaining, uniform):
    """Inverse CDF of the geometric law conditioned on n <= limit."""
    limit = remaining.clamp(max=MAX_HORIZON)
    quantile = torch.log1p(-uniform * (1 - LAMBDA**limit)) / math.log(LAMBDA)
    return torch.minimum(quantile.long() + 1, limit)


def _rows(x, indices, context):
    selected = x[indices]
    return selected if context is None else torch.cat([selected, context], dim=1)


def _values(nets, inputs, head):
    outputs = [net(inputs) for net in nets]
    if head is not None:
        outputs = [v.gather(1, head[:, None]) for v in outputs]
    return torch.cat(outputs, dim=1)


@torch.no_grad()
def targets_for(
    targets, x, contacts, start, end, horizon, survival_draw, *, head=None, context=None
):
    """Max label over [start, stop), possibly bootstrapped from state stop."""
    stop = start + horizon
    # Prefix counts recover the maximum of a nonempty interval of signed labels.
    if head is None:
        hit = contacts[stop] > contacts[start]
    else:
        hit = contacts[stop, head] > contacts[start, head]
    peak = torch.where(hit, 1.0, -1.0).to(x.dtype)
    alive = (stop < end) & (survival_draw < SURVIVAL**horizon)
    future = _rows(x, torch.minimum(stop, end - 1), context)
    value = _values(targets, future, head).amin(1)
    return torch.where(alive, torch.maximum(peak, value), peak)


def _loss(critics, targets, x, signal, contacts, draw, policy_count):
    start, end, head, policy = draw
    context = None if policy is None else F.one_hot(policy, policy_count).to(x.dtype)
    horizon = horizons(end - start, torch.rand(len(start), dtype=x.dtype))
    y = targets_for(
        targets,
        x,
        contacts,
        start,
        end,
        horizon,
        torch.rand(len(start), dtype=x.dtype),
        head=head,
        context=context,
    )
    nxt = torch.minimum(start + 1, end - 1)
    inputs = torch.cat([_rows(x, start, context), _rows(x, nxt, context)])
    pair = None if head is None else torch.cat([head, head])
    value, successor = _values(critics, inputs, pair).chunk(2)
    label = signal[start] if head is None else signal[start, head]
    regression = (value - y[:, None]).square().mean()
    lower = F.relu(label[:, None] - value).sum(1).mean()
    # Terminal rows have identical current and successor features. Normalize
    # by the count of actual transitions with another observed interval.
    monotone = F.relu(successor - value).sum() / (nxt != start).sum().clamp_min(1)
    sign = F.binary_cross_entropy_with_logits(5 * value, (y[:, None] > 0).float().expand_as(value))
    return regression + 0.5 * (lower + monotone + sign)


def fit_critics(x, signal, sample, *, steps, batch_size, seed, policy_count=0):
    """Fit two MLPs and return just the float32 parameters for NumPy inference."""
    if steps < 1 or batch_size < 1:
        raise ValueError("Training steps and batch size must be positive")
    heads = 1 if signal.ndim == 1 else signal.shape[1]
    contacts = torch.empty((len(signal) + 1, *signal.shape[1:]), dtype=torch.long)
    contacts[0].zero_()
    torch.cumsum(signal > 0, dim=0, out=contacts[1:])
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        critics = nn.ModuleList([critic(x.shape[1] + policy_count, heads) for _ in range(2)])
        targets = deepcopy(critics).requires_grad_(False)
        optimizer = torch.optim.Adam(critics.parameters(), lr=1e-3)
        for step in range(1, steps + 1):
            loss = _loss(critics, targets, x, signal, contacts, sample(batch_size), policy_count)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite critic loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 10 == 0:
                with torch.no_grad():
                    for slow, fast in zip(targets.parameters(), critics.parameters(), strict=True):
                        slow.lerp_(fast, 0.05)
            if step % 500 == 0 or step == steps:
                print(f"step {step}/{steps}  batch loss {loss.item():.5f}", flush=True)

    weights = {}
    for index, net in enumerate(critics, 1):
        for layer, linear in enumerate(net[::2]):
            weights[f"w{index}_{layer}"] = linear.weight.detach().numpy()
            weights[f"b{index}_{layer}"] = linear.bias.detach().numpy()
    if not all(np.isfinite(a).all() for a in weights.values()):
        raise FloatingPointError("Nonfinite fitted critic")
    return weights
