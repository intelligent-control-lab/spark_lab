"""Select a reference adapter with the same physical evaluator used for replay."""

import math


def recovery_objective(results):
    """Prioritize safe completion. Break ties on successful trajectory error."""
    passed = [r for r in results if r["passed"]]
    return len(results) - len(passed), sum(r["joint_rmse_rad"] for r in passed)


def fit_adapter(candidates, scenarios, *, make_adapter, rollout, objective=recovery_objective):
    """Evaluate independent fresh adapters. Hold out evaluation scenarios in the caller.

    A scenario may bundle any motion, throw schedule, seed or frozen controller.
    The objective returns a tuple of costs in priority order, smaller is better.
    """
    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("At least one training scenario is required")
    trials = []
    for candidate in candidates:
        results = [rollout(scenario, make_adapter(candidate)) for scenario in scenarios]
        if any(r["verdict"] not in ("pass", "fail") for r in results):
            raise ValueError("Training requires complete, valid physical trials")
        score = tuple(objective(results))
        if not score or not all(math.isfinite(x) for x in score):
            raise ValueError("Expected a finite adapter score")
        trials.append(dict(candidate=candidate, score=score, results=results))
    if not trials:
        raise ValueError("At least one adapter candidate is required")
    best = min(trials, key=lambda trial: trial["score"])
    return best["candidate"], trials
