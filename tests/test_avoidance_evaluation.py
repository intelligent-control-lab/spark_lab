"""Paired impact statistics must retain seed matching and report uncertainty."""

import pytest

from spark_lab.locomotion.unitree_g1 import evaluate_avoidance as evaluation


def rows(observed_hits):
    return [
        dict(
            seed=seed,
            command_mps=0.0,
            ball_inputs_masked=masked,
            steps=1000,
            observed_flights=5,
            contact_flights=5 if masked else observed_hits,
            falls=0,
            ball_contact_step_fraction=0.01,
            ball_action_sensitivity_rms=None if masked else 0.2,
        )
        for seed in range(8)
        for masked in (False, True)
    ]


def test_paired_improvement_and_no_improvement_remain_distinct():
    improved = evaluation.summarize(rows(1), bootstrap=100)["all"]
    unchanged = evaluation.summarize(rows(5), bootstrap=100)["all"]
    assert improved["contact_fraction_ratio"] == 0.2
    assert improved["paired_episode_bootstrap_95ci_contact_difference"] == [-0.8, -0.8]
    assert unchanged["contact_fraction_ratio"] == 1.0
    assert unchanged["paired_episode_bootstrap_95ci_contact_difference"] == [0.0, 0.0]


def test_unmatched_trial_seeds_are_not_a_paired_comparison():
    data = rows(1)
    data[0]["seed"] = 999
    with pytest.raises(ValueError, match="same commands and seeds"):
        evaluation.summarize(data, bootstrap=10)
