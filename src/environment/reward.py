from __future__ import annotations

import math


def calculate_reward(
    previous_f1: float,
    current_f1: float,
    compute_cost: float = 0.0,
    redundancy: float = 0.0,
    invalid_action: bool = False,
    repeated_action: bool = False,
    performance_weight: float = 10.0,
    cost_weight: float = 0.5,
    redundancy_weight: float = 0.5,
    invalid_penalty: float = 2.0,
    repeated_penalty: float = 1.0,
) -> float:
    """
    Calculate the reward for one cleaning action.

    F1 scores must be between 0 and 1.
    Compute cost and redundancy must be normalized to [0, 1].
    """

    values = {
        "previous_f1": previous_f1,
        "current_f1": current_f1,
        "compute_cost": compute_cost,
        "redundancy": redundancy,
        "performance_weight": performance_weight,
        "cost_weight": cost_weight,
        "redundancy_weight": redundancy_weight,
        "invalid_penalty": invalid_penalty,
        "repeated_penalty": repeated_penalty,
    }

    for name, value in values.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")

    if not 0 <= previous_f1 <= 1:
        raise ValueError("previous_f1 must be between 0 and 1.")

    if not 0 <= current_f1 <= 1:
        raise ValueError("current_f1 must be between 0 and 1.")

    if not 0 <= compute_cost <= 1:
        raise ValueError("compute_cost must be between 0 and 1.")

    if not 0 <= redundancy <= 1:
        raise ValueError("redundancy must be between 0 and 1.")

    if any(value < 0 for value in (
        performance_weight,
        cost_weight,
        redundancy_weight,
        invalid_penalty,
        repeated_penalty,
    )):
        raise ValueError("Reward weights and penalties cannot be negative.")

    performance_reward = (
        performance_weight * (current_f1 - previous_f1)
    )

    cost_penalty = cost_weight * compute_cost
    redundancy_penalty = redundancy_weight * redundancy

    action_penalty = 0.0

    if invalid_action:
        action_penalty += invalid_penalty

    if repeated_action:
        action_penalty += repeated_penalty

    reward = (
        performance_reward
        - cost_penalty
        - redundancy_penalty
        - action_penalty
    )

    return float(reward)
