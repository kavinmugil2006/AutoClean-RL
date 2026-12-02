from __future__ import annotations

import numpy as np

from src.data.profiler import STATE_FEATURES
from src.environment.actions import ACTION_COUNT, CleaningAction


PROFILE_SIZE = len(STATE_FEATURES)
OBSERVATION_SIZE = PROFILE_SIZE + ACTION_COUNT + ACTION_COUNT + 1


def build_state(
    profile_state,
    action_history: list[int] | None = None,
    remaining_steps: int = 10,
    max_steps: int = 10,
) -> np.ndarray:
    """
    Build a fixed-length numerical observation for the RL agent.

    Layout:
        [0:13]  Dataset profile
        [13:23] Previously executed action flags
        [23:33] Most recent action one-hot encoding
        [33]    Remaining episode steps ratio
    """
    profile = np.asarray(profile_state, dtype=np.float32)

    if profile.shape != (PROFILE_SIZE,):
        raise ValueError(
            f"Expected {PROFILE_SIZE} profile features, "
            f"received shape {profile.shape}."
        )

    if not np.isfinite(profile).all():
        raise ValueError("Profile state contains non-finite values.")

    if max_steps <= 0:
        raise ValueError("max_steps must be greater than zero.")

    if not 0 <= remaining_steps <= max_steps:
        raise ValueError(
            "remaining_steps must be between zero and max_steps."
        )

    history = action_history or []

    executed_actions = np.zeros(ACTION_COUNT, dtype=np.float32)
    last_action = np.zeros(ACTION_COUNT, dtype=np.float32)

    for action in history:
        try:
            action_id = int(CleaningAction(action))
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Invalid action in history: {action}"
            ) from exc

        executed_actions[action_id] = 1.0

    if history:
        last_action[int(CleaningAction(history[-1]))] = 1.0

    remaining_ratio = np.array(
        [remaining_steps / max_steps],
        dtype=np.float32,
    )

    observation = np.concatenate([
        profile,
        executed_actions,
        last_action,
        remaining_ratio,
    ]).astype(np.float32)

    if observation.shape != (OBSERVATION_SIZE,):
        raise RuntimeError("Unexpected observation vector shape.")

    return observation
