import numpy as np

from src.data.profiler import STATE_FEATURES
from src.environment.actions import CleaningAction
from src.environment.state import (
    build_state,
    OBSERVATION_SIZE,
)


def test_state_legacy_checks():

    # Simulated 13-dimensional dataset profile
    profile = np.array([
        0.05, 0.10, 1.5, 0.02, 0.25,
        0.40, 0.15, 4.6, 1.6, 0.75,
        0.25, 0.01, 0.02,
    ], dtype=np.float32)

    # 1. Initial state
    initial = build_state(
        profile_state=profile,
        action_history=[],
        remaining_steps=10,
        max_steps=10,
    )

    assert initial.shape == (34,)
    assert initial.dtype == np.float32
    assert np.isfinite(initial).all()

    # 2. State after executing median imputation
    history = [
        CleaningAction.MEDIAN_IMPUTATION,
    ]

    updated = build_state(
        profile_state=profile,
        action_history=history,
        remaining_steps=9,
        max_steps=10,
    )

    assert updated[14] == 1.0
    assert updated[23 + 1] == 1.0
    assert updated[33] == 0.9

    # 3. Multiple executed actions
    history = [
        CleaningAction.MEDIAN_IMPUTATION,
        CleaningAction.IQR_CLIPPING,
        CleaningAction.POWER_TRANSFORM,
    ]

    multiple = build_state(
        profile_state=profile,
        action_history=history,
        remaining_steps=7,
        max_steps=10,
    )

    assert multiple[14] == 1.0
    assert multiple[16] == 1.0
    assert multiple[17] == 1.0

    # Last action must be POWER_TRANSFORM
    assert multiple[27] == 1.0
    assert multiple[33] == 0.7

    # 4. Invalid profile shape
    try:
        build_state(np.zeros(5))
        raise AssertionError("Invalid profile shape was accepted.")
    except ValueError:
        pass

    # 5. Invalid action
    try:
        build_state(profile, action_history=[99])
        raise AssertionError("Invalid action was accepted.")
    except ValueError:
        pass

    # 6. Invalid remaining steps
    try:
        build_state(profile, remaining_steps=11, max_steps=10)
        raise AssertionError("Invalid remaining steps were accepted.")
    except ValueError:
        pass

    print("========== STATE TEST PASSED ==========")
    print("Profile features:", len(STATE_FEATURES))
    print("Observation dimensions:", OBSERVATION_SIZE)
    print("Initial observation shape:", initial.shape)
    print("Action history encoding: PASSED")
    print("Last action encoding: PASSED")
    print("Remaining step tracking: PASSED")
    print("Invalid input validation: PASSED")
