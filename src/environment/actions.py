from enum import IntEnum


class CleaningAction(IntEnum):
    STOP = 0
    MEDIAN_IMPUTATION = 1
    KNN_IMPUTATION = 2
    IQR_CLIPPING = 3
    POWER_TRANSFORM = 4
    POLYNOMIAL_FEATURES = 5
    SMOTE_BALANCING = 6
    MISSING_INDICATOR = 7
    DROP_HIGH_MISSING = 8
    CORRELATION_REDUCTION = 9


ACTION_NAMES = {
    action.value: action.name
    for action in CleaningAction
}

ACTION_COUNT = len(CleaningAction)


def get_action_name(action: int) -> str:
    """Return the readable name of an action ID."""
    try:
        return CleaningAction(action).name
    except ValueError as exc:
        raise ValueError(
            f"Invalid cleaning action ID: {action}"
        ) from exc
