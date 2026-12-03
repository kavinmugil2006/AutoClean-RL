import numpy as np
import pandas as pd

from src.environment.autoclean_env import AutoCleanEnv


def make_env():
    rng = np.random.default_rng(42)

    X = pd.DataFrame({
        "feature_1": rng.normal(size=100),
        "feature_2": rng.normal(size=100),
        "feature_3": rng.normal(size=100),
    })

    y = pd.Series(
        (X["feature_1"] + X["feature_2"] > 0).astype(int)
    )

    return AutoCleanEnv(
        X_train=X.iloc[:80].copy(),
        y_train=y.iloc[:80].copy(),
        X_val=X.iloc[80:].copy(),
        y_val=y.iloc[80:].copy(),
        max_steps=5,
        random_state=42,
    )


def test_repeated_action_has_only_repeated_penalty():
    env = make_env()
    env.reset(seed=42)

    _, _, _, _, first_info = env.step(3)
    assert not first_info["invalid_action"]

    _, reward, _, _, info = env.step(3)

    assert info["repeated_action"]
    assert not info["invalid_action"]
    assert np.isclose(reward, -1.0)


def test_failed_action_has_only_invalid_penalty():
    env = make_env()
    env.reset(seed=42)

    env._apply_action = lambda action: (_ for _ in ()).throw(
        ValueError("Intentional test failure")
    )

    _, reward, _, _, info = env.step(1)

    assert info["invalid_action"]
    assert not info["repeated_action"]
    assert np.isclose(reward, -2.0)

def test_successful_action_retains_redundancy_penalty():
    env = make_env()
    env.reset(seed=42)

    previous_f1 = env._current_f1

    _, reward, _, _, info = env.step(3)

    assert not info["invalid_action"]
    assert not info["repeated_action"]

    current_f1 = env._current_f1
    redundancy = float(np.clip(env._profile_state[5], 0.0, 1.0))
    compute_cost = env.ACTION_COSTS[next(
        action for action in env.ACTION_COSTS
        if int(action) == 3
    )]

    assert redundancy > 0.0

    expected_reward = (
        10.0 * (current_f1 - previous_f1)
        - 0.5 * compute_cost
        - 0.5 * redundancy
    )

    assert np.isclose(reward, expected_reward)
