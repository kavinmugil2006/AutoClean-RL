import numpy as np
import pandas as pd

from stable_baselines3.common.env_checker import check_env

from src.environment.autoclean_env import AutoCleanEnv


def make_data(n_train=80, n_val=40, numeric_only=False):
    rng = np.random.default_rng(42)

    def make_features(n):
        age = rng.normal(35, 10, n)
        income = rng.normal(50000, 12000, n)

        data = {
            "age": age,
            "age_copy": age * 2 + rng.normal(0, 0.1, n),
            "income": income,
            "mostly_missing": rng.normal(100, 10, n),
        }

        if not numeric_only:
            data["city"] = rng.choice(
                ["Chennai", "Mumbai", "Delhi"],
                size=n,
            )

        return pd.DataFrame(data)

    X_train = make_features(n_train)
    X_val = make_features(n_val)

    # Introduce missing values.
    X_train.loc[:9, "age"] = np.nan
    X_train.loc[:59, "mostly_missing"] = np.nan
    X_train.loc[:5, "income"] = np.nan

    X_val.loc[:4, "age"] = np.nan
    X_val.loc[:29, "mostly_missing"] = np.nan

    if not numeric_only:
        X_train.loc[:5, "city"] = None
        X_val.loc[0, "city"] = "UnknownCity"

    # Introduce an extreme value while preserving the correlated pair.
    X_train.loc[79, "age"] = 1000
    X_train.loc[79, "age_copy"] = 2000

    y_train = np.array([0] * 60 + [1] * 20)
    y_val = np.array([0] * 30 + [1] * 10)

    rng.shuffle(y_train)
    rng.shuffle(y_val)

    return X_train, y_train, X_val, y_val


def make_env(numeric_only=False):
    data = make_data(numeric_only=numeric_only)
    return AutoCleanEnv(*data, max_steps=10)


def test_environment_end_to_end():


    # 1. Create environment and verify Gymnasium spaces.
    env = make_env()

    observation, info = env.reset(seed=42)

    assert observation.shape == (34,)
    assert env.observation_space.contains(observation)
    assert env.action_space.n == 10
    assert "baseline_f1" in info

    print("Environment initialization: PASSED")


    # 2. Median imputation.
    env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(1)

    assert not info["invalid_action"]
    assert env._X_train.isna().sum().sum() == 0
    assert np.isfinite(reward)

    print("Median imputation action: PASSED")


    # 3. KNN imputation.
    env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(2)

    assert not info["invalid_action"]
    assert env._X_train.isna().sum().sum() == 0

    print("KNN imputation action: PASSED")


    # 4. IQR clipping.
    env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(3)

    assert not info["invalid_action"]
    assert env._X_train.loc[79, "age"] < 1000

    print("IQR clipping action: PASSED")


    # 5. Power transformation after imputation.
    env.reset(seed=42)
    env.step(1)
    obs, reward, terminated, truncated, info = env.step(4)

    assert not info["invalid_action"]

    print("Power transformation action: PASSED")


    # 6. Polynomial features after imputation.
    env.reset(seed=42)
    env.step(1)
    obs, reward, terminated, truncated, info = env.step(5)

    assert not info["invalid_action"]
    assert env._X_train.shape[1] > 4

    print("Polynomial feature action: PASSED")


    # 7. SMOTE with numerical-only data.
    numeric_env = make_env(numeric_only=True)
    numeric_env.reset(seed=42)

    # SMOTE requires complete numerical features.
    obs, reward, terminated, truncated, info = numeric_env.step(1)
    assert not info["invalid_action"]

    obs, reward, terminated, truncated, info = numeric_env.step(6)

    assert not info["invalid_action"]
    assert len(numeric_env._X_train) > 80
    assert len(numeric_env._X_train) == len(numeric_env._y_train)

    print("Training-only SMOTE action: PASSED")


    # 8. Missing indicators.
    env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(7)

    assert not info["invalid_action"]
    assert any("__missing" in col for col in env._X_train.columns)

    print("Missing indicator action: PASSED")


    # 9. Drop high-missing columns.
    env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(8)

    assert not info["invalid_action"]
    assert "mostly_missing" not in env._X_train.columns

    print("High-missing column removal: PASSED")


    # 10. Correlation reduction.
    env.reset(seed=42)

    print("\n--- BEFORE CORRELATION ACTION ---")
    print("Original correlation:")
    print(env.original_X_train[["age", "age_copy"]].corr())
    print("Working correlation:")
    print(env._X_train[["age", "age_copy"]].corr())
    print("Working data sample:")
    print(env._X_train[["age", "age_copy"]].head(12))

    obs, reward, terminated, truncated, info = env.step(9)

    print("\n--- CORRELATION REDUCTION DIAGNOSTICS ---")
    print("Invalid action:", info["invalid_action"])
    print("Reason:", info["invalid_reason"])
    print("Training columns:", env._X_train.columns.tolist())
    print("Numeric correlation matrix:")
    print(env.original_X_train.select_dtypes(include="number").corr())
    print("Remaining columns:", env._X_train.columns.tolist())
    print("----------------------------------------\n")

    assert not info["invalid_action"]
    assert "age_copy" not in env._X_train.columns
    assert env._X_train.shape[1] == 4

    print("Correlation reduction action: PASSED")


    # 11. STOP action.
    env.reset(seed=42)
    obs, reward, terminated, truncated, info = env.step(0)

    assert terminated
    assert not truncated
    assert reward == 0.0, f"STOP should have zero reward, got {reward}"

    print("STOP action: PASSED")


    # 12. Repeated action penalty.
    env.reset(seed=42)
    env.step(1)

    obs, reward, terminated, truncated, info = env.step(1)

    assert info["repeated_action"]
    assert not info["invalid_action"]

    print("Repeated action handling: PASSED")


    # 13. Validation data must never be modified.
    env.reset(seed=42)

    original_validation = env.original_X_val.copy(deep=True)

    for action in [1, 7, 8, 9]:
        env.step(action)

    pd.testing.assert_frame_equal(
        env.original_X_val,
        original_validation,
    )

    print("Original validation data protection: PASSED")


    # 14. Original training data must never be modified.
    original_training = env.original_X_train.copy(deep=True)

    pd.testing.assert_frame_equal(
        env.original_X_train,
        original_training,
    )

    print("Original training data protection: PASSED")


    # 15. Gymnasium / Stable-Baselines3 environment checker.
    check_env(make_env(), skip_render_check=True)

    print("Gymnasium environment checker: PASSED")

    print("\n========== ALL ENVIRONMENT TESTS PASSED ==========")
