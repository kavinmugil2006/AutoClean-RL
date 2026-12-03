from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

from src.environment.autoclean_env import AutoCleanEnv


def make_partition(seed: int, n_rows: int):
    rng = np.random.default_rng(seed)

    X = pd.DataFrame({
        "feature_1": rng.normal(size=n_rows),
        "feature_2": rng.normal(size=n_rows),
        "feature_3": rng.normal(size=n_rows),
    })

    y = (
        X["feature_1"]
        + X["feature_2"]
        + rng.normal(scale=0.35, size=n_rows)
        > 0
    ).astype(int)

    if y.nunique() != 2:
        raise AssertionError(
            "Smoke-test partition must contain both target classes."
        )

    return X, y


def test_dqn_smoke_training_is_collect_safe_and_uses_independent_data(
    tmp_path, monkeypatch
):
    train_module = importlib.import_module("src.agents.train_dqn")

    # Isolate every generated artifact under pytest temporary storage.
    output_dirs = {
        "MODEL_DIR": tmp_path / "models",
        "LOG_DIR": tmp_path / "logs",
        "CHECKPOINT_DIR": tmp_path / "models" / "checkpoints",
        "TENSORBOARD_DIR": tmp_path / "logs" / "tensorboard",
        "EVALUATION_DIR": tmp_path / "logs" / "evaluation",
        "MONITOR_DIR": tmp_path / "logs" / "monitor",
    }

    for name, directory in output_dirs.items():
        monkeypatch.setattr(train_module, name, directory)

    # Four independently generated partitions.
    X_train, y_train = make_partition(101, 48)
    X_reward_val, y_reward_val = make_partition(102, 20)
    X_eval_train, y_eval_train = make_partition(201, 48)
    X_policy_val, y_policy_val = make_partition(202, 20)

    train_env = AutoCleanEnv(
        X_train,
        y_train,
        X_reward_val,
        y_reward_val,
        max_steps=2,
        random_state=101,
    )

    eval_env = AutoCleanEnv(
        X_eval_train,
        y_eval_train,
        X_policy_val,
        y_policy_val,
        max_steps=2,
        random_state=201,
    )

    assert not train_env.original_X_train.equals(
        eval_env.original_X_train
    )
    assert not train_env.original_X_val.equals(
        eval_env.original_X_val
    )
    assert not train_env.original_X_val.equals(
        eval_env.original_X_train
    )
    assert not eval_env.original_X_val.equals(
        train_env.original_X_train
    )

    model = train_module.train_dqn(
        env=train_env,
        eval_env=eval_env,
        total_timesteps=8,
        learning_starts=2,
        buffer_size=64,
        batch_size=4,
        checkpoint_freq=8,
        eval_freq=8,
        seed=42,
        device="cpu",
        run_name="pytest_dqn_smoke",
    )

    final_model = (
        output_dirs["MODEL_DIR"]
        / "pytest_dqn_smoke_final.zip"
    )

    best_model = (
        output_dirs["MODEL_DIR"]
        / "best"
        / "best_model.zip"
    )

    checkpoint = (
        output_dirs["CHECKPOINT_DIR"]
        / "pytest_dqn_smoke_8_steps.zip"
    )

    assert str(model.device) == "cpu"
    assert model.num_timesteps == 8
    assert final_model.is_file()
    assert best_model.is_file()
    assert checkpoint.is_file()
