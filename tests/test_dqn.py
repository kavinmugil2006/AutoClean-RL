from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.environment.autoclean_env import AutoCleanEnv
from src.agents.train_dqn import train_dqn


rng = np.random.default_rng(42)


def make_dataset(n):
    X = pd.DataFrame({
        "feature_1": rng.normal(size=n),
        "feature_2": rng.normal(size=n),
        "feature_3": rng.normal(size=n),
    })

    y = ((X["feature_1"] + X["feature_2"]) > 0).astype(int)

    return X, y


X_train, y_train = make_dataset(100)
X_val, y_val = make_dataset(40)

train_env = AutoCleanEnv(
    X_train, y_train, X_val, y_val,
    max_steps=5,
)

eval_env = AutoCleanEnv(
    X_train, y_train, X_val, y_val,
    max_steps=5,
)

model = train_dqn(
    env=train_env,
    eval_env=eval_env,
    total_timesteps=100,
    learning_starts=10,
    buffer_size=500,
    batch_size=16,
    checkpoint_freq=50,
    eval_freq=50,
    device="cuda",
    run_name="smoke_test",
)

assert str(model.device).startswith("cuda")
assert model.num_timesteps == 100

model_path = Path("models/smoke_test_final.zip")
assert model_path.exists()

print("\n========== DQN SMOKE TEST PASSED ==========")
print("Training timesteps:", model.num_timesteps)
print("Training device:", model.device)
print("Saved model:", model_path.resolve())
print("===========================================")
