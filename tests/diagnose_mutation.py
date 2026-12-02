import numpy as np
import pandas as pd

from src.environment.autoclean_env import AutoCleanEnv


def make_data(n_train=80, n_val=40):
    rng = np.random.default_rng(42)

    def make_features(n):
        age = rng.normal(35, 10, n)
        income = rng.normal(50000, 12000, n)

        return pd.DataFrame({
            "age": age,
            "age_copy": age * 2 + rng.normal(0, 0.1, n),
            "income": income,
            "mostly_missing": rng.normal(100, 10, n),
            "city": rng.choice(["Chennai", "Mumbai", "Delhi"], size=n),
        })

    X_train = make_features(n_train)
    X_val = make_features(n_val)

    X_train.loc[:9, "age"] = np.nan
    X_train.loc[:59, "mostly_missing"] = np.nan
    X_train.loc[:5, "income"] = np.nan

    X_val.loc[:4, "age"] = np.nan
    X_val.loc[:29, "mostly_missing"] = np.nan

    X_train.loc[:5, "city"] = None
    X_val.loc[0, "city"] = "UnknownCity"

    y_train = np.array([0] * 60 + [1] * 20)
    y_val = np.array([0] * 30 + [1] * 10)

    rng.shuffle(y_train)
    rng.shuffle(y_val)

    return X_train, y_train, X_val, y_val


X_train, y_train, X_val, y_val = make_data()
env = AutoCleanEnv(X_train, y_train, X_val, y_val)

def inspect(label):
    corr = env.original_X_train["age"].corr(
        env.original_X_train["age_copy"]
    )
    print(f"{label}: original correlation = {corr:.6f}")

inspect("Initial")

# Reproduce the exact earlier test sequence.
env.reset(seed=42)
env.step(1)
inspect("After median imputation")

env.reset(seed=42)
env.step(2)
inspect("After KNN imputation")

env.reset(seed=42)
env.step(3)
inspect("After IQR clipping")

env.reset(seed=42)
env.step(1)
env.step(4)
inspect("After power transformation")

env.reset(seed=42)
env.step(1)
env.step(5)
inspect("After polynomial features")

env.reset(seed=42)
env.step(1)
env.step(6)
inspect("After SMOTE")

env.reset(seed=42)
env.step(7)
inspect("After missing indicators")

env.reset(seed=42)
env.step(8)
inspect("After high-missing removal")

print("\nMutation trace completed.")
