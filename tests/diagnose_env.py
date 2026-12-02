import numpy as np
import pandas as pd

from src.environment.autoclean_env import AutoCleanEnv


def make_data(n_train=80, n_val=40):
    rng = np.random.default_rng(42)

    def make_features(n):
        age = rng.normal(35, 10, n)
        income = rng.normal(50000, 12000, n)

        data = {
            "age": age,
            "age_copy": age * 2 + rng.normal(0, 0.1, n),
            "income": income,
            "mostly_missing": rng.normal(100, 10, n),
            "city": rng.choice(["Chennai", "Mumbai", "Delhi"], size=n),
        }

        return pd.DataFrame(data)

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

print("1. GENERATED DATA")
print(X_train[["age", "age_copy"]].corr())

env = AutoCleanEnv(X_train, y_train, X_val, y_val)

print("\n2. ENVIRONMENT ORIGINAL DATA")
print(env.original_X_train[["age", "age_copy"]].corr())

env.reset(seed=42)

print("\n3. AFTER RESET")
print(env.original_X_train[["age", "age_copy"]].corr())

print("\n4. DATAFRAME EQUALITY")
print("Original equals input:",
      env.original_X_train.equals(X_train.reset_index(drop=True)))

print("\nDIAGNOSTIC COMPLETE")
