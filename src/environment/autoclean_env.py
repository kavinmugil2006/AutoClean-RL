from __future__ import annotations

import numpy as np
import pandas as pd
import gymnasium as gym

from gymnasium import spaces
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data.profiler import profile_dataset
from src.environment.actions import (
    CleaningAction,
    ACTION_COUNT,
    get_action_name,
)
from src.environment.reward import calculate_reward
from src.environment.state import (
    OBSERVATION_SIZE,
    build_state,
)
from src.transformations.imputation import DataFrameImputer
from src.transformations.outlier import OutlierHandler
from src.transformations.feature_engineering import FeatureEngineer
from src.transformations.balancing import ClassBalancer


class AutoCleanEnv(gym.Env):
    """
    Reinforcement learning environment for automated data cleaning.

    The agent learns a sequence of cleaning actions using validation
    macro F1-score as its performance signal.

    Only training data is used to fit transformations and the evaluator.
    Validation data is transformed using training-fitted operations.
    """

    metadata = {"render_modes": []}

    ACTION_COSTS = {
        CleaningAction.MEDIAN_IMPUTATION: 0.10,
        CleaningAction.KNN_IMPUTATION: 0.25,
        CleaningAction.IQR_CLIPPING: 0.10,
        CleaningAction.POWER_TRANSFORM: 0.20,
        CleaningAction.POLYNOMIAL_FEATURES: 0.40,
        CleaningAction.SMOTE_BALANCING: 0.40,
        CleaningAction.MISSING_INDICATOR: 0.10,
        CleaningAction.DROP_HIGH_MISSING: 0.10,
        CleaningAction.CORRELATION_REDUCTION: 0.20,
    }

    def __init__(
        self,
        X_train: pd.DataFrame,
        y_train,
        X_val: pd.DataFrame,
        y_val,
        max_steps: int = 10,
        random_state: int = 42,
        missing_threshold: float = 0.50,
        correlation_threshold: float = 0.95,
        max_features: int = 200,
    ):
        super().__init__()

        self._validate_inputs(X_train, y_train, X_val, y_val)

        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        if not 0.0 < missing_threshold <= 1.0:
            raise ValueError("missing_threshold must be in (0, 1].")

        if not 0.0 < correlation_threshold <= 1.0:
            raise ValueError("correlation_threshold must be in (0, 1].")

        if max_features < 1:
            raise ValueError("max_features must be at least 1.")

        self.original_X_train = X_train.copy(deep=True).reset_index(drop=True)
        self.original_X_val = X_val.copy(deep=True).reset_index(drop=True)

        self.original_y_train = pd.Series(y_train).reset_index(drop=True)
        self.original_y_val = pd.Series(y_val).reset_index(drop=True)

        self.max_steps = max_steps
        self.random_state = random_state
        self.missing_threshold = missing_threshold
        self.correlation_threshold = correlation_threshold
        self.max_features = max_features

        self.action_space = spaces.Discrete(ACTION_COUNT)

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBSERVATION_SIZE,),
            dtype=np.float32,
        )

        self._episode_done = False
        self._steps = 0

        self._X_train = None
        self._X_val = None
        self._y_train = None

        self._action_history = []
        self._profile_state = None
        self._current_f1 = 0.0
        self._current_auc = None

    @staticmethod
    def _validate_inputs(X_train, y_train, X_val, y_val):
        """Validate input datasets and train/validation compatibility."""

        if not isinstance(X_train, pd.DataFrame):
            raise TypeError("X_train must be a pandas DataFrame.")

        if not isinstance(X_val, pd.DataFrame):
            raise TypeError("X_val must be a pandas DataFrame.")

        if X_train.empty or X_val.empty:
            raise ValueError("Training and validation features cannot be empty.")

        if X_train.shape[1] == 0:
            raise ValueError("At least one feature column is required.")

        if not X_train.columns.is_unique or not X_val.columns.is_unique:
            raise ValueError("Feature column names must be unique.")

        if list(X_train.columns) != list(X_val.columns):
            raise ValueError(
                "Training and validation columns must match in name and order."
            )

        y_train = pd.Series(y_train).reset_index(drop=True)
        y_val = pd.Series(y_val).reset_index(drop=True)

        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train lengths do not match.")

        if len(X_val) != len(y_val):
            raise ValueError("X_val and y_val lengths do not match.")

        if y_train.isna().any() or y_val.isna().any():
            raise ValueError("Target values cannot contain missing values.")

        if y_train.nunique() < 2:
            raise ValueError("Training data must contain at least two classes.")

        if not set(y_val.unique()).issubset(set(y_train.unique())):
            raise ValueError(
                "Validation data contains classes absent from training data."
            )

    def _make_profile_state(self, X, y):
        """Build the 13 profile features, including target information."""

        profile_frame = X.copy(deep=True)

        target_name = "__autoclean_target__"
        while target_name in profile_frame.columns:
            target_name += "_"

        profile_frame[target_name] = np.asarray(y)

        profile = profile_dataset(
            profile_frame,
            target=target_name,
            task_type="classification",
            random_state=self.random_state,
        )

        return np.asarray(profile["state"], dtype=np.float32)

    @staticmethod
    def _prepare_evaluation_frame(df):
        """Make features compatible with the evaluation preprocessing pipeline."""

        result = df.copy(deep=True)
        result = result.replace([np.inf, -np.inf], np.nan)

        for column in result.columns:
            if not pd.api.types.is_numeric_dtype(result[column]):
                result[column] = result[column].map(
                    lambda value: np.nan if pd.isna(value) else str(value)
                )

        return result

    def _evaluate(self, X_train, y_train, X_val):
        """
        Fit a Random Forest on training data and evaluate on validation data.

        All imputers and encoders are fitted exclusively on training data.
        """

        train_frame = self._prepare_evaluation_frame(X_train)
        val_frame = self._prepare_evaluation_frame(X_val)

        numeric_columns = train_frame.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_columns = [
            column
            for column in train_frame.columns
            if column not in numeric_columns
        ]

        transformers = []

        if numeric_columns:
            numeric_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True,
                    ),
                )
            ])

            transformers.append(
                ("numeric", numeric_pipeline, numeric_columns)
            )

        if categorical_columns:
            categorical_pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__MISSING__",
                        keep_empty_features=True,
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ])

            transformers.append(
                ("categorical", categorical_pipeline, categorical_columns)
            )

        if not transformers:
            raise ValueError("No usable features remain for evaluation.")

        preprocessing = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

        classifier = RandomForestClassifier(
            n_estimators=60,
            random_state=self.random_state,
            class_weight="balanced_subsample",
            n_jobs=1,
        )

        model = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", classifier),
        ])

        model.fit(train_frame, y_train)

        predictions = model.predict(val_frame)

        validation_f1 = f1_score(
            self.original_y_val,
            predictions,
            average="macro",
            zero_division=0,
        )

        validation_auc = None

        try:
            probabilities = model.predict_proba(val_frame)
            classes = model.named_steps["classifier"].classes_

            if len(classes) == 2 and self.original_y_val.nunique() == 2:
                binary_targets = (
                    self.original_y_val == classes[1]
                ).astype(int)

                validation_auc = roc_auc_score(
                    binary_targets,
                    probabilities[:, 1],
                )

            elif len(classes) > 2:
                validation_auc = roc_auc_score(
                    self.original_y_val,
                    probabilities,
                    labels=classes,
                    multi_class="ovr",
                    average="macro",
                )

        except ValueError:
            validation_auc = None

        return float(validation_f1), validation_auc

    def _apply_action(self, action):
        """Apply one cleaning action to candidate datasets."""

        X_train = self._X_train.copy(deep=True)
        X_val = self._X_val.copy(deep=True)
        y_train = self._y_train.copy(deep=True)

        if action == CleaningAction.MEDIAN_IMPUTATION:
            has_missing = (
                X_train.isna().any().any()
                or X_val.isna().any().any()
            )

            if not has_missing:
                raise ValueError("No missing values available to impute.")

            transformer = DataFrameImputer(strategy="median")
            transformer.fit(X_train)

            X_train = transformer.transform(X_train)
            X_val = transformer.transform(X_val)

        elif action == CleaningAction.KNN_IMPUTATION:
            has_missing = (
                X_train.isna().any().any()
                or X_val.isna().any().any()
            )

            if not has_missing:
                raise ValueError("No missing values available to impute.")

            transformer = DataFrameImputer(
                strategy="knn",
                n_neighbors=5,
            )

            transformer.fit(X_train)

            X_train = transformer.transform(X_train)
            X_val = transformer.transform(X_val)

        elif action == CleaningAction.IQR_CLIPPING:
            if not X_train.select_dtypes(include="number").columns.tolist():
                raise ValueError("No numerical columns available for clipping.")

            transformer = OutlierHandler(method="iqr")
            transformer.fit(X_train)

            new_train = transformer.transform(X_train)
            new_val = transformer.transform(X_val)

            if new_train.equals(X_train) and new_val.equals(X_val):
                raise ValueError("IQR clipping did not change any values.")

            X_train, X_val = new_train, new_val

        elif action == CleaningAction.POWER_TRANSFORM:
            transformer = FeatureEngineer(method="yeo_johnson")
            transformer.fit(X_train)

            X_train = transformer.transform(X_train)
            X_val = transformer.transform(X_val)

        elif action == CleaningAction.POLYNOMIAL_FEATURES:
            transformer = FeatureEngineer(
                method="polynomial",
                degree=2,
                include_bias=False,
            )

            transformer.fit(X_train)

            new_train = transformer.transform(X_train)
            new_val = transformer.transform(X_val)

            if new_train.shape[1] > self.max_features:
                raise ValueError(
                    f"Polynomial expansion exceeds the {self.max_features}-"
                    "feature limit."
                )

            X_train, X_val = new_train, new_val

        elif action == CleaningAction.SMOTE_BALANCING:
            target_name = "__autoclean_target__"

            while target_name in X_train.columns:
                target_name += "_"

            training_frame = X_train.copy(deep=True)
            training_frame[target_name] = y_train.to_numpy()

            balancer = ClassBalancer(
                target=target_name,
                random_state=self.random_state,
            )

            resampled = balancer.fit_resample(training_frame)

            y_train = resampled.pop(target_name).reset_index(drop=True)
            X_train = resampled.reset_index(drop=True)

            # Validation data is deliberately not resampled.

        elif action == CleaningAction.MISSING_INDICATOR:
            missing_columns = [
                column
                for column in X_train.columns
                if X_train[column].isna().any()
            ]

            if not missing_columns:
                raise ValueError(
                    "No training columns contain missing values."
                )

            for column in missing_columns:
                indicator_name = f"{column}__missing"
                suffix = 1

                while indicator_name in X_train.columns:
                    indicator_name = f"{column}__missing_{suffix}"
                    suffix += 1

                X_train[indicator_name] = (
                    X_train[column].isna().astype(np.int8)
                )

                X_val[indicator_name] = (
                    X_val[column].isna().astype(np.int8)
                )

        elif action == CleaningAction.DROP_HIGH_MISSING:
            missing_ratios = X_train.isna().mean()
            drop_columns = missing_ratios[
                missing_ratios > self.missing_threshold
            ].index.tolist()

            if not drop_columns:
                raise ValueError(
                    "No features exceed the missing-value threshold."
                )

            if len(drop_columns) >= X_train.shape[1]:
                raise ValueError("Cannot remove every feature.")

            X_train = X_train.drop(columns=drop_columns)
            X_val = X_val.drop(columns=drop_columns)

        elif action == CleaningAction.CORRELATION_REDUCTION:
            numeric = X_train.select_dtypes(include="number")

            if numeric.shape[1] < 2:
                raise ValueError(
                    "At least two numerical columns are required."
                )

            correlation = numeric.corr().abs()

            upper = correlation.where(
                np.triu(
                    np.ones(correlation.shape),
                    k=1,
                ).astype(bool)
            )

            drop_columns = [
                column
                for column in upper.columns
                if (upper[column] > self.correlation_threshold).any()
            ]

            if not drop_columns:
                raise ValueError(
                    "No highly correlated features found."
                )

            if len(drop_columns) >= X_train.shape[1]:
                raise ValueError("Cannot remove every feature.")

            X_train = X_train.drop(columns=drop_columns)
            X_val = X_val.drop(columns=drop_columns)

        else:
            raise ValueError(f"Unsupported action: {action}")

        if X_train.empty or X_train.shape[1] == 0:
            raise ValueError("Action produced an empty feature dataset.")

        if list(X_train.columns) != list(X_val.columns):
            raise ValueError(
                "Action produced inconsistent training and validation columns."
            )

        return X_train, y_train, X_val

    def _get_observation(self):
        remaining_steps = self.max_steps - self._steps

        return build_state(
            profile_state=self._profile_state,
            action_history=self._action_history,
            remaining_steps=remaining_steps,
            max_steps=self.max_steps,
        )

    def reset(self, seed=None, options=None):
        """Reset the environment and restore the original training data."""

        super().reset(seed=seed)

        if seed is not None:
            self.action_space.seed(seed)

        self._X_train = self.original_X_train.copy(deep=True)
        self._X_val = self.original_X_val.copy(deep=True)
        self._y_train = self.original_y_train.copy(deep=True)

        self._steps = 0
        self._action_history = []
        self._episode_done = False

        self._profile_state = self._make_profile_state(
            self._X_train,
            self._y_train,
        )

        self._current_f1, self._current_auc = self._evaluate(
            self._X_train,
            self._y_train,
            self._X_val,
        )

        info = {
            "baseline_f1": self._current_f1,
            "validation_f1": self._current_f1,
            "validation_roc_auc": self._current_auc,
            "actions_executed": 0,
        }

        return self._get_observation(), info

    def step(self, action):
        """Execute an action and return the Gymnasium transition tuple."""

        if self._episode_done:
            raise RuntimeError(
                "Episode has ended. Call reset() before another step."
            )

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action value: {action}")

        action = CleaningAction(int(action))
        self._steps += 1

        previous_f1 = self._current_f1

        invalid_action = False
        repeated_action = False
        invalid_reason = None
        compute_cost = 0.0
        terminated = False
        action_succeeded = False

        if action == CleaningAction.STOP:
            self._action_history.append(action)
            terminated = True

        elif action in self._action_history:
            repeated_action = True
            invalid_reason = "Action has already been executed."

        else:
            try:
                candidate_train, candidate_y, candidate_val = (
                    self._apply_action(action)
                )

                candidate_profile = self._make_profile_state(
                    candidate_train,
                    candidate_y,
                )

                candidate_f1, candidate_auc = self._evaluate(
                    candidate_train,
                    candidate_y,
                    candidate_val,
                )

                # Commit only after transformation and evaluation succeed.
                self._X_train = candidate_train
                self._y_train = candidate_y
                self._X_val = candidate_val
                self._profile_state = candidate_profile

                self._current_f1 = candidate_f1
                self._current_auc = candidate_auc

                self._action_history.append(action)
                compute_cost = self.ACTION_COSTS[action]
                action_succeeded = True

            except Exception as error:
                invalid_action = True
                invalid_reason = str(error)

        redundancy = (
            float(np.clip(self._profile_state[5], 0.0, 1.0))
            if action_succeeded
            else 0.0
        )

        reward = calculate_reward(
            previous_f1=previous_f1,
            current_f1=self._current_f1,
            compute_cost=compute_cost,
            redundancy=redundancy,
            invalid_action=invalid_action,
            repeated_action=repeated_action,
        )

        truncated = self._steps >= self.max_steps and not terminated

        if terminated or truncated:
            self._episode_done = True

        observation = self._get_observation()

        info = {
            "action": get_action_name(action),
            "validation_f1": self._current_f1,
            "validation_roc_auc": self._current_auc,
            "actions_executed": len(self._action_history),
            "invalid_action": invalid_action,
            "repeated_action": repeated_action,
            "invalid_reason": invalid_reason,
            "steps": self._steps,
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info,
        )

    def close(self):
        """Release environment resources."""
        pass
