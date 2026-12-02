from __future__ import annotations

from pathlib import Path

import torch

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"

CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
TENSORBOARD_DIR = LOG_DIR / "tensorboard"
EVALUATION_DIR = LOG_DIR / "evaluation"
MONITOR_DIR = LOG_DIR / "monitor"


def train_dqn(
    env,
    eval_env=None,
    total_timesteps: int = 10_000,
    learning_rate: float = 1e-4,
    buffer_size: int = 50_000,
    batch_size: int = 64,
    learning_starts: int = 500,
    checkpoint_freq: int = 2_000,
    eval_freq: int = 2_000,
    seed: int = 42,
    device: str = "cuda",
    run_name: str = "autoclean_dqn",
):
    """
    Train a DQN agent for the AutoClean-RL environment.

    Args:
        env: Training Gymnasium environment.
        eval_env: Separate evaluation environment. Optional.
        total_timesteps: Total environment interactions.
        learning_rate: Neural network learning rate.
        buffer_size: Experience replay capacity.
        batch_size: Training batch size.
        learning_starts: Steps before gradient updates begin.
        checkpoint_freq: Steps between model checkpoints.
        eval_freq: Steps between evaluation runs.
        seed: Random seed.
        device: PyTorch device, normally 'cuda'.
        run_name: Name used for saved models and logs.

    Returns:
        Trained Stable-Baselines3 DQN model.
    """

    if total_timesteps < 1:
        raise ValueError("total_timesteps must be positive.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if buffer_size < 1 or batch_size < 1:
        raise ValueError("buffer_size and batch_size must be positive.")

    if learning_starts < 0:
        raise ValueError("learning_starts cannot be negative.")

    if checkpoint_freq < 1 or eval_freq < 1:
        raise ValueError("Checkpoint and evaluation frequencies must be positive.")

    if not run_name or not run_name.strip():
        raise ValueError("run_name cannot be empty.")

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but no CUDA-compatible GPU is available."
        )

    # Create all project storage directories on D:.
    for directory in (
        MODEL_DIR,
        CHECKPOINT_DIR,
        LOG_DIR,
        TENSORBOARD_DIR,
        EVALUATION_DIR,
        MONITOR_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    # Record training episodes and rewards.
    monitored_env = Monitor(
        env,
        filename=str(MONITOR_DIR / f"{run_name}_train"),
    )

    # Periodic model checkpoints.
    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,
        save_path=str(CHECKPOINT_DIR),
        name_prefix=run_name,
        save_replay_buffer=True,
        save_vecnormalize=False,
    )

    callbacks = [checkpoint_callback]

    # Evaluate on a separate environment when provided.
    monitored_eval_env = None

    if eval_env is not None:
        monitored_eval_env = Monitor(
            eval_env,
            filename=str(MONITOR_DIR / f"{run_name}_eval"),
        )

        evaluation_callback = EvalCallback(
            monitored_eval_env,
            best_model_save_path=str(MODEL_DIR / "best"),
            log_path=str(EVALUATION_DIR / run_name),
            eval_freq=eval_freq,
            n_eval_episodes=5,
            deterministic=True,
            render=False,
        )

        callbacks.append(evaluation_callback)

    callback = CallbackList(callbacks)

    policy_kwargs = {
        "net_arch": [128, 128],
    }

    model = DQN(
        policy="MlpPolicy",
        env=monitored_env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        batch_size=batch_size,
        tau=1.0,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.30,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(TENSORBOARD_DIR),
        verbose=1,
        seed=seed,
        device=device,
    )

    print("\n========== AUTO CLEAN DQN TRAINING ==========")
    print("Device:", model.device)
    print("GPU:", torch.cuda.get_device_name(0)
          if str(model.device).startswith("cuda") else "CPU")
    print("Total timesteps:", total_timesteps)
    print("Learning rate:", learning_rate)
    print("Replay buffer:", buffer_size)
    print("Batch size:", batch_size)
    print("Evaluation enabled:", eval_env is not None)
    print("=============================================\n")

    final_model_path = MODEL_DIR / f"{run_name}_final"

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            tb_log_name=run_name,
            progress_bar=False,
        )

        model.save(str(final_model_path))

    finally:
        monitored_env.close()

        if monitored_eval_env is not None:
            monitored_eval_env.close()

    print("\n========== TRAINING COMPLETE ==========")
    print("Final model:", final_model_path.with_suffix(".zip"))
    print("TensorBoard logs:", TENSORBOARD_DIR)
    print("=======================================\n")

    return model
