"""
CNN-LSTM (recurrent) PPO training for Super Mario Bros, using RecurrentPPO from
SB3-Contrib.

Author: Jovan Ng. My own implementation, written for this repository. A CNN
extracts features from each stacked-frame observation and an LSTM carries hidden
state across timesteps, giving the policy short-term temporal memory that a
plain feed-forward CNN lacks (useful for momentum, enemies moving off-screen,
and jump arcs). The team project's separate recurrent experiments were Farin
Soriano's work; this is not that code (see the README Credits).

Run:
    python -m src.train_lstm
"""

import os
import time

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    CallbackList,
)

from .env import make_env

# RecurrentPPO carries LSTM state per environment, so keep the env count modest.
NUM_ENVS = 8
TOTAL_TIMESTEPS = 1_000_000
MODELS_DIR = "./models/"
LOGS_DIR = "./logs/"


class SaveVecNormalizeCallback(BaseCallback):
    """Save VecNormalize running stats alongside each model checkpoint."""

    def __init__(self, save_freq, save_path, name_prefix, vec_env, verbose=0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix
        self.vec_env = vec_env

    def _on_step(self):
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(
                self.save_path,
                f"{self.name_prefix}_{self.num_timesteps}_steps_vecnorm.pkl",
            )
            self.vec_env.save(path)
            print(f"VecNormalize stats saved to {path}")
        return True


def main():
    timestamp = time.strftime("%m%d_%H%M")
    run_name = f"mario_lstm_{timestamp}"
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(NUM_ENVS)])
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    model = RecurrentPPO(
        "CnnLstmPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=512,
        batch_size=256,     # must divide n_steps * n_envs; larger suits recurrence
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        tensorboard_log=LOGS_DIR,
        policy_kwargs=dict(
            lstm_hidden_size=256,
            n_lstm_layers=1,
            enable_critic_lstm=True,
        ),
        device="auto",
    )

    callbacks = CallbackList([
        CheckpointCallback(save_freq=50_000, save_path=MODELS_DIR, name_prefix=run_name),
        SaveVecNormalizeCallback(save_freq=50_000, save_path=MODELS_DIR,
                                 name_prefix=run_name, vec_env=env),
    ])

    print("-" * 42)
    print(f"  Run name:      {run_name}  (CNN-LSTM / RecurrentPPO)")
    print(f"  Num envs:      {NUM_ENVS}")
    print(f"  Total steps:   {TOTAL_TIMESTEPS:,}")
    print("-" * 42)

    try:
        model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callbacks)
        final_path = os.path.join(MODELS_DIR, f"{run_name}_final")
        model.save(final_path)
        env.save(os.path.join(MODELS_DIR, f"{run_name}_final_vecnorm.pkl"))
        print(f"Training finished. Saved to {final_path}.zip")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        final_path = os.path.join(MODELS_DIR, f"{run_name}_interrupted")
        model.save(final_path)
        env.save(os.path.join(MODELS_DIR, f"{run_name}_interrupted_vecnorm.pkl"))
        print(f"Saved partial model to {final_path}.zip")


if __name__ == "__main__":
    main()
