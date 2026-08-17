"""
CNN PPO training for Super Mario Bros.

Author: Jovan Ng, co-authored with Farin Soriano. This is adapted from the team
project's `train_cnn.py`, of which roughly half the lines are mine (git blame:
~60/111). Refactored here to use the shared env factory in `src/env.py` (which
adds my reward shaping) and tidied for this repo. See the README Credits.

Run:
    python -m src.train_cnn
"""

import os
import time

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    CallbackList,
)

from .env import make_env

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
    run_name = f"mario_cnn_{timestamp}"
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(NUM_ENVS)])
    # Normalize the shaped reward (not observations — the CNN handles raw pixels).
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    model = PPO(
        "CnnPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=512,        # 512 steps * 8 envs = 4096 transitions per update
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,      # entropy bonus to keep exploring
        tensorboard_log=LOGS_DIR,
        device="auto",
    )

    callbacks = CallbackList([
        CheckpointCallback(save_freq=50_000, save_path=MODELS_DIR, name_prefix=run_name),
        SaveVecNormalizeCallback(save_freq=50_000, save_path=MODELS_DIR,
                                 name_prefix=run_name, vec_env=env),
    ])

    print("-" * 42)
    print(f"  Run name:      {run_name}")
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
