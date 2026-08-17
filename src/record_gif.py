"""
Record a GIF of a trained agent playing a level.

Author: Jovan Ng, co-authored with Farin Soriano. Adapted from the team
project's `record_gif_cnn.py` (Farin's, with my edits), extended here to load
either the CNN (PPO) or the CNN-LSTM (RecurrentPPO) model and to use the shared
env factory. See the README Credits.

Run:
    python -m src.record_gif models/mario_cnn_..._final --algo cnn --level 1-1
    python -m src.record_gif models/mario_lstm_..._final --algo lstm --level 1-1
"""

import argparse
import os

import numpy as np
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .env import make_env

REPLAYS_DIR = "./replays/"


def main():
    parser = argparse.ArgumentParser(description="Record a GIF from a trained model.")
    parser.add_argument("model_path", help="Path to the model .zip (without extension is fine)")
    parser.add_argument("--algo", choices=["cnn", "lstm"], default="cnn")
    parser.add_argument("--level", default="1-1", help="Level, e.g. 1-1, 1-2, 2-1")
    parser.add_argument("--frames", type=int, default=2000)
    args = parser.parse_args()

    model_path = args.model_path[:-4] if args.model_path.endswith(".zip") else args.model_path
    if not os.path.exists(model_path + ".zip"):
        raise SystemExit(f"Could not find model at {model_path}.zip")

    try:
        world, stage = map(int, args.level.split("-"))
    except ValueError:
        raise SystemExit(f"Invalid level '{args.level}'. Use e.g. 1-1.")

    # Shape_reward off for playback: we only need to watch behavior, not score it.
    env = DummyVecEnv([make_env(world=world, stage=stage, shape_reward=False,
                                render_mode="rgb_array", monitor=False)])

    vecnorm_path = model_path + "_vecnorm.pkl"
    if os.path.exists(vecnorm_path):
        env = VecNormalize.load(vecnorm_path, env)
        env.training = False
        env.norm_reward = False

    if args.algo == "lstm":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(model_path)
    else:
        model = PPO.load(model_path)

    print(f"Recording {args.frames} frames on world {world}-{stage}...")
    frames = []
    obs = env.reset()
    lstm_states = None
    episode_start = np.ones((1,), dtype=bool)

    for _ in range(args.frames):
        if args.algo == "lstm":
            action, lstm_states = model.predict(
                obs, state=lstm_states, episode_start=episode_start, deterministic=True
            )
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, _reward, done, _info = env.step(action)
        episode_start = done

        screen = env.render()
        if screen is not None and len(screen.shape) == 4:
            screen = screen[0]
        if screen is not None:
            frames.append(Image.fromarray(screen))

        if done:
            obs = env.reset()
            lstm_states = None
            episode_start = np.ones((1,), dtype=bool)

    os.makedirs(REPLAYS_DIR, exist_ok=True)
    name = os.path.basename(model_path)
    save_path = os.path.join(REPLAYS_DIR, f"{name}_world{world}-{stage}.gif")
    frames[0].save(save_path, save_all=True, append_images=frames[1:], duration=66, loop=0)
    print(f"Saved {save_path}")


if __name__ == "__main__":
    main()
