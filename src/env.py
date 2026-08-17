"""
Environment factory for Super Mario Bros, wired for Stable-Baselines3.

Author: Jovan Ng. The base-env plumbing (gym-super-mario-bros + JoypadSpace +
Shimmy legacy-Gym compatibility) follows the setup I co-authored with Farin
Soriano in the team project's `train_cnn.py`; the observation preprocessing it
calls (`apply_wrappers`) is Farin's (see `src/wrappers.py`). The reward shaping
(`MarioRewardShaper`) is mine.

Wrapper order matters: the reward shaper sits closest to the base env so that
`SkipFrame` (inside `apply_wrappers`) accumulates the *shaped* per-frame reward.
"""

from __future__ import annotations

from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
from shimmy.openai_gym_compatibility import GymV21CompatibilityV0
from stable_baselines3.common.monitor import Monitor

from .rewards import MarioRewardShaper
from .wrappers import apply_wrappers


def make_env(world: int = 1, stage: int = 1, shape_reward: bool = True,
             render_mode: str | None = None, monitor: bool = True):
    """Return a thunk that builds a fully wrapped env (for SB3 vec envs)."""

    def _init():
        env = SuperMarioBrosEnv(rom_mode="vanilla", lost_levels=False,
                                target=(world, stage))
        env = JoypadSpace(env, SIMPLE_MOVEMENT)
        env = GymV21CompatibilityV0(env=env, render_mode=render_mode)
        if shape_reward:
            env = MarioRewardShaper(env)
        env = apply_wrappers(env)
        if monitor:
            env = Monitor(env)
        return env

    return _init
