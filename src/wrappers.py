"""
Observation preprocessing wrappers: frame-skip, resize, grayscale, frame-stack.

NOT MY WORK. Authored by Farin Soriano for the original team project
(https://github.com/Niraaf/super-mario-rl) and reproduced here verbatim, with
permission and credit, because the training scripts need it to run. See the
Credits section of the README.
"""

import gymnasium as gym
from gymnasium.wrappers import (
    GrayscaleObservation,
    ResizeObservation,
    FrameStackObservation,
)


class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = False
        truncated = False

        for _ in range(self._skip):
            # accumulate reward for every frame skipped
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            done = terminated or truncated
            if done:
                break

        return obs, total_reward, done, truncated, info


def apply_wrappers(env):
    """
    Applies standard Atari-style preprocessing.
    """
    # skip frames per decision
    env = SkipFrame(env, skip=4)

    # resize to 84x84
    env = ResizeObservation(env, shape=(84, 84))

    # grayscale conversion
    env = GrayscaleObservation(env)

    # stack last 4 frames to see movement
    env = FrameStackObservation(env, stack_size=4)

    return env
