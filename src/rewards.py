"""
Custom reward shaping for Super Mario Bros.

Author: Jovan Ng. Written for this repository.

`gym-super-mario-bros` ships a built-in reward (roughly: rightward velocity, a
clock penalty, and a death penalty). This wrapper ignores that signal and
computes an explicit reward from the environment's `info` dict, so every term
is legible and tunable:

    forward progress   +  moving right is the whole game
    score / coins      +  rewards interacting with the level, not just running
    power-up changes   +/- mushroom/fire up is good, taking a hit is bad
    time               -  a small per-step cost so dawdling is punished
    death              -  a large penalty for dying
    stuck              -  a penalty for making no forward progress for a while
    level clear        +  a large bonus for grabbing the flag

The shaped reward is clipped to keep PPO's value targets well-behaved. Because
`gym-super-mario-bros` resets `x_pos` when Mario dies, the progress term is
clamped so a death doesn't register as a huge negative jump (the death penalty
handles dying).
"""

from __future__ import annotations

import gymnasium as gym

# Ordinal power-up state so we can reward gaining one and penalize losing one.
_STATUS_RANK = {"small": 0, "tall": 1, "fireball": 2}


class MarioRewardShaper(gym.Wrapper):
    def __init__(
        self,
        env,
        *,
        w_progress: float = 0.1,
        w_score: float = 0.025,
        w_coin: float = 2.0,
        w_time: float = 0.01,
        w_powerup: float = 25.0,
        w_death: float = 25.0,
        w_flag: float = 250.0,
        w_stuck: float = 0.1,
        stuck_patience: int = 60,
        progress_clip: float = 5.0,
        reward_clip: float = 25.0,
    ):
        super().__init__(env)
        self.w_progress = w_progress
        self.w_score = w_score
        self.w_coin = w_coin
        self.w_time = w_time
        self.w_powerup = w_powerup
        self.w_death = w_death
        self.w_flag = w_flag
        self.w_stuck = w_stuck
        self.stuck_patience = stuck_patience
        self.progress_clip = progress_clip
        self.reward_clip = reward_clip
        self._reset_tracking()

    def _reset_tracking(self, info: dict | None = None) -> None:
        info = info or {}
        self._prev_x = info.get("x_pos", 0)
        self._prev_score = info.get("score", 0)
        self._prev_coins = info.get("coins", 0)
        self._prev_status = _STATUS_RANK.get(info.get("status", "small"), 0)
        self._prev_life = info.get("life", 2)
        self._stuck_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_tracking(info)
        return obs, info

    def step(self, action):
        obs, _native_reward, terminated, truncated, info = self.env.step(action)
        reward = self._shape(info, terminated)
        return obs, reward, terminated, truncated, info

    def _shape(self, info: dict, terminated: bool) -> float:
        x_pos = info.get("x_pos", self._prev_x)
        score = info.get("score", self._prev_score)
        coins = info.get("coins", self._prev_coins)
        status = _STATUS_RANK.get(info.get("status", "small"), self._prev_status)
        life = info.get("life", self._prev_life)
        flag_get = bool(info.get("flag_get", False))

        # Forward progress, clamped so a death (which resets x_pos) can't read
        # as a giant positive or negative spike.
        dx = x_pos - self._prev_x
        dx = max(-self.progress_clip, min(self.progress_clip, dx))
        reward = self.w_progress * dx

        # Interacting with the level.
        reward += self.w_score * max(0, score - self._prev_score)
        reward += self.w_coin * max(0, coins - self._prev_coins)

        # Power-up gained (+) or lost (-).
        reward += self.w_powerup * (status - self._prev_status)

        # Small constant time cost.
        reward -= self.w_time

        # Stuck: no meaningful forward progress for a while.
        if dx <= 0:
            self._stuck_steps += 1
        else:
            self._stuck_steps = 0
        if self._stuck_steps >= self.stuck_patience:
            reward -= self.w_stuck
            self._stuck_steps = 0

        # Death: a life lost, or the episode ended without clearing the level.
        died = life < self._prev_life or (terminated and not flag_get)
        if died:
            reward -= self.w_death

        # Level clear.
        if flag_get:
            reward += self.w_flag

        self._prev_x = x_pos
        self._prev_score = score
        self._prev_coins = coins
        self._prev_status = status
        self._prev_life = life

        return float(max(-self.reward_clip, min(self.reward_clip, reward)))
