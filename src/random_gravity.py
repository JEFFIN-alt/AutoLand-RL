import gymnasium as gym
import numpy as np


class RandomGravity(gym.Wrapper):
    """Select a different gravity at the start of each episode."""

    def __init__(self, env, low=-11.5, high=-5.0, seed=2026):
        super().__init__(env)

        if not (-12.0 < low < high < 0.0):
            raise ValueError("Gravity range must satisfy -12 < low < high < 0")

        self.low = low
        self.high = high
        self.rng = np.random.default_rng(seed)
        self.current_gravity = None

    def reset(self, **kwargs):
        self.current_gravity = float(
            self.rng.uniform(self.low, self.high)
        )

        # LunarLander creates a new physics world during reset.
        self.env.unwrapped.gravity = self.current_gravity

        obs, info = self.env.reset(**kwargs)

        info["gravity"] = self.current_gravity
        return obs, info
