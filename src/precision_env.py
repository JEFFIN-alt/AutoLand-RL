import gymnasium as gym
import math

class PrecisionReward(gym.Wrapper):

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous_error = abs(float(obs[0]))
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        sim = self.env.unwrapped
        error = abs(float(obs[0]))
        angle = abs(float(obs[4]))

        # Encourage movement towards landing centre
        reward += 5.0 * (self.previous_error - error)
        self.previous_error = error

        # Discourage unnecessary hovering
        reward -= 0.03

        # Encourage stable approach near the ground
        if obs[1] < 0.4:
            reward -= 0.15 * error
            reward -= 0.10 * angle
            reward -= 0.10 * abs(float(obs[2]))

        # Evaluate terminal landing precision
        if terminated and reward is not None:
            left = sim.helipad_x1
            right = sim.helipad_x2

            legs_inside = all(
                left <= leg.position.x <= right
                for leg in sim.legs
            )

            both_legs = all(
                leg.ground_contact for leg in sim.legs
            )

            tilt = abs(math.degrees(sim.lander.angle))
            tilt = abs((tilt + 180) % 360 - 180)

            if not sim.game_over and not sim.lander.awake:
                if legs_inside and both_legs and tilt <= 10:
                    reward += 150
                else:
                    reward -= 100

        if truncated and not terminated:
            reward -= 50

        return obs, reward, terminated, truncated, info
