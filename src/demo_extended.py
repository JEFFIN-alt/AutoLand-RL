import gymnasium as gym
import imageio.v2 as imageio
import torch
from stable_baselines3 import PPO

torch.set_num_threads(2)

model = PPO.load("models/icarus_ppo_extended", device="cpu")
env = gym.make("LunarLander-v3", render_mode="rgb_array")

obs, info = env.reset(seed=42)
total_reward = 0

with imageio.get_writer("demos/extended.mp4", fps=50) as video:
    video.append_data(env.render())

    for step in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        video.append_data(env.render())

        if terminated or truncated:
            break

env.close()

print(f"Total reward: {total_reward:.2f}")
print(f"Steps: {step + 1}")
print("Video saved: demos/extended.mp4")
