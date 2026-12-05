import gymnasium as gym
import imageio.v2 as imageio

env = gym.make("LunarLander-v3", render_mode="rgb_array")
env.action_space.seed(42)
obs, info = env.reset(seed=42)
total_reward = 0

with imageio.get_writer("demos/untrained.mp4", fps=50) as video:
    video.append_data(env.render())

    for step in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        video.append_data(env.render())

        if terminated or truncated:
            break

env.close()

print(f"Total reward: {total_reward:.2f}")
print(f"Steps: {step + 1}")
print("Video saved: demos/untrained.mp4")
