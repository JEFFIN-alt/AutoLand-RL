import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

torch.set_num_threads(2)

env = Monitor(gym.make("LunarLander-v3"))

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    verbose=1,
    device="cpu",
    seed=42,
    tensorboard_log="./logs/"
)

checkpoint = CheckpointCallback(
    save_freq=50000,
    save_path="./models/checkpoints/",
    name_prefix="icarus"
)

print("ICARUS: Training initiated.")

model.learn(
    total_timesteps=500000,
    callback=checkpoint
)

model.save("models/icarus_ppo")
env.close()

print("ICARUS: Training completed.")
