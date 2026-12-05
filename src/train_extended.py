import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

torch.set_num_threads(2)

env = Monitor(gym.make("LunarLander-v3"))

model = PPO.load(
    "models/icarus_ppo",
    env=env,
    device="cpu",
    tensorboard_log="./logs/"
)

checkpoint = CheckpointCallback(
    save_freq=100000,
    save_path="models/extended_checkpoints/",
    name_prefix="icarus_extended"
)

print("ICARUS: Extended training initiated.")

model.learn(
    total_timesteps=1500000,
    reset_num_timesteps=False,
    callback=checkpoint
)

model.save("models/icarus_ppo_extended")
env.close()

print("ICARUS: Extended training completed.")
