import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from precision_env import PrecisionReward

torch.set_num_threads(2)

env = Monitor(
    PrecisionReward(gym.make("LunarLander-v3"))
)

model = PPO.load(
    "models/icarus_ppo_extended",
    env=env,
    device="cpu",
    tensorboard_log="./logs/precision/"
)

checkpoint = CheckpointCallback(
    save_freq=100000,
    save_path="models/precision_checkpoints/",
    name_prefix="icarus_precision"
)

print("ICARUS V2: Precision training initiated.")

model.learn(
    total_timesteps=1000000,
    reset_num_timesteps=False,
    callback=checkpoint
)

model.save("models/icarus_precision")
env.close()

print("ICARUS V2: Precision training completed.")
