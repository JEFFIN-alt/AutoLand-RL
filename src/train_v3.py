import gymnasium as gym
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from precision_env import PrecisionReward
from random_gravity import RandomGravity

torch.set_num_threads(2)

base_env = gym.make("LunarLander-v3")

random_env = RandomGravity(
    base_env,
    low=-11.5,
    high=-5.0,
    seed=2026
)

env = Monitor(
    PrecisionReward(random_env)
)

model = PPO.load(
    "models/icarus_precision",
    env=env,
    device="cpu",
    tensorboard_log="./logs/v3/"
)

checkpoint = CheckpointCallback(
    save_freq=100000,
    save_path="models/v3_checkpoints/",
    name_prefix="icarus_v3"
)

print("====================================")
print("ICARUS V3: ADAPTIVE GRAVITY TRAINING")
print("====================================")
print("Gravity range: -11.5 to -5.0")
print("Training steps: 500,000")
print("Device: CPU")
print("Starting model: ICARUS V2 Precision")

model.learn(
    total_timesteps=500000,
    reset_num_timesteps=False,
    callback=checkpoint
)

model.save("models/icarus_v3_gravity")

env.close()

print("\nICARUS V3: TRAINING COMPLETED")
print("Saved: models/icarus_v3_gravity.zip")
