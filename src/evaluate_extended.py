import gymnasium as gym
import numpy as np
import torch
import json
from stable_baselines3 import PPO

torch.set_num_threads(2)

model = PPO.load("models/icarus_ppo_extended", device="cpu")
env = gym.make("LunarLander-v3")

rewards = []
landings = 0
failures = 0
timeouts = 0
target_landings = 0

for episode in range(100):
    obs, _ = env.reset(seed=1000 + episode)
    total_reward = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated or truncated:
            if terminated and reward == 100:
                landings += 1
                if abs(obs[0]) <= 0.2 and obs[6] and obs[7]:
                    target_landings += 1
                status = "LANDED"
            elif terminated:
                failures += 1
                status = "FAILED"
            else:
                timeouts += 1
                status = "TIMEOUT"
            break

    rewards.append(total_reward)
    print(f"Attempt {episode+1:03d}: {status} | Reward: {total_reward:.2f}")

env.close()

results = {
    "episodes": 100,
    "landings": landings,
    "target_landings_approx": target_landings,
    "failures": failures,
    "timeouts": timeouts,
    "mean_reward": float(np.mean(rewards)),
    "reward_std": float(np.std(rewards)),
    "best_reward": float(np.max(rewards)),
    "worst_reward": float(np.min(rewards))
}

print("\n===== ICARUS EVALUATION =====")
print(json.dumps(results, indent=4))

with open("results/extended_evaluation.json", "w") as f:
    json.dump(results, f, indent=4)
