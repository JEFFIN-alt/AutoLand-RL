import gymnasium as gym
import numpy as np
import torch
import json
from stable_baselines3 import PPO

torch.set_num_threads(2)

model = PPO.load("models/icarus_ppo_extended", device="cpu")
env = gym.make("LunarLander-v3")

results = []
for episode in range(100):
    seed = 2000 + episode
    obs, _ = env.reset(seed=seed)
    total_reward = 0
    steps = 0
    engine_actions = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        obs, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward
        steps += 1
        engine_actions += int(action != 0)

        if terminated or truncated:
            sim = env.unwrapped

            landed = bool(terminated and reward == 100)
            left, right = sim.helipad_x1, sim.helipad_x2

            legs_inside = all(
                left <= leg.position.x <= right
                for leg in sim.legs
            )

            angle = abs(float(np.degrees(sim.lander.angle)))
            angle = abs((angle + 180) % 360 - 180)

            both_legs = all(
                leg.ground_contact for leg in sim.legs
            )

            precise = bool(
                landed and legs_inside and both_legs
                and angle <= 10
            )

            result = {
                "seed": seed,
                "reward": float(total_reward),
                "landed": landed,
                "precise": precise,
                "timeout": bool(truncated and not terminated),
                "angle_degrees": angle,
                "center_error": float(abs(
                    sim.lander.position.x - (left + right) / 2
                )),
                "steps": steps,
                "engine_actions": engine_actions
            }

            results.append(result)

            status = (
                "PRECISE" if precise else
                "LANDED" if landed else
                "TIMEOUT" if result["timeout"] else
                "FAILED"
            )

            print(f"Attempt {episode+1:03d}: {status} | Reward: {total_reward:.2f}")
            break

env.close()

summary = {
    "episodes": len(results),
    "successful_landings": sum(r["landed"] for r in results),
    "precision_landings": sum(r["precise"] for r in results),
    "timeouts": sum(r["timeout"] for r in results),
    "failures": sum(
        not r["landed"] and not r["timeout"] for r in results
    ),
    "mean_reward": float(np.mean([r["reward"] for r in results])),
    "mean_center_error": float(np.mean([r["center_error"] for r in results])),
    "mean_engine_actions": float(np.mean([r["engine_actions"] for r in results]))
}

print("\n===== ICARUS PRECISION EVALUATION =====")
print(json.dumps(summary, indent=4))

with open("results/precision_baseline.json", "w") as f:
    json.dump({"summary": summary, "episodes": results}, f, indent=4)
