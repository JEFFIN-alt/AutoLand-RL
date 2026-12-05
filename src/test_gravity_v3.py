import gymnasium as gym
import numpy as np
import torch
import json

from stable_baselines3 import PPO

torch.set_num_threads(2)

MODEL = "models/icarus_v3_gravity"
GRAVITIES = [-5.0, -10.0, -11.5]
EPISODES = 100
SEED_START = 3000

model = PPO.load(MODEL, device="cpu")
report = {}

for gravity in GRAVITIES:
    env = gym.make(
        "LunarLander-v3",
        gravity=gravity
    )

    records = []

    print(f"\nTesting gravity = {gravity}")

    for episode in range(EPISODES):
        obs, _ = env.reset(seed=SEED_START + episode)

        total_reward = 0.0
        steps = 0

        while True:
            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            if terminated or truncated:
                sim = env.unwrapped

                landed = bool(
                    terminated and reward == 100
                )

                legs_inside = all(
                    sim.helipad_x1 <= leg.position.x <= sim.helipad_x2
                    for leg in sim.legs
                )

                both_legs = all(
                    leg.ground_contact
                    for leg in sim.legs
                )

                angle = abs(
                    ((np.degrees(sim.lander.angle) + 180) % 360) - 180
                )

                precise = bool(
                    landed
                    and legs_inside
                    and both_legs
                    and angle <= 10
                )

                records.append({
                    "reward": float(total_reward),
                    "landed": landed,
                    "precise": precise,
                    "timeout": bool(truncated and not terminated),
                    "steps": steps
                })

                break

    report[str(gravity)] = {
        "episodes": EPISODES,
        "landings": sum(r["landed"] for r in records),
        "precision_landings": sum(r["precise"] for r in records),
        "timeouts": sum(r["timeout"] for r in records),
        "failures": sum(
            not r["landed"] and not r["timeout"]
            for r in records
        ),
        "mean_reward": float(np.mean([
            r["reward"] for r in records
        ]))
    }

    env.close()

print("\n===== ICARUS GRAVITY GENERALIZATION =====")
print(json.dumps(report, indent=4))

with open("results/gravity_v3_generalization.json", "w") as f:
    json.dump(report, f, indent=4)
