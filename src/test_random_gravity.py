import gymnasium as gym
from random_gravity import RandomGravity

env = RandomGravity(gym.make("LunarLander-v3"))

print("\n===== ICARUS GRAVITY VERIFICATION =====")

values = []

for episode in range(10):
    obs, info = env.reset()

    configured = info["gravity"]
    actual = env.unwrapped.world.gravity.y

    assert -11.5 <= configured <= -5.0
    assert abs(actual - configured) < 0.0001

    values.append(configured)

    print(
        f"Episode {episode + 1:02d} | "
        f"Gravity: {configured:.3f} | "
        f"Physics world: {actual:.3f}"
    )

assert len(set(values)) > 1

env.close()

print("\nSUCCESS: Random gravity is working correctly.")
