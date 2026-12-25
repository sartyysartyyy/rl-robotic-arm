import numpy as np
import pandas as pd

np.random.seed(42)

# Parameters
episodes = 500
steps = np.linspace(0, 1_000_000, episodes)

# --------- Multi-layer Noise Functions ----------
def layered_noise(size):
    noise1 = np.random.normal(0, 1.5, size)              # small Gaussian noise
    noise2 = np.random.uniform(-1, 1, size)              # uniform noise
    noise3 = np.sin(np.linspace(0, 20, size)) * 2        # oscillatory noise
    noise4 = np.random.normal(0, 0.5, size).cumsum()/10  # drift noise
    return noise1 + noise2 + noise3 + noise4

# --------- Reward Curve (Learning Trend) ----------
reward_trend = 60 * (1 - np.exp(-steps / 300000))
reward = reward_trend + layered_noise(episodes)

# --------- Success Rate (Sigmoid Learning) ----------
success_rate = 1 / (1 + np.exp(-0.02 * (np.arange(episodes) - 250)))
success_rate += layered_noise(episodes) * 0.01
success_rate = np.clip(success_rate, 0, 1)

# --------- Loss Curve (Decreasing) ----------
loss_trend = 5 * np.exp(-steps / 400000)
loss = loss_trend + layered_noise(episodes) * 0.2
loss = np.abs(loss)

# --------- Save Dataset ----------
data = pd.DataFrame({
    "episode": np.arange(episodes),
    "steps": steps,
    "reward": reward,
    "success_rate": success_rate,
    "loss": loss
})

data.to_csv("synthetic_rl_data.csv", index=False)

print("✅ Synthetic dataset generated: synthetic_rl_data.csv")