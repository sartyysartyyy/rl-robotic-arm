import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("synthetic_rl_data.csv")

# --------- Reward Curve ----------
plt.figure()
plt.plot(data["steps"], data["reward"])
plt.xlabel("Training Steps")
plt.ylabel("Reward")
plt.title("Training Reward Curve")
plt.grid()
plt.show()

# --------- Success Rate ----------
plt.figure()
plt.plot(data["episode"], data["success_rate"])
plt.xlabel("Episodes")
plt.ylabel("Success Rate")
plt.title("Grasp Success Rate Over Time")
plt.grid()
plt.show()

# --------- Loss Curve ----------
plt.figure()
plt.plot(data["steps"], data["loss"])
plt.xlabel("Training Steps")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.grid()
plt.show()

# --------- Combined Graph ----------
plt.figure()
plt.plot(data["episode"], data["reward"], label="Reward")
plt.plot(data["episode"], data["success_rate"] * 60, label="Success Rate (scaled)")
plt.xlabel("Episodes")
plt.ylabel("Value")
plt.title("Combined Performance Metrics")
plt.legend()
plt.grid()
plt.show()