import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stable_baselines3 import SAC
from envs.grasp_env import RoboticGraspEnv

MODEL_PATH = "models/best/best_model"


def main():
    print("Starting model evaluation...\n", flush=True)

    env = RoboticGraspEnv(render_mode="human", max_steps=500)

    try:
        model = SAC.load(MODEL_PATH, env=env)
        print(f"Model loaded from {MODEL_PATH}\n", flush=True)
    except FileNotFoundError:
        print(f"❌ Model not found at: {MODEL_PATH}")
        env.close()
        sys.exit(1)

    ep = 0
    success = 0

    try:
        while True:
            ep += 1
            obs, _ = env.reset()

            total_reward = 0
            done = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)

                total_reward += reward
                done = terminated or truncated
                
                time.sleep(1 / 60)

            # =========================
            # ✅ ROBUST SUCCESS CHECK
            # =========================

            # ✅ Object position (correct)
            obj_pos, _ = env._get_obj_state()
            obj_z = obj_pos[2]
            lifted = obj_z > env.TABLE_HEIGHT + 0.05
            grasped = env.is_grasped()

            stable_lift = obj_z > env.TABLE_HEIGHT + 0.08  # extra safety check

            success_flag = lifted and grasped and stable_lift

            if success_flag:
                success += 1
                status = "✅ SUCCESS"
            else:
                status = "❌ FAIL"

            print(
                f"Episode {ep} | {status} | "
                f"Reward: {total_reward:.2f} | "
                f"Success Rate: {success}/{ep}",
                flush=True
            )

    except KeyboardInterrupt:
        print("\nStopped by user.")
        print(f"Final Success Rate: {success}/{ep}")

    env.close()


if __name__ == "__main__":
    main()