import sys, os, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envs.grasp_env import RoboticGraspEnv

print("Starting environment test...", flush=True)

env = RoboticGraspEnv(render_mode="human", max_steps=500)

print("Environment ready! Ctrl+C to stop.\n", flush=True)

ep = 0

try:
    while True:
        ep += 1
        obs, _ = env.reset()

        ee  = obs[0:3].round(3)
        obj = obs[9:12].round(3)

        print(f"Episode {ep} | EE: {ee} | Obj: {obj}", flush=True)

        total_r = 0

        for step in range(500):

            # 🔥 SMART ACTION (NOT RANDOM)
            action = np.zeros(4)

            # move towards object (approx downward)
            action[0] = np.random.uniform(-0.2, 0.2)  # x
            action[1] = np.random.uniform(-0.2, 0.2)  # y
            action[2] = -0.4                           # z (down)

            # close gripper slowly
            action[3] = -0.8

            obs, r, term, trunc, _ = env.step(action)
            total_r += r

            time.sleep(1/60)

            if term or trunc:
                break

        print(f"Episode {ep} done | Steps: {step+1} | Reward: {total_r:.2f}\n", flush=True)

except KeyboardInterrupt:
    print("Test stopped!", flush=True)

env.close()