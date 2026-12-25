# 🤖 Robotic Grasp RL

Train a **Franka Panda** robotic arm to grasp cubes 
using **PyBullet** + **Stable-Baselines3** (SAC / PPO).

---

## 📁 Project Structure

```
robotic_grasp_rl/
│
├── envs/
│   ├── __init__.py          ← exports RoboticGraspEnv
│   └── grasp_env.py         ← Custom Gym environment (PyBullet)
│
├── models/                  ← Created automatically during training
│   ├── best/
│   │   └── best_model.zip   ← Best checkpoint (by eval reward)
│   ├── sac_grasp_final.zip  ← Final model after training
│   └── tb_logs/             ← TensorBoard logs
│
├── train.py                 ← Training script (SAC or PPO)
├── enjoy.py                 ← Watch trained robot in PyBullet GUI
├── test_env.py              ← Sanity-check env (no training needed)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup (Conda — recommended)

```bash
# 1. Create environment
conda create -n grasp_rl python=3.10 -y
conda activate grasp_rl

# 2. Install PyBullet via conda-forge (avoids compile errors on Mac)
conda install -c conda-forge pybullet -y

# 3. Install remaining packages
pip install gymnasium stable-baselines3[extra] numpy tensorboard
```

---

## 🚀 Quick Start

### Step 1 — Test the environment first (see robot immediately!)
```bash
python test_env.py
```
A PyBullet 3D window opens. You'll see the Panda arm and a coloured
cube or sphere on the table. The robot moves randomly for 3 episodes.

### Step 2 — Train
```bash
# SAC (recommended — faster convergence)
python train.py --algo sac --steps 500000

# PPO with 4 parallel environments
python train.py --algo ppo --steps 1000000 --n-envs 4

# Quick smoke-test (1 000 steps)
python train.py --steps 1000
```

### Step 3 — Watch the trained robot
```bash
python enjoy.py --model models/best/best_model.zip --episodes 10

# Slow-motion (great for presentations)
python enjoy.py --speed 0.3

# Compare against random agent
python enjoy.py --random
```

### Step 4 — Monitor training (optional)
```bash
tensorboard --logdir models/tb_logs
# Open http://localhost:6006 in browser
```

---

## 🧠 Environment Details

| Property | Value |
|---|---|
| Simulator | PyBullet (pybullet_data built-in URDFs) |
| Robot | Franka Panda — `franka_panda/panda.urdf` |
| Objects | Cube **or** sphere (random each episode) |
| Action space | 4-dim continuous: Δ(x,y,z) + gripper |
| Observation | 19-dim: EE pose, fingers, object pose, relative vector |
| Episode length | 500 steps max |

### Reward function
```
reward = -‖ee_pos − obj_pos‖    ← dense distance reward (every step)
       − 0.01                    ← time penalty (encourages speed)
       + 10.0                    ← lift bonus (object > 8 cm above table ✅)
       − 5.0                     ← fell-off penalty ❌
```

### Action space
| Index | Meaning | Range |
|---|---|---|
| 0 | Move EE in X (forward/back) | −1 → +1 |
| 1 | Move EE in Y (left/right) | −1 → +1 |
| 2 | Move EE in Z (up/down) | −1 → +1 |
| 3 | Gripper (−1 = closed, +1 = open) | −1 → +1 |

Each Δ position is scaled by **0.02 m** per step.

---

## 💡 Tips

- **SAC** converges in ~500 k steps for this task.
- **PPO** with `--n-envs 4` matches SAC given ~1 M steps.
- Use `--speed 0.3` in `enjoy.py` for beautiful slow-motion.
- If the robot can't reach the object, increase `--steps` to 1 M+.
- Mac users: install PyBullet via `conda install -c conda-forge pybullet`
  to avoid the clang compile error.
