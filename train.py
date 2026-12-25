import argparse
import os
import sys
import time

from stable_baselines3 import SAC, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from envs.grasp_env import RoboticGraspEnv


def make_env(rank=0, seed=42):
    def _init():
        env = RoboticGraspEnv(render_mode=None, max_steps=500)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo",     default="sac", choices=["sac", "ppo"])
    parser.add_argument("--steps",    type=int, default=1_000_000)
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="models")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, "best"), exist_ok=True)

    print(f"\nTraining {args.algo.upper()} for {args.steps:,} steps...\n")

    train_env = DummyVecEnv([make_env(0, args.seed)])
    eval_env  = DummyVecEnv([make_env(1, args.seed)])

    callbacks = [
        CheckpointCallback(
            save_freq=50_000,
            save_path=args.save_dir,
            name_prefix=f"{args.algo}_grasp"),
        EvalCallback(
            eval_env,
            best_model_save_path=os.path.join(args.save_dir, "best"),
            eval_freq=20_000,
            n_eval_episodes=5,
            deterministic=True,
            verbose=1),
    ]

    if args.algo == "sac":
        model = SAC(
            "MlpPolicy", train_env,
            verbose=1,
            learning_rate=1e-4,
            buffer_size=300_000,
            batch_size=512,
            learning_starts=5_000,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=os.path.join(args.save_dir, "tb_logs"))
    else:
        model = PPO(
            "MlpPolicy", train_env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=os.path.join(args.save_dir, "tb_logs"))

    start = time.time()
    model.learn(
        total_timesteps=args.steps,
        callback=callbacks,
        progress_bar=True)

    model.save(os.path.join(args.save_dir, f"{args.algo}_final"))
    print(f"\nTraining done in {(time.time()-start)/60:.1f} minutes!")
    print(f"Best model: {args.save_dir}/best/best_model.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()