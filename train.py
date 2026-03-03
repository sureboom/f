"""
训练脚本（Ubuntu / NVIDIA 版）

用法:
  # 单 GPU 训练
  python train.py --algorithm double_dueling --episodes 1000

  # 指定 GPU
  python train.py --algorithm double_dueling --device cuda:0 --episodes 1000

  # 大 batch（GPU 显存充足时）
  python train.py --algorithm double_dueling --batch_size 256 --episodes 1000

  # 指定偏好配置
  python train.py --algorithm double_dueling --profile conservative --episodes 1000
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # 服务器无显示器时必须使用非交互后端
import matplotlib.pyplot as plt
from tqdm import tqdm

from env.flappy_env import FlappyBirdEnv
from rl.agent import DQNAgent
from utils import set_seed, get_device, print_gpu_info


def train(args):
    set_seed(args.seed, deterministic=True)

    device = get_device(args.device)
    print_gpu_info()

    env = FlappyBirdEnv(render_mode=False, reward_profile=args.profile)

    use_double  = "double"  in args.algorithm
    use_dueling = "dueling" in args.algorithm

    print(f"\n{'='*55}")
    print(f"Algorithm     : {args.algorithm}")
    print(f"Reward Profile: {args.profile}")
    print(f"State dim     : {env.state_dim}")
    print(f"Episodes      : {args.episodes}")
    print(f"Batch size    : {args.batch_size}")
    print(f"Seed          : {args.seed}")
    print(f"{'='*55}\n")

    agent = DQNAgent(
        state_dim      = env.state_dim,
        action_dim     = env.action_dim,
        hidden_dim     = 128,
        lr             = args.lr,
        gamma          = 0.99,
        epsilon_start  = 1.0,
        epsilon_end    = 0.01,
        epsilon_decay  = args.epsilon_decay,
        buffer_size    = 100000,
        batch_size     = args.batch_size,
        target_update  = 10,
        use_double     = use_double,
        use_dueling    = use_dueling,
        device         = device,
    )

    episode_rewards    = []
    episode_scores     = []
    episode_flap_rates = []
    best_score         = 0

    tag  = f"{args.algorithm}_{args.profile}"
    pbar = tqdm(range(args.episodes), desc=f"Training [{tag}]")

    for episode in pbar:
        state          = env.reset()
        episode_reward = 0

        while True:
            action                   = agent.select_action(state)
            next_state, reward, done = env.step(action)
            agent.store_transition(state, action, reward, next_state, done)
            agent.learn()
            episode_reward += reward
            state           = next_state
            if done:
                break

        agent.decay_epsilon()
        stats = env.get_episode_stats()

        episode_rewards.append(episode_reward)
        episode_scores.append(stats["score"])
        episode_flap_rates.append(stats["flap_rate"])

        avg_score = np.mean(episode_scores[-100:])
        pbar.set_postfix(
            score    = stats["score"],
            avg100   = f"{avg_score:.2f}",
            flap     = f"{stats['flap_rate']:.2f}",
            eps      = f"{agent.epsilon:.3f}",
        )

        if stats["score"] > best_score:
            best_score = stats["score"]
            os.makedirs("results/models", exist_ok=True)
            agent.save(f"results/models/{tag}_best.pth")

        if (episode + 1) % 200 == 0:
            agent.save(f"results/models/{tag}_ep{episode+1}.pth")

    agent.save(f"results/models/{tag}_final.pth")
    plot_training_curves(episode_rewards, episode_scores, episode_flap_rates, tag)

    print(f"\n训练完成！最高分: {best_score}")
    return episode_rewards, episode_scores, episode_flap_rates


def plot_training_curves(rewards, scores, flap_rates, tag):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    window = 50

    datasets = [
        (axes[0], rewards,    "Episode Reward", "blue"),
        (axes[1], scores,     "Episode Score",  "green"),
        (axes[2], flap_rates, "Flap Rate",      "orange"),
    ]

    for ax, data, label, color in datasets:
        ax.plot(data, alpha=0.25, color=color)
        if len(data) >= window:
            ma = np.convolve(data, np.ones(window) / window, mode="valid")
            ax.plot(range(window - 1, len(data)), ma, color="red",
                    linewidth=2, label=f"{window}-ep MA")
        ax.set_xlabel("Episode")
        ax.set_ylabel(label)
        ax.set_title(f"{tag} — {label}")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    path = f"results/{tag}_training_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"训练曲线已保存: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm",     type=str,   default="double_dueling",
                        choices=["dqn", "double", "dueling", "double_dueling"])
    parser.add_argument("--profile",       type=str,   default="default",
                        choices=["default", "aggressive", "conservative", "smooth"])
    parser.add_argument("--episodes",      type=int,   default=1000)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--epsilon_decay", type=float, default=0.995)
    parser.add_argument("--batch_size",    type=int,   default=128)
    parser.add_argument("--seed",          type=int,   default=42)
    parser.add_argument("--device",        type=str,   default=None,
                        help="指定设备: cuda / cuda:0 / cuda:1 / cpu。默认自动选择。")

    args = parser.parse_args()
    os.makedirs("results/models", exist_ok=True)
    train(args)
