"""
算法对比实验脚本
自动训练多种算法并生成对比图
用法: python compare_algorithms.py --episodes 800 --seed 42
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless server
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm

from env.flappy_env import FlappyBirdEnv
from rl.agent import DQNAgent
from utils import set_seed   # 修复：统一使用完整随机种子工具


def train_single(algorithm, episodes, seed=42):
    """训练单个算法"""

    # 修复：原代码只设 np.random.seed，漏掉 torch 和 random 模块的种子
    set_seed(seed)

    env = FlappyBirdEnv(render_mode=False)

    use_double  = "double"  in algorithm
    use_dueling = "dueling" in algorithm

    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden_dim=128,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_size=100000,
        batch_size=64,
        target_update=10,
        use_double=use_double,
        use_dueling=use_dueling,
    )

    episode_rewards = []
    episode_scores  = []
    best_score      = 0

    pbar = tqdm(range(episodes), desc=f"Training {algorithm}")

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
        episode_rewards.append(episode_reward)
        episode_scores.append(env.score)

        # 保存最佳模型（对比实验也应记录每个算法的最优表现）
        if env.score > best_score:
            best_score = env.score
            agent.save(f"results/models/{algorithm}_compare_best.pth")

        if (episode + 1) % 50 == 0:
            avg_score = np.mean(episode_scores[-50:])
            pbar.set_postfix(avg50=f"{avg_score:.1f}", best=best_score)

    agent.save(f"results/models/{algorithm}_compare_final.pth")
    return episode_rewards, episode_scores


def moving_average(data, window=50):
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode="valid")


def run_comparison(args):
    algorithms = ["dqn", "double", "dueling", "double_dueling"]
    results    = {}

    print("\n" + "=" * 60)
    print(f"算法对比实验 | episodes={args.episodes} | seed={args.seed}")
    print("=" * 60 + "\n")

    for algo in algorithms:
        print(f"\n>>> 训练 {algo.upper()} <<<")
        rewards, scores = train_single(algo, args.episodes, seed=args.seed)
        results[algo]   = {"rewards": rewards, "scores": scores}

    plot_comparison(results, args.episodes)
    print_statistics(results)


def plot_comparison(results, episodes):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = {
        "dqn":            "#1f77b4",
        "double":         "#ff7f0e",
        "dueling":        "#2ca02c",
        "double_dueling": "#d62728",
    }
    labels = {
        "dqn":            "DQN",
        "double":         "Double DQN",
        "dueling":        "Dueling DQN",
        "double_dueling": "Double Dueling DQN",
    }

    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    for algo, data in results.items():
        ax1.plot(data["rewards"], alpha=0.3, color=colors[algo])
    ax1.set(title="Episode Rewards (Raw)", xlabel="Episode", ylabel="Reward")
    ax1.grid(True, alpha=0.3)

    for algo, data in results.items():
        ma = moving_average(data["rewards"], 50)
        ax2.plot(ma, color=colors[algo], label=labels[algo], linewidth=2)
    ax2.set(title="Episode Rewards (50-MA)", xlabel="Episode", ylabel="Reward")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    for algo, data in results.items():
        ax3.plot(data["scores"], alpha=0.3, color=colors[algo])
    ax3.set(title="Episode Scores (Raw)", xlabel="Episode", ylabel="Score")
    ax3.grid(True, alpha=0.3)

    for algo, data in results.items():
        ma = moving_average(data["scores"], 50)
        ax4.plot(ma, color=colors[algo], label=labels[algo], linewidth=2)
    ax4.set(title="Episode Scores (50-MA)", xlabel="Episode", ylabel="Score")
    ax4.legend(); ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"results/comparison_{ts}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n对比图已保存到: {path}")


def print_statistics(results):
    print("\n" + "=" * 70)
    print("算法性能对比统计")
    print("=" * 70)
    print(f"{'算法':<22} {'均分':<10} {'最高':<8} {'后100均分':<14} {'标准差':<10}")
    print("-" * 70)

    name_map = {
        "dqn":            "DQN",
        "double":         "Double DQN",
        "dueling":        "Dueling DQN",
        "double_dueling": "Double Dueling DQN",
    }

    for algo, data in results.items():
        s = np.array(data["scores"])
        print(
            f"{name_map[algo]:<22} {s.mean():<10.2f} {s.max():<8} "
            f"{s[-100:].mean():<14.2f} {s.std():<10.2f}"
        )
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--seed",     type=int, default=42)   # 新增 seed 参数

    args = parser.parse_args()
    os.makedirs("results/models", exist_ok=True)
    run_comparison(args)
