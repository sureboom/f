"""
消融实验脚本 — 创新点 1：结构化奖励
对比三种奖励配置的学习效率：
  A. sparse   : 仅通过管道时给奖励（稀疏）
  B. with_survive : 稀疏 + 存活奖励
  C. structured   : 完整结构化奖励（存活 + 靠近中心 + 通过）

用法: python ablation_reward.py --episodes 800 --seed 42
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless server
import matplotlib.pyplot as plt
from tqdm import tqdm

from env.flappy_env import FlappyBirdEnv
from rl.agent import DQNAgent
from utils import set_seed

ABLATION_PROFILES = {
    "A_sparse": {
        "r_survive":      0.0,
        "r_pass":         10.0,
        "r_crash":       -10.0,
        "r_center_max":   0.0,
        "r_flap_penalty": 0.0,
    },
    "B_survive": {
        "r_survive":      0.01,
        "r_pass":         10.0,
        "r_crash":       -10.0,
        "r_center_max":   0.0,
        "r_flap_penalty": 0.0,
    },
    "C_structured": {
        "r_survive":      0.01,
        "r_pass":         10.0,
        "r_crash":       -10.0,
        "r_center_max":   0.1,
        "r_flap_penalty": 0.0,
    },
}

LABELS = {
    "A_sparse":     "A: Sparse Reward",
    "B_survive":    "B: + Survival Reward",
    "C_structured": "C: + Center Guidance (Ours)",
}

COLORS = {
    "A_sparse":     "#1f77b4",
    "B_survive":    "#ff7f0e",
    "C_structured": "#d62728",
}


def train_single(profile_name, profile_dict, episodes, seed):
    set_seed(seed)
    env   = FlappyBirdEnv(render_mode=False, reward_profile=profile_dict)
    agent = DQNAgent(
        state_dim=env.state_dim, action_dim=env.action_dim,
        hidden_dim=128, lr=1e-3, gamma=0.99,
        epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
        buffer_size=100000, batch_size=128, target_update=10,
        use_double=True, use_dueling=True,
    )

    scores      = []
    first_score = None  # 首次得分的 episode（收敛速度指标）

    pbar = tqdm(range(episodes), desc=f"  [{profile_name}]")
    for ep in pbar:
        state = env.reset()
        while True:
            action                   = agent.select_action(state)
            ns, reward, done         = env.step(action)
            agent.store_transition(state, action, reward, ns, done)
            agent.learn()
            state = ns
            if done:
                break
        agent.decay_epsilon()
        scores.append(env.score)
        if first_score is None and env.score > 0:
            first_score = ep
        if (ep + 1) % 100 == 0:
            pbar.set_postfix(avg50=f"{np.mean(scores[-50:]):.2f}")

    return scores, first_score


def moving_average(data, w=50):
    if len(data) < w:
        return np.array(data)
    return np.convolve(data, np.ones(w) / w, mode="valid")


def run_ablation(args):
    results     = {}
    first_scores = {}

    print("\n" + "=" * 55)
    print("消融实验：结构化奖励设计（创新点 1）")
    print("=" * 55)

    for name, profile in ABLATION_PROFILES.items():
        print(f"\n训练配置 {name}…")
        scores, fs        = train_single(name, profile, args.episodes, args.seed)
        results[name]     = scores
        first_scores[name] = fs

    # ---- 绘图 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    for name, scores in results.items():
        ax1.plot(scores, alpha=0.15, color=COLORS[name])
        ma = moving_average(scores, 50)
        ax1.plot(range(49, len(scores)), ma, color=COLORS[name],
                 linewidth=2.5, label=LABELS[name])
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Score (50-ep MA)")
    ax1.set_title("Ablation Study: Reward Structure (Score)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 柱状图：各配置最后 200 轮平均分
    ax2      = axes[1]
    names    = list(results.keys())
    avg_last = [np.mean(results[n][-200:]) for n in names]
    bars     = ax2.bar([LABELS[n] for n in names], avg_last,
                       color=[COLORS[n] for n in names], alpha=0.8)
    for bar, val in zip(bars, avg_last):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Avg Score (Last 200 eps)")
    ax2.set_title("Final Performance Comparison")
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    path = "results/ablation_reward.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n消融实验结果已保存: {path}")

    # ---- 打印统计 ----
    print("\n" + "=" * 60)
    print(f"{'配置':<25} {'首次得分ep':<14} {'最后200轮均分':<16} {'最高分'}")
    print("-" * 60)
    for name in names:
        s  = np.array(results[name])
        fs = first_scores[name]
        print(f"{LABELS[name]:<25} {str(fs):<14} {s[-200:].mean():<16.2f} {s.max()}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()
    run_ablation(args)
