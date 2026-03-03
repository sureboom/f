"""
策略偏好对比实验 — 创新点 3
对比激进型 vs 稳健型 vs 平滑型奖励偏好：
  - aggressive  : 重得分，弱惩罚
  - conservative: 重安全，强惩罚
  - smooth      : 强平滑约束
  - default     : 基准配置

用法: python compare_profiles.py --episodes 1000 --seed 42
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

PROFILES_ORDER = ["default", "aggressive", "conservative", "smooth"]
COLORS = {
    "default":     "#7f7f7f",
    "aggressive":  "#d62728",
    "conservative":"#1f77b4",
    "smooth":      "#2ca02c",
}
LABELS = {
    "default":     "Default (Baseline)",
    "aggressive":  "Aggressive (High Score)",
    "conservative":"Conservative (Safe)",
    "smooth":      "Smooth (Low Flap)",
}


def train_single(profile_name, episodes, seed):
    set_seed(seed)
    env   = FlappyBirdEnv(render_mode=False, reward_profile=profile_name)
    agent = DQNAgent(
        state_dim=env.state_dim, action_dim=env.action_dim,
        hidden_dim=128, lr=1e-3, gamma=0.99,
        epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
        buffer_size=100000, batch_size=128, target_update=10,
        use_double=True, use_dueling=True,
    )
    scores, flap_rates, rewards = [], [], []
    best = 0

    pbar = tqdm(range(episodes), desc=f"  [{profile_name}]")
    for ep in pbar:
        state = env.reset()
        ep_r  = 0
        while True:
            action           = agent.select_action(state)
            ns, reward, done = env.step(action)
            agent.store_transition(state, action, reward, ns, done)
            agent.learn()
            ep_r += reward
            state = ns
            if done:
                break
        agent.decay_epsilon()
        st = env.get_episode_stats()
        scores.append(st["score"])
        flap_rates.append(st["flap_rate"])
        rewards.append(ep_r)
        if st["score"] > best:
            best = st["score"]
            os.makedirs("results/models", exist_ok=True)
            agent.save(f"results/models/profile_{profile_name}_best.pth")
        if (ep + 1) % 100 == 0:
            pbar.set_postfix(
                avg_score=f"{np.mean(scores[-50:]):.2f}",
                flap=f"{np.mean(flap_rates[-50:]):.3f}")

    return {"scores": scores, "flap_rates": flap_rates, "rewards": rewards}


def run_comparison(args):
    results = {}
    print("\n" + "=" * 55)
    print("策略偏好对比实验（创新点 3）")
    print(f"Episodes: {args.episodes}  Seed: {args.seed}")
    print("=" * 55)

    for profile in PROFILES_ORDER:
        print(f"\n>>> 训练偏好: {profile.upper()} <<<")
        results[profile] = train_single(profile, args.episodes, args.seed)

    plot_comparison(results)
    print_statistics(results)


def moving_average(data, w=50):
    if len(data) < w: return np.array(data)
    return np.convolve(data, np.ones(w) / w, mode="valid")


def plot_comparison(results):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 子图1：分数移动均值
    ax1 = axes[0, 0]
    for p in PROFILES_ORDER:
        ma = moving_average(results[p]["scores"], 50)
        ax1.plot(ma, color=COLORS[p], linewidth=2, label=LABELS[p])
    ax1.set(xlabel="Episode", ylabel="Score (50-MA)",
            title="Score Comparison by Reward Profile")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    # 子图2：拍打频率移动均值
    ax2 = axes[0, 1]
    for p in PROFILES_ORDER:
        ma = moving_average(results[p]["flap_rates"], 50)
        ax2.plot(ma, color=COLORS[p], linewidth=2, label=LABELS[p])
    ax2.set(xlabel="Episode", ylabel="Flap Rate (50-MA)",
            title="Control Smoothness by Reward Profile\n(↓ = smoother)")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    # 子图3：最终综合雷达图（用柱状图代替，兼容性更好）
    ax3   = axes[1, 0]
    names = PROFILES_ORDER
    x     = np.arange(len(names))
    w     = 0.35

    avg_scores = [np.mean(results[p]["scores"][-200:]) for p in names]
    max_scores = [max(results[p]["scores"]) for p in names]

    b1 = ax3.bar(x - w/2, avg_scores, w,
                 color=[COLORS[p] for p in names], alpha=0.85, label="Avg Score (last 200)")
    b2 = ax3.bar(x + w/2, max_scores, w,
                 color=[COLORS[p] for p in names], alpha=0.45, hatch="//", label="Best Score")
    ax3.set_xticks(x)
    ax3.set_xticklabels([LABELS[p].replace(" ", "\n") for p in names], fontsize=8)
    ax3.set_ylabel("Score")
    ax3.set_title("Final Score Comparison")
    ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3, axis="y")

    # 子图4：得分-拍打率散点（核心对比图）
    ax4 = axes[1, 1]
    for p in PROFILES_ORDER:
        avg_s = np.mean(results[p]["scores"][-200:])
        avg_f = np.mean(results[p]["flap_rates"][-200:])
        ax4.scatter(avg_f, avg_s, color=COLORS[p], s=200, zorder=5,
                    label=LABELS[p])
        ax4.annotate(p, (avg_f, avg_s),
                     textcoords="offset points", xytext=(8, 4), fontsize=9)

    ax4.set_xlabel("Avg Flap Rate (↓ smoother)")
    ax4.set_ylabel("Avg Score (↑ better)")
    ax4.set_title("Score–Smoothness Trade-off\n(ideal: top-left)")
    ax4.legend(fontsize=8, loc="lower right"); ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    path = "results/compare_profiles.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n偏好对比结果已保存: {path}")


def print_statistics(results):
    print("\n" + "=" * 75)
    print(f"{'偏好':<18} {'均分(后200)':<14} {'最高分':<10} {'拍打率(后200)':<16} {'收敛轮次'}")
    print("-" * 75)
    for p in PROFILES_ORDER:
        s  = np.array(results[p]["scores"])
        f  = np.array(results[p]["flap_rates"])
        # 收敛轮次：移动均值首次超过0.5分
        ma = moving_average(s, 50)
        converge = next((i + 49 for i, v in enumerate(ma) if v >= 0.5), None)
        print(f"{LABELS[p]:<18} {s[-200:].mean():<14.2f} {s.max():<10} "
              f"{f[-200:].mean():<16.3f} {str(converge):<10}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()
    os.makedirs("results/models", exist_ok=True)
    run_comparison(args)
