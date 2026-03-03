"""
消融实验脚本 — 创新点 2：控制平滑性约束
对比有/无平滑惩罚下的飞行行为：
  - 拍打频率（flap_rate）：越低越平滑
  - 飞行轨迹可视化（抛物线 vs 锯齿）
  - 得分对比（约束不应显著降低得分）

用法: python ablation_smooth.py --episodes 600 --seed 42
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

PROFILES = {
    "no_smooth":   {"r_survive": 0.01, "r_pass": 10.0, "r_crash": -10.0,
                    "r_center_max": 0.1, "r_flap_penalty": 0.0},
    "smooth_mild": {"r_survive": 0.01, "r_pass": 10.0, "r_crash": -10.0,
                    "r_center_max": 0.1, "r_flap_penalty": -0.05},
    "smooth_hard": {"r_survive": 0.01, "r_pass": 10.0, "r_crash": -10.0,
                    "r_center_max": 0.1, "r_flap_penalty": -0.15},
}

COLORS = {"no_smooth": "#1f77b4", "smooth_mild": "#2ca02c", "smooth_hard": "#d62728"}
LABELS = {
    "no_smooth":   "No Smoothing",
    "smooth_mild": "Smooth (penalty=-0.05)",
    "smooth_hard": "Smooth (penalty=-0.15)",
}


def train_single(name, profile, episodes, seed):
    set_seed(seed)
    env   = FlappyBirdEnv(render_mode=False, reward_profile=profile)
    agent = DQNAgent(
        state_dim=env.state_dim, action_dim=env.action_dim,
        hidden_dim=128, lr=1e-3, gamma=0.99,
        epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
        buffer_size=100000, batch_size=128, target_update=10,
        use_double=True, use_dueling=True,
    )

    scores, flap_rates = [], []
    pbar = tqdm(range(episodes), desc=f"  [{name}]")
    for ep in pbar:
        state = env.reset()
        while True:
            action           = agent.select_action(state)
            ns, reward, done = env.step(action)
            agent.store_transition(state, action, reward, ns, done)
            agent.learn()
            state = ns
            if done:
                break
        agent.decay_epsilon()
        st = env.get_episode_stats()
        scores.append(st["score"])
        flap_rates.append(st["flap_rate"])
        if (ep + 1) % 100 == 0:
            pbar.set_postfix(
                avg_score=f"{np.mean(scores[-50:]):.2f}",
                avg_flap=f"{np.mean(flap_rates[-50:]):.3f}")

    return scores, flap_rates


def record_trajectory(profile, model_path=None, episodes=5):
    """运行若干局，记录小鸟Y坐标轨迹（用于可视化飞行平滑度）"""
    env = FlappyBirdEnv(render_mode=False, reward_profile=profile)
    agent = DQNAgent(
        state_dim=env.state_dim, action_dim=env.action_dim,
        hidden_dim=128, use_double=True, use_dueling=True)
    if model_path and os.path.exists(model_path):
        agent.load(model_path)
    agent.epsilon = 0.05  # 少量探索

    trajs = []
    for _ in range(episodes):
        state = env.reset()
        traj  = []
        while True:
            action           = agent.select_action(state, eval_mode=True)
            state, _, done   = env.step(action)
            traj.append(env.bird.y)
            if done or len(traj) > 500:
                break
        trajs.append(traj)
    return trajs


def run_ablation(args):
    results = {}
    print("\n" + "=" * 55)
    print("消融实验：控制平滑性约束（创新点 2）")
    print("=" * 55)

    for name, profile in PROFILES.items():
        print(f"\n训练配置 {name}…")
        scores, flap_rates = train_single(name, profile, args.episodes, args.seed)
        results[name] = {"scores": scores, "flap_rates": flap_rates}

    # ---- 绘图 ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    def ma(data, w=50):
        if len(data) < w: return np.array(data)
        return np.convolve(data, np.ones(w) / w, mode="valid")

    # 子图1：分数曲线
    ax1 = axes[0]
    for name, res in results.items():
        ax1.plot(ma(res["scores"]), color=COLORS[name],
                 linewidth=2, label=LABELS[name])
    ax1.set(xlabel="Episode", ylabel="Score (50-MA)",
            title="Score vs Smoothing Penalty")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    # 子图2：拍打频率曲线
    ax2 = axes[1]
    for name, res in results.items():
        ax2.plot(ma(res["flap_rates"]), color=COLORS[name],
                 linewidth=2, label=LABELS[name])
    ax2.set(xlabel="Episode", ylabel="Flap Rate (50-MA)",
            title="Flap Rate vs Smoothing Penalty\n(↓ = smoother flight)")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    # 子图3：最终对比柱状图（分数 + 拍打率双轴）
    ax3  = axes[2]
    names = list(results.keys())
    x     = np.arange(len(names))
    w     = 0.35

    avg_scores = [np.mean(results[n]["scores"][-200:]) for n in names]
    avg_flaps  = [np.mean(results[n]["flap_rates"][-200:]) for n in names]

    bars1 = ax3.bar(x - w/2, avg_scores, w, label="Avg Score",
                    color=[COLORS[n] for n in names], alpha=0.8)
    ax3b  = ax3.twinx()
    bars2 = ax3b.bar(x + w/2, avg_flaps, w, label="Flap Rate",
                     color=[COLORS[n] for n in names], alpha=0.4, hatch="//")

    ax3.set_xticks(x)
    ax3.set_xticklabels([LABELS[n].replace(" ", "\n") for n in names], fontsize=8)
    ax3.set_ylabel("Avg Score (last 200 eps)")
    ax3b.set_ylabel("Avg Flap Rate (last 200 eps)")
    ax3.set_title("Score vs Flap Rate Trade-off")

    lines1, lbl1 = ax3.get_legend_handles_labels()
    lines2, lbl2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, lbl1 + lbl2, loc="upper right", fontsize=8)
    ax3.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    path = "results/ablation_smooth.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n平滑性消融结果已保存: {path}")

    # ---- 统计打印 ----
    print("\n" + "=" * 65)
    print(f"{'配置':<26} {'均分(后200)':<14} {'拍打率(后200)':<16} {'最高分'}")
    print("-" * 65)
    for name in names:
        s = np.array(results[name]["scores"])
        f = np.array(results[name]["flap_rates"])
        print(f"{LABELS[name]:<26} {s[-200:].mean():<14.2f} "
              f"{f[-200:].mean():<16.3f} {s.max()}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()
    run_ablation(args)
