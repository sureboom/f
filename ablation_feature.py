"""
消融实验脚本 — 创新点 4：先验引导特征
对比 5维状态（无先验）vs 6维状态（含 dist_to_gap）：
  - 收敛速度
  - 最终性能
  - 早期得分概率

用法: python ablation_feature.py --episodes 800 --seed 42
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

CONFIGS = {
    "5D_no_prior": {
        "label": "5D: Absolute Coords Only",
        "use_prior_feature": False,
        "color": "#1f77b4",
    },
    "6D_with_prior": {
        "label": "6D: + dist_to_gap (Ours)",
        "use_prior_feature": True,
        "color": "#d62728",
    },
}


def train_single(cfg_name, cfg, episodes, seed):
    set_seed(seed)
    env = FlappyBirdEnv(
        render_mode=False,
        reward_profile="default",
        use_prior_feature=cfg["use_prior_feature"],
    )
    agent = DQNAgent(
        state_dim=env.state_dim, action_dim=env.action_dim,
        hidden_dim=128, lr=1e-3, gamma=0.99,
        epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
        buffer_size=100000, batch_size=128, target_update=10,
        use_double=True, use_dueling=True,
    )
    print(f"  State dim: {env.state_dim}")

    scores      = []
    first_score = None

    pbar = tqdm(range(episodes), desc=f"  [{cfg_name}]")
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
        scores.append(env.score)
        if first_score is None and env.score > 0:
            first_score = ep
        if (ep + 1) % 100 == 0:
            pbar.set_postfix(avg50=f"{np.mean(scores[-50:]):.2f}")

    return scores, first_score


def run_ablation(args):
    results = {}
    print("\n" + "=" * 55)
    print("消融实验：先验引导状态特征（创新点 4）")
    print("=" * 55)

    for name, cfg in CONFIGS.items():
        print(f"\n训练配置: {name}  ({cfg['label']})")
        scores, fs  = train_single(name, cfg, args.episodes, args.seed)
        results[name] = {"scores": scores, "first_score": fs, **cfg}

    # ---- 绘图 ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    def ma(data, w=50):
        if len(data) < w: return np.array(data)
        return np.convolve(data, np.ones(w) / w, mode="valid")

    # 子图1：分数移动均值
    ax1 = axes[0]
    for name, res in results.items():
        smoothed = ma(res["scores"], 50)
        ax1.plot(range(49, len(res["scores"])), smoothed,
                 color=res["color"], linewidth=2.5, label=res["label"])
        ax1.plot(res["scores"], alpha=0.1, color=res["color"])
    ax1.set(xlabel="Episode", ylabel="Score (50-MA)",
            title="Feature Ablation: Learning Curve")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    # 子图2：累积得分>0概率（早期收敛速度）
    ax2 = axes[1]
    for name, res in results.items():
        scores = np.array(res["scores"])
        # 滚动窗口内得分>0的比例
        window  = 30
        prob    = [np.mean(scores[max(0,i-window):i+1] > 0)
                   for i in range(len(scores))]
        ax2.plot(prob, color=res["color"], linewidth=2, label=res["label"])
    ax2.set(xlabel="Episode", ylabel="P(score > 0) in last 30 eps",
            title="Early Convergence Speed\n(Probability of Scoring)")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    # 子图3：最终性能柱状图
    ax3 = axes[2]
    names  = list(results.keys())
    labels = [results[n]["label"].replace(" ", "\n") for n in names]
    colors = [results[n]["color"] for n in names]

    metrics = {
        "Avg Score\n(last 200)": [np.mean(results[n]["scores"][-200:]) for n in names],
        "Best Score":            [max(results[n]["scores"]) for n in names],
    }

    x  = np.arange(len(names))
    w  = 0.3
    for i, (metric_name, vals) in enumerate(metrics.items()):
        offset = (i - 0.5) * w
        bars = ax3.bar(x + offset, vals, w, color=colors, alpha=0.7 + i * 0.1,
                       label=metric_name)
        for bar, val in zip(bars, vals):
            ax3.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.02,
                     f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=9)
    ax3.set_ylabel("Score")
    ax3.set_title("Final Performance: 5D vs 6D")
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Ablation Study: Prior-Guided Feature (Innovation Point 4)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    path = "results/ablation_feature.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n特征消融结果已保存: {path}")

    # ---- 统计 ----
    print("\n" + "=" * 65)
    print(f"{'配置':<30} {'首次得分ep':<14} {'后200均分':<12} {'最高分'}")
    print("-" * 65)
    for name, res in results.items():
        s  = np.array(res["scores"])
        fs = res["first_score"]
        print(f"{res['label']:<30} {str(fs):<14} {s[-200:].mean():<12.2f} {s.max()}")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()
    run_ablation(args)
