"""
Flappy Bird DQN — Ubuntu / CUDA 长训练脚本
================================================
功能：
  1. 单模型训练          → results/models/*.pth
  2. 全偏好批量训练      → 4 个偏好各训练一次
  3. 消融实验            → 创新点 1/2/4 消融
  4. 算法对比            → DQN / Double / Dueling / Double-Dueling

输出：
  results/
  ├── models/
  │   ├── {tag}_best.pth          ← 训练中最高分模型
  │   ├── {tag}_ep{N}.pth         ← 每 500 轮快照
  │   └── {tag}_final.pth         ← 训练结束模型
  └── figures/
      ├── {tag}_curves.jpg         ← 训练曲线
      ├── compare_profiles.jpg     ← 偏好对比图
      ├── ablation_reward.jpg      ← 创新点1消融图
      ├── ablation_smooth.jpg      ← 创新点2消融图
      ├── ablation_feature.jpg     ← 创新点4消融图
      └── compare_algorithms.jpg  ← 算法对比图

用法（示例）:
  # 单模型训练 2000 轮
  python train_cuda.py --mode single --profile aggressive --episodes 2000

  # 四偏好全部训练（推荐用于论文）
  python train_cuda.py --mode all_profiles --episodes 2000

  # 所有消融 + 对比实验
  python train_cuda.py --mode ablation_all --episodes 1500

  # 一次性跑完所有实验
  python train_cuda.py --mode full --episodes 2000

  # 指定 GPU
  python train_cuda.py --mode full --device cuda:0 --episodes 2000
"""

import argparse
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

from env.flappy_env import FlappyBirdEnv
from rl.agent import DQNAgent
from utils import set_seed, get_device, print_gpu_info

# ─────────────────────────────────────────────────────────────
#  输出目录
# ─────────────────────────────────────────────────────────────
DIR_MODELS  = "results/models"
DIR_FIGURES = "results/figures"
os.makedirs(DIR_MODELS,  exist_ok=True)
os.makedirs(DIR_FIGURES, exist_ok=True)

# ─────────────────────────────────────────────────────────────
#  颜色 & 标签常量
# ─────────────────────────────────────────────────────────────
PROFILE_COLORS = {
    "default":      "#7f7f7f",
    "aggressive":   "#d62728",
    "conservative": "#1f77b4",
    "smooth":       "#2ca02c",
}
PROFILE_LABELS = {
    "default":      "Default (Baseline)",
    "aggressive":   "Aggressive (High Score)",
    "conservative": "Conservative (Safe)",
    "smooth":       "Smooth (Low Flap)",
}
ALGO_COLORS = {
    "dqn":            "#7f7f7f",
    "double":         "#1f77b4",
    "dueling":        "#ff7f0e",
    "double_dueling": "#d62728",
}
ALGO_LABELS = {
    "dqn":            "DQN (Baseline)",
    "double":         "Double DQN",
    "dueling":        "Dueling DQN",
    "double_dueling": "Double Dueling DQN (Ours)",
}


# ─────────────────────────────────────────────────────────────
#  核心训练函数（所有实验共用）
# ─────────────────────────────────────────────────────────────
def train_one(
    tag,
    episodes,
    device,
    seed         = 42,
    profile      = "default",
    algorithm    = "double_dueling",
    lr           = 1e-3,
    epsilon_decay= 0.998,          # 默认 0.998：2000 轮时约 ep1800 降至 0.01
    batch_size   = 256,
    hidden_dim   = 128,
    buffer_size  = 100_000,
    use_prior    = True,
    save_every   = 500,            # 每 N 轮保存快照
    log_every    = 100,            # 每 N 轮打印一次日志
):
    """
    训练一个模型，返回 (scores, flap_rates, rewards, best_score)
    同时保存 best / snapshot / final .pth
    """
    set_seed(seed)

    env = FlappyBirdEnv(
        render_mode       = False,
        reward_profile    = profile,
        use_prior_feature = use_prior,
    )

    use_double  = "double"  in algorithm
    use_dueling = "dueling" in algorithm

    agent = DQNAgent(
        state_dim      = env.state_dim,
        action_dim     = env.action_dim,
        hidden_dim     = hidden_dim,
        lr             = lr,
        gamma          = 0.99,
        epsilon_start  = 1.0,
        epsilon_end    = 0.01,
        epsilon_decay  = epsilon_decay,
        buffer_size    = buffer_size,
        batch_size     = batch_size,
        target_update  = 10,
        use_double     = use_double,
        use_dueling    = use_dueling,
        device         = device,
    )

    scores, flap_rates, rewards = [], [], []
    best_score = 0
    t0 = time.time()

    pbar = tqdm(range(episodes), desc=f"  {tag}", ncols=90,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}")

    for ep in pbar:
        state     = env.reset()
        ep_reward = 0

        while True:
            action           = agent.select_action(state)
            ns, reward, done = env.step(action)
            agent.store_transition(state, action, reward, ns, done)
            agent.learn()
            ep_reward += reward
            state = ns
            if done:
                break

        agent.decay_epsilon()
        st = env.get_episode_stats()
        scores.append(st["score"])
        flap_rates.append(st["flap_rate"])
        rewards.append(ep_reward)

        # 保存最优模型
        if st["score"] > best_score:
            best_score = st["score"]
            agent.save(f"{DIR_MODELS}/{tag}_best.pth")

        # 定期快照
        if (ep + 1) % save_every == 0:
            agent.save(f"{DIR_MODELS}/{tag}_ep{ep+1}.pth")

        # tqdm 后缀
        if (ep + 1) % 10 == 0:
            avg50 = np.mean(scores[-50:])
            pbar.set_postfix(
                score = st["score"],
                avg50 = f"{avg50:.2f}",
                best  = best_score,
                flap  = f"{st['flap_rate']:.3f}",
                eps   = f"{agent.epsilon:.3f}",
            )

        # 文字日志
        if (ep + 1) % log_every == 0:
            elapsed = time.time() - t0
            avg100  = np.mean(scores[-100:])
            tqdm.write(
                f"  [{tag}] ep {ep+1:>5} | "
                f"avg100={avg100:.3f} best={best_score} "
                f"flap={np.mean(flap_rates[-100:]):.3f} "
                f"eps={agent.epsilon:.4f} "
                f"time={elapsed/60:.1f}min"
            )

    agent.save(f"{DIR_MODELS}/{tag}_final.pth")
    elapsed = time.time() - t0
    print(f"  ✓ {tag}  best={best_score}  avg_last200={np.mean(scores[-200:]):.3f}  "
          f"time={elapsed/60:.1f}min")

    return scores, flap_rates, rewards, best_score


# ─────────────────────────────────────────────────────────────
#  绘图工具
# ─────────────────────────────────────────────────────────────
def moving_avg(data, w=50):
    if len(data) < w:
        return np.array(data)
    return np.convolve(data, np.ones(w)/w, mode="valid")

def plot_single_curves(scores, flap_rates, rewards, tag, window=50):
    """单模型三图：reward / score / flap_rate"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(tag, fontsize=14, fontweight="bold")

    datasets = [
        (axes[0], rewards,    "Episode Reward", "steelblue"),
        (axes[1], scores,     "Episode Score",  "seagreen"),
        (axes[2], flap_rates, "Flap Rate",      "darkorange"),
    ]
    for ax, data, label, color in datasets:
        x = np.arange(len(data))
        ax.fill_between(x, data, alpha=0.18, color=color)
        ax.plot(x, data, alpha=0.3, color=color, linewidth=0.6)
        ma = moving_avg(data, window)
        ax.plot(np.arange(window-1, len(data)), ma,
                color="crimson", linewidth=2, label=f"{window}-ep MA")
        ax.set_xlabel("Episode"); ax.set_ylabel(label)
        ax.set_title(f"{tag} — {label}")
        ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = f"{DIR_FIGURES}/{tag}_curves.jpg"
    plt.savefig(path, dpi=150, format="jpeg", quality=95)
    plt.close()
    print(f"  图表 → {path}")


def plot_comparison(results_dict, colors, labels, title, fname, window=50):
    """
    通用对比图（4 列布局）：
      - 左1: score 学习曲线
      - 左2: flap_rate 曲线
      - 右1: 最终均分 + 最高分柱状图
      - 右2: score vs flap_rate 散点图
    """
    fig = plt.figure(figsize=(22, 10))
    fig.suptitle(title, fontsize=15, fontweight="bold")
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.35)

    ax_score  = fig.add_subplot(gs[0, 0])
    ax_flap   = fig.add_subplot(gs[1, 0])
    ax_bar    = fig.add_subplot(gs[0, 1])
    ax_scatter= fig.add_subplot(gs[1, 1])

    final_avg   = {}
    final_best  = {}
    final_flap  = {}

    for key, res in results_dict.items():
        sc  = res["scores"]
        fl  = res["flap_rates"]
        col = colors.get(key, "#333")
        lbl = labels.get(key, key)
        x   = np.arange(len(sc))

        # Score 曲线
        ax_score.plot(x, sc, alpha=0.18, color=col, linewidth=0.5)
        ma = moving_avg(sc, window)
        ax_score.plot(np.arange(window-1, len(sc)), ma,
                      color=col, linewidth=2, label=lbl)

        # Flap 曲线
        ax_flap.plot(x, fl, alpha=0.18, color=col, linewidth=0.5)
        mf = moving_avg(fl, window)
        ax_flap.plot(np.arange(window-1, len(fl)), mf,
                     color=col, linewidth=2, label=lbl)

        # 最终统计（后 200 轮）
        tail = min(200, len(sc))
        final_avg[key]  = float(np.mean(sc[-tail:]))
        final_best[key] = int(max(sc))
        final_flap[key] = float(np.mean(fl[-tail:]))

    # 轴美化
    for ax, ttl in [(ax_score, "Score Comparison (50-ep MA)"),
                    (ax_flap,  "Flap Rate Comparison (↓ smoother)")]:
        ax.set_xlabel("Episode"); ax.legend(fontsize=9)
        ax.set_title(ttl); ax.grid(True, alpha=0.3)

    # 柱状图
    keys = list(results_dict.keys())
    x_pos = np.arange(len(keys))
    w     = 0.35
    bar_cols = [colors.get(k, "#333") for k in keys]
    bars_avg = ax_bar.bar(x_pos - w/2, [final_avg[k]  for k in keys],
                          w, label="Avg Score (last 200)", color=bar_cols, alpha=0.85)
    bars_best= ax_bar.bar(x_pos + w/2, [final_best[k] for k in keys],
                          w, label="Best Score", color=bar_cols, alpha=0.4,
                          hatch="////", edgecolor=bar_cols)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([labels.get(k, k) for k in keys], fontsize=8, rotation=10)
    ax_bar.legend(fontsize=9); ax_bar.set_title("Final Score Comparison")
    ax_bar.grid(True, axis="y", alpha=0.3)

    # 数值标注
    for bar, val in zip(bars_avg, [final_avg[k] for k in keys]):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    # 散点图 (score vs flap_rate)
    for key in keys:
        ax_scatter.scatter(final_flap[key], final_avg[key],
                           s=120, color=colors.get(key, "#333"),
                           label=labels.get(key, key), zorder=5)
        ax_scatter.annotate(key, (final_flap[key], final_avg[key]),
                            textcoords="offset points", xytext=(8, 4), fontsize=9)

    ax_scatter.set_xlabel("Avg Flap Rate (↓ smoother)")
    ax_scatter.set_ylabel("Avg Score (↑ better)")
    ax_scatter.set_title("Score–Smoothness Trade-off\n(ideal: top-left)")
    ax_scatter.legend(fontsize=9); ax_scatter.grid(True, alpha=0.3)

    path = f"{DIR_FIGURES}/{fname}.jpg"
    plt.savefig(path, dpi=150, format="jpeg", quality=95)
    plt.close()
    print(f"  对比图 → {path}")


def plot_ablation_two(res_a, res_b, label_a, label_b, color_a, color_b,
                      title, fname, window=50):
    """
    双组消融图（3 子图）：学习曲线 / 早期得分概率 / 最终柱状图
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    sc_a, sc_b = res_a["scores"], res_b["scores"]
    fl_a, fl_b = res_a["flap_rates"], res_b["flap_rates"]

    # ── 学习曲线
    ax = axes[0]
    for sc, col, lbl in [(sc_a, color_a, label_a), (sc_b, color_b, label_b)]:
        ax.plot(sc, alpha=0.15, color=col, linewidth=0.5)
        ma = moving_avg(sc, window)
        ax.plot(np.arange(window-1, len(sc)), ma,
                color=col, linewidth=2, label=lbl)
    ax.set_xlabel("Episode"); ax.set_ylabel(f"Score ({window}-ep MA)")
    ax.set_title("Learning Curve"); ax.legend(); ax.grid(True, alpha=0.3)

    # ── 早期得分概率（滚动30轮窗口）
    ax = axes[1]
    win2 = 30
    for sc, col, lbl in [(sc_a, color_a, label_a), (sc_b, color_b, label_b)]:
        prob = [np.mean(np.array(sc[max(0,i-win2):i+1]) > 0)
                for i in range(len(sc))]
        ax.plot(prob, color=col, linewidth=1.5, label=lbl, alpha=0.85)
    ax.set_xlabel("Episode"); ax.set_ylabel(f"P(score>0) in last {win2} eps")
    ax.set_title("Early Convergence Speed"); ax.legend(); ax.grid(True, alpha=0.3)

    # ── 最终柱状图
    ax = axes[2]
    tail  = 200
    stats = {
        label_a: (float(np.mean(sc_a[-tail:])), int(max(sc_a)), color_a),
        label_b: (float(np.mean(sc_b[-tail:])), int(max(sc_b)), color_b),
    }
    x_pos = np.arange(2); w = 0.35
    for i, (lbl, (avg, best, col)) in enumerate(stats.items()):
        ax.bar(i - w/2, avg,  w, color=col, alpha=0.85, label="Avg Score (last 200)")
        ax.bar(i + w/2, best, w, color=col, alpha=0.4, hatch="////", edgecolor=col)
        ax.text(i - w/2, avg  + 0.02, f"{avg:.2f}", ha="center", fontsize=9)
        ax.text(i + w/2, best + 0.02, str(best),    ha="center", fontsize=9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([label_a, label_b], fontsize=9)
    ax.set_title("Final Performance")
    ax.grid(True, axis="y", alpha=0.3)

    handles = [
        plt.Rectangle((0,0),1,1, color="gray", alpha=0.85, label="Avg Score (last 200)"),
        plt.Rectangle((0,0),1,1, color="gray", alpha=0.4, hatch="////", label="Best Score"),
    ]
    ax.legend(handles=handles, fontsize=9)

    plt.tight_layout()
    path = f"{DIR_FIGURES}/{fname}.jpg"
    plt.savefig(path, dpi=150, format="jpeg", quality=95)
    plt.close()
    print(f"  消融图 → {path}")


def plot_ablation_three(results, colors, labels, title, fname, window=50):
    """三组消融图（与 plot_ablation_two 相同布局，3 条线）"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    all_scores = [(results[k]["scores"], colors[k], labels[k]) for k in results]
    all_flaps  = [(results[k]["flap_rates"], colors[k], labels[k]) for k in results]

    # 学习曲线
    ax = axes[0]
    for sc, col, lbl in all_scores:
        ax.plot(sc, alpha=0.15, color=col, linewidth=0.5)
        ma = moving_avg(sc, window)
        ax.plot(np.arange(window-1, len(sc)), ma, color=col, linewidth=2, label=lbl)
    ax.set_xlabel("Episode"); ax.set_ylabel(f"Score ({window}-ep MA)")
    ax.set_title("Score vs Penalty Config"); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # Flap Rate 曲线
    ax = axes[1]
    for fl, col, lbl in all_flaps:
        ax.plot(fl, alpha=0.15, color=col, linewidth=0.5)
        mf = moving_avg(fl, window)
        ax.plot(np.arange(window-1, len(fl)), mf, color=col, linewidth=2, label=lbl)
    ax.set_xlabel("Episode"); ax.set_ylabel("Flap Rate (50-ep MA)")
    ax.set_title("Flap Rate vs Smoothing Penalty\n(↓ = smoother)")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # 双轴柱状图：score + flap_rate
    ax  = axes[2]
    ax2 = ax.twinx()
    keys  = list(results.keys())
    x_pos = np.arange(len(keys)); w = 0.35
    tail  = 200
    avgs  = [float(np.mean(results[k]["scores"][-tail:]))      for k in keys]
    flaps = [float(np.mean(results[k]["flap_rates"][-tail:]))  for k in keys]
    cols  = [colors[k] for k in keys]

    b1 = ax.bar( x_pos - w/2, avgs,  w, color=cols, alpha=0.8,  label="Avg Score")
    b2 = ax2.bar(x_pos + w/2, flaps, w, color=cols, alpha=0.35,
                 hatch="////", edgecolor=cols, label="Avg Flap Rate")
    for bar, v in zip(b1, avgs):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.005, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
    for bar, v in zip(b2, flaps):
        ax2.text(bar.get_x()+bar.get_width()/2, v+0.002, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([labels[k] for k in keys], fontsize=8, rotation=8)
    ax.set_ylabel("Avg Score (last 200)"); ax2.set_ylabel("Avg Flap Rate (last 200)")
    ax.set_title("Score vs Flap Rate Trade-off")
    lines = [b1, b2]
    lbls  = ["Avg Score", "Avg Flap Rate"]
    ax.legend(lines, lbls, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = f"{DIR_FIGURES}/{fname}.jpg"
    plt.savefig(path, dpi=150, format="jpeg", quality=95)
    plt.close()
    print(f"  消融图 → {path}")


# ─────────────────────────────────────────────────────────────
#  实验模式
# ─────────────────────────────────────────────────────────────

def mode_single(args, device):
    """单模型训练"""
    tag = f"{args.algorithm}_{args.profile}"
    print(f"\n{'='*60}")
    print(f"  单模型训练: {tag}  ({args.episodes} episodes)")
    print(f"{'='*60}")
    sc, fl, rw, best = train_one(
        tag=tag, episodes=args.episodes, device=device,
        seed=args.seed, profile=args.profile,
        algorithm=args.algorithm, lr=args.lr,
        epsilon_decay=args.epsilon_decay, batch_size=args.batch_size,
    )
    plot_single_curves(sc, fl, rw, tag)


def mode_all_profiles(args, device):
    """四种偏好全部训练，生成对比图"""
    profiles = ["default", "aggressive", "conservative", "smooth"]
    results  = {}

    print(f"\n{'='*60}")
    print(f"  全偏好训练 ({args.episodes} eps × 4 profiles)")
    print(f"{'='*60}")

    for profile in profiles:
        tag = f"profile_{profile}"
        print(f"\n▶ Profile: {profile}")
        sc, fl, rw, _ = train_one(
            tag=tag, episodes=args.episodes, device=device,
            seed=args.seed, profile=profile,
            algorithm="double_dueling", lr=args.lr,
            epsilon_decay=args.epsilon_decay, batch_size=args.batch_size,
        )
        plot_single_curves(sc, fl, rw, tag)
        results[profile] = {"scores": sc, "flap_rates": fl}

    plot_comparison(
        results, PROFILE_COLORS, PROFILE_LABELS,
        "Strategy Preference Comparison (Innovation Point 3)",
        "compare_profiles",
    )
    _print_summary(results, PROFILE_LABELS)


def mode_compare_algorithms(args, device):
    """四种算法对比"""
    algos   = ["dqn", "double", "dueling", "double_dueling"]
    results = {}

    print(f"\n{'='*60}")
    print(f"  算法对比 ({args.episodes} eps × 4 algorithms)")
    print(f"{'='*60}")

    for algo in algos:
        tag = f"algo_{algo}"
        print(f"\n▶ Algorithm: {algo}")
        sc, fl, rw, _ = train_one(
            tag=tag, episodes=args.episodes, device=device,
            seed=args.seed, profile="default", algorithm=algo,
            lr=args.lr, epsilon_decay=args.epsilon_decay,
            batch_size=args.batch_size,
        )
        plot_single_curves(sc, fl, rw, tag)
        results[algo] = {"scores": sc, "flap_rates": fl}

    plot_comparison(
        results, ALGO_COLORS, ALGO_LABELS,
        "Algorithm Comparison (DQN Variants)",
        "compare_algorithms",
    )
    _print_summary(results, ALGO_LABELS)


def mode_ablation_reward(args, device):
    """创新点1：结构化奖励消融（稀疏 / +存活 / 完整结构化）"""
    from env.config import REWARD_PROFILES

    configs = {
        "sparse": {
            "label": "Sparse (pass only)",
            "color": "#7f7f7f",
            "profile_dict": {
                "r_survive": 0.0, "r_pass": 10.0, "r_crash": -10.0,
                "r_center_max": 0.0, "r_flap_penalty": 0.0,
            },
        },
        "survive": {
            "label": "+ Survive Reward",
            "color": "#1f77b4",
            "profile_dict": {
                "r_survive": 0.01, "r_pass": 10.0, "r_crash": -10.0,
                "r_center_max": 0.0, "r_flap_penalty": 0.0,
            },
        },
        "full": {
            "label": "Full Structured (Ours)",
            "color": "#d62728",
            "profile_dict": {
                "r_survive": 0.01, "r_pass": 10.0, "r_crash": -10.0,
                "r_center_max": 0.1, "r_flap_penalty": 0.0,
            },
        },
    }

    print(f"\n{'='*60}")
    print(f"  消融1：结构化奖励 ({args.ablation_episodes} eps × 3 configs)")
    print(f"{'='*60}")
    results = {}
    for key, cfg in configs.items():
        tag = f"ablation_reward_{key}"
        print(f"\n▶ {cfg['label']}")
        set_seed(args.seed)
        env = FlappyBirdEnv(render_mode=False, reward_profile=cfg["profile_dict"])
        agent = DQNAgent(
            state_dim=env.state_dim, action_dim=env.action_dim,
            hidden_dim=128, lr=args.lr, gamma=0.99,
            epsilon_start=1.0, epsilon_end=0.01,
            epsilon_decay=args.epsilon_decay,
            buffer_size=100_000, batch_size=args.batch_size,
            target_update=10, use_double=True, use_dueling=True,
            device=device,
        )
        sc, fl, rw = _run_agent(agent, env, args.ablation_episodes,
                                tag, args.seed)
        results[key] = {"scores": sc, "flap_rates": fl,
                        "color": cfg["color"], "label": cfg["label"]}

    cols  = {k: v["color"] for k, v in results.items()}
    lbls  = {k: v["label"] for k, v in results.items()}
    plot_ablation_three(results, cols, lbls,
                        "Ablation Study: Structured Reward (Innovation Point 1)",
                        "ablation_reward")
    _print_summary({k: {"scores": v["scores"], "flap_rates": v["flap_rates"]}
                    for k, v in results.items()}, lbls)


def mode_ablation_smooth(args, device):
    """创新点2：平滑约束消融（0 / -0.05 / -0.15）"""
    configs = {
        "no_smooth":  {"label": "No Smoothing",           "color": "#1f77b4", "penalty": 0.0},
        "mild":       {"label": "Smooth (penalty=-0.05)", "color": "#2ca02c", "penalty": -0.05},
        "strong":     {"label": "Smooth (penalty=-0.15)", "color": "#d62728", "penalty": -0.15},
    }

    print(f"\n{'='*60}")
    print(f"  消融2：平滑约束 ({args.ablation_episodes} eps × 3 configs)")
    print(f"{'='*60}")
    results = {}
    for key, cfg in configs.items():
        tag = f"ablation_smooth_{key}"
        print(f"\n▶ {cfg['label']}")
        profile_dict = {
            "r_survive": 0.01, "r_pass": 10.0, "r_crash": -10.0,
            "r_center_max": 0.1, "r_flap_penalty": cfg["penalty"],
        }
        set_seed(args.seed)
        env = FlappyBirdEnv(render_mode=False, reward_profile=profile_dict)
        agent = DQNAgent(
            state_dim=env.state_dim, action_dim=env.action_dim,
            hidden_dim=128, lr=args.lr, gamma=0.99,
            epsilon_start=1.0, epsilon_end=0.01,
            epsilon_decay=args.epsilon_decay,
            buffer_size=100_000, batch_size=args.batch_size,
            target_update=10, use_double=True, use_dueling=True,
            device=device,
        )
        sc, fl, rw = _run_agent(agent, env, args.ablation_episodes,
                                tag, args.seed)
        results[key] = {"scores": sc, "flap_rates": fl,
                        "color": cfg["color"], "label": cfg["label"]}

    cols = {k: v["color"] for k, v in results.items()}
    lbls = {k: v["label"] for k, v in results.items()}
    plot_ablation_three(results, cols, lbls,
                        "Ablation Study: Control Smoothness (Innovation Point 2)",
                        "ablation_smooth")
    _print_summary({k: {"scores": v["scores"], "flap_rates": v["flap_rates"]}
                    for k, v in results.items()}, lbls)


def mode_ablation_feature(args, device):
    """创新点4：先验特征消融（5D vs 6D）"""
    print(f"\n{'='*60}")
    print(f"  消融4：先验特征 5D vs 6D ({args.ablation_episodes} eps × 2)")
    print(f"{'='*60}")
    results = {}
    for use_prior, key, label, color in [
        (False, "5D", "5D: Absolute Coords Only", "#1f77b4"),
        (True,  "6D", "6D: + dist_to_gap (Ours)", "#d62728"),
    ]:
        tag = f"ablation_feature_{key}"
        print(f"\n▶ {label}")
        set_seed(args.seed)
        env = FlappyBirdEnv(render_mode=False, reward_profile="default",
                            use_prior_feature=use_prior)
        agent = DQNAgent(
            state_dim=env.state_dim, action_dim=env.action_dim,
            hidden_dim=128, lr=args.lr, gamma=0.99,
            epsilon_start=1.0, epsilon_end=0.01,
            epsilon_decay=args.epsilon_decay,
            buffer_size=100_000, batch_size=args.batch_size,
            target_update=10, use_double=True, use_dueling=True,
            device=device,
        )
        sc, fl, rw = _run_agent(agent, env, args.ablation_episodes,
                                tag, args.seed)
        results[key] = {"scores": sc, "flap_rates": fl}
        _save_best(agent, sc, tag)

    plot_ablation_two(
        results["5D"], results["6D"],
        "5D: Absolute Coords Only", "6D: + dist_to_gap (Ours)",
        "#1f77b4", "#d62728",
        "Ablation Study: Prior-Guided Feature (Innovation Point 4)",
        "ablation_feature",
    )
    _print_summary(results, {"5D": "5D No Prior", "6D": "6D With Prior"})


def mode_ablation_all(args, device):
    """运行全部三个消融实验"""
    mode_ablation_feature(args, device)
    mode_ablation_reward(args, device)
    mode_ablation_smooth(args, device)


def mode_full(args, device):
    """运行所有实验（算法对比 + 偏好训练 + 全消融）"""
    print(f"\n{'#'*60}")
    print(f"  FULL MODE — 所有实验")
    print(f"  main episodes: {args.episodes}")
    print(f"  ablation episodes: {args.ablation_episodes}")
    print(f"{'#'*60}\n")
    mode_compare_algorithms(args, device)
    mode_all_profiles(args, device)
    mode_ablation_all(args, device)


# ─────────────────────────────────────────────────────────────
#  内部辅助
# ─────────────────────────────────────────────────────────────
def _run_agent(agent, env, episodes, tag, seed, save_every=500, log_every=100):
    """消融实验用的精简训练循环（不重复封装 DQNAgent 初始化）"""
    scores, flap_rates, rewards = [], [], []
    best = 0
    t0   = time.time()

    pbar = tqdm(range(episodes), desc=f"  {tag}", ncols=90)
    for ep in pbar:
        state = env.reset(); ep_r = 0
        while True:
            a = agent.select_action(state)
            ns, r, done = env.step(a)
            agent.store_transition(state, a, r, ns, done)
            agent.learn()
            ep_r += r; state = ns
            if done: break
        agent.decay_epsilon()
        st = env.get_episode_stats()
        scores.append(st["score"])
        flap_rates.append(st["flap_rate"])
        rewards.append(ep_r)

        if st["score"] > best:
            best = st["score"]
            agent.save(f"{DIR_MODELS}/{tag}_best.pth")

        if (ep + 1) % save_every == 0:
            agent.save(f"{DIR_MODELS}/{tag}_ep{ep+1}.pth")

        if (ep + 1) % 10 == 0:
            pbar.set_postfix(
                avg50=f"{np.mean(scores[-50:]):.2f}",
                best=best, eps=f"{agent.epsilon:.3f}")

        if (ep + 1) % log_every == 0:
            elapsed = time.time() - t0
            tqdm.write(
                f"  [{tag}] ep {ep+1:>5} | "
                f"avg100={np.mean(scores[-100:]):.3f} best={best} "
                f"time={elapsed/60:.1f}min"
            )

    agent.save(f"{DIR_MODELS}/{tag}_final.pth")
    print(f"  ✓ {tag}  best={best}  avg200={np.mean(scores[-200:]):.3f}  "
          f"time={(time.time()-t0)/60:.1f}min")
    return scores, flap_rates, rewards


def _save_best(agent, scores, tag):
    """仅在最后保存模型（消融实验用，已在 _run_agent 中处理，这里是预留接口）"""
    pass


def _print_summary(results, labels):
    """在终端打印汇总表"""
    print(f"\n{'─'*60}")
    print(f"  {'实验':28s} {'均分(后200)':>12} {'最高分':>8} {'拍打率':>8}")
    print(f"{'─'*60}")
    for key, res in results.items():
        sc = res["scores"]; fl = res["flap_rates"]
        tail = min(200, len(sc))
        print(f"  {labels.get(key, key):28s} "
              f"{np.mean(sc[-tail:]):>12.3f} "
              f"{max(sc):>8d} "
              f"{np.mean(fl[-tail:]):>8.3f}")
    print(f"{'─'*60}\n")


# ─────────────────────────────────────────────────────────────
#  入口
# ─────────────────────────────────────────────────────────────
MODES = {
    "single":             mode_single,
    "all_profiles":       mode_all_profiles,
    "compare_algorithms": mode_compare_algorithms,
    "ablation_reward":    mode_ablation_reward,
    "ablation_smooth":    mode_ablation_smooth,
    "ablation_feature":   mode_ablation_feature,
    "ablation_all":       mode_ablation_all,
    "full":               mode_full,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Flappy Bird DQN — Ubuntu/CUDA 长训练脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # 模式
    parser.add_argument("--mode", type=str, default="single",
                        choices=list(MODES.keys()),
                        help="训练模式（见文档）")

    # 单模型参数
    parser.add_argument("--profile",   type=str, default="aggressive",
                        choices=["default", "aggressive", "conservative", "smooth"])
    parser.add_argument("--algorithm", type=str, default="double_dueling",
                        choices=["dqn", "double", "dueling", "double_dueling"])

    # 训练参数
    parser.add_argument("--episodes",          type=int,   default=2000,
                        help="主实验训练轮数（single / all_profiles / compare_algorithms）")
    parser.add_argument("--ablation_episodes", type=int,   default=1200,
                        help="消融实验训练轮数（ablation_* 模式）")
    parser.add_argument("--lr",                type=float, default=1e-3)
    parser.add_argument("--epsilon_decay",     type=float, default=0.998,
                        help="ε 衰减率（0.998 适合 2000 轮；0.995 适合 1000 轮）")
    parser.add_argument("--batch_size",        type=int,   default=256,
                        help="Batch 大小（GPU 显存充足时用 256 或 512）")
    parser.add_argument("--seed",              type=int,   default=42)

    # 设备
    parser.add_argument("--device", type=str, default=None,
                        help="cuda / cuda:0 / cuda:1 / cpu（默认自动选择）")

    args = parser.parse_args()

    # 初始化设备
    device = get_device(args.device)
    print_gpu_info()

    t_total = time.time()
    MODES[args.mode](args, device)
    print(f"\n全部完成！总用时 {(time.time()-t_total)/60:.1f} 分钟")
    print(f"模型文件 → {DIR_MODELS}/")
    print(f"图表文件 → {DIR_FIGURES}/")
