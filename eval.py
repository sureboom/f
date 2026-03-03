"""
评估脚本（Ubuntu / NVIDIA 版）

用法:
  python eval.py --model results/models/double_dueling_default_best.pth
  python eval.py --model results/models/profile_smooth_best.pth --device cuda:0
"""

import argparse
import numpy as np
from tqdm import tqdm

from env.flappy_env import FlappyBirdEnv
from rl.agent import DQNAgent
from utils import get_device


def evaluate(args):
    device = get_device(args.device)

    # 从 checkpoint 自动还原架构，无需手动指定网络类型
    agent = DQNAgent.from_checkpoint(args.model, device=device)
    agent.epsilon = 0   # 纯贪心，关闭探索

    # 推断奖励偏好（仅影响奖励计算，不影响评估逻辑本身）
    profile = "default"
    for p in ["aggressive", "conservative", "smooth"]:
        if p in args.model:
            profile = p
            break

    env = FlappyBirdEnv(
        render_mode        = False,
        reward_profile     = profile,
        use_prior_feature  = (agent.state_dim == 6),
    )

    scores, flap_rates, steps_list = [], [], []

    for _ in tqdm(range(args.episodes), desc="Evaluating"):
        state = env.reset()
        while True:
            action         = agent.select_action(state, eval_mode=True)
            state, _, done = env.step(action)
            if done:
                st = env.get_episode_stats()
                scores.append(st["score"])
                flap_rates.append(st["flap_rate"])
                steps_list.append(st["steps"])
                break

    scores = np.array(scores)
    flaps  = np.array(flap_rates)

    print(f"\n评估结果 ({args.episodes} episodes) — 模型: {args.model}")
    print(f"  平均分    : {scores.mean():.2f}")
    print(f"  中位数    : {np.median(scores):.1f}")
    print(f"  最高分    : {scores.max()}")
    print(f"  最低分    : {scores.min()}")
    print(f"  标准差    : {scores.std():.2f}")
    print(f"  P25/P75   : {np.percentile(scores,25):.1f} / {np.percentile(scores,75):.1f}")
    print(f"  得分>0概率: {(scores>0).mean()*100:.1f}%")
    print(f"  平均拍打率: {flaps.mean():.3f}  (越低越平滑)")
    print(f"  平均存活步: {np.mean(steps_list):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    type=str, required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--device",   type=str, default=None,
                        help="指定设备: cuda / cuda:0 / cpu。默认自动选择。")
    args = parser.parse_args()
    evaluate(args)
