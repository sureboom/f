# Flappy Bird DQN — 毕业设计增强版

基于 Double Dueling DQN 实现 Flappy Bird 智能体，包含四个创新点。

## 项目结构

```
├── env/
│   ├── config.py          # 游戏参数 & 奖励偏好配置
│   └── flappy_env.py      # RL 环境（含四个创新点）
├── rl/
│   ├── network.py         # DQN / DuelingDQN 网络
│   ├── agent.py           # DQN 智能体
│   └── replay_buffer.py   # 经验回放
├── train.py               # 训练（支持 --profile 参数）
├── eval.py                # 评估（含拍打率、存活步等指标）
├── ablation_reward.py     # 创新点1 消融实验
├── ablation_smooth.py     # 创新点2 消融实验
├── compare_profiles.py    # 创新点3 偏好对比
├── ablation_feature.py    # 创新点4 消融实验
├── compare_algorithms.py  # 算法横向对比
└── utils.py               # 随机种子工具
```

## 四个创新点

### 创新点 1 — 结构化密集奖励
三层奖励叠加：存活奖励 + 靠近间隙中心引导 + 通过管道大奖励。
对比稀疏奖励，显著缩短收敛时间。

### 创新点 2 — 控制平滑性约束
对连续拍打施加负反馈，鼓励 agent 利用重力惯性。
飞行轨迹从锯齿状变为抛物线形，更接近真实物理行为。

### 创新点 3 — 策略偏好可调
通过 `reward_profile` 参数切换：
- `aggressive`  : 重视得分，容忍危险
- `conservative`: 重视安全，远离边界
- `smooth`      : 强化飞行平滑度
- `default`     : 均衡基准

### 创新点 4 — 先验引导状态特征
在6维状态中加入 `dist_to_gap_center`（小鸟到间隙中心的有符号距离）。
将"感知绝对坐标"转化为"感知目标偏差"，降低策略学习复杂度。

## 快速开始

```bash
# 训练（默认 double_dueling + default 偏好）
python train.py --algorithm double_dueling --episodes 1000

# 训练保守型策略
python train.py --algorithm double_dueling --profile conservative --episodes 1000

# 创新点1 消融实验（奖励结构）
python ablation_reward.py --episodes 800

# 创新点2 消融实验（平滑性约束）
python ablation_smooth.py --episodes 600

# 创新点3 偏好对比
python compare_profiles.py --episodes 1000

# 创新点4 消融实验（先验特征）
python ablation_feature.py --episodes 800

# 算法横向对比（DQN / Double / Dueling / Double Dueling）
python compare_algorithms.py --episodes 1000

# 评估已训练模型
python eval.py --model results/models/double_dueling_default_best.pth --episodes 200
```

## 论文实验建议顺序

1. `ablation_feature.py`   → 证明先验特征有效（收敛速度对比）
2. `ablation_reward.py`    → 证明结构化奖励有效（与稀疏奖励对比）
3. `ablation_smooth.py`    → 证明平滑约束有效（拍打率 vs 分数权衡）
4. `compare_profiles.py`   → 展示系统可解释性和可调性
5. `compare_algorithms.py` → 展示 Double Dueling 的算法优势
