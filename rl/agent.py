"""
DQN 智能体
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rl.network import DQN, DuelingDQN
from rl.replay_buffer import ReplayBuffer


class DQNAgent:
    """
    DQN 智能体（稳定版）

    修复说明：
    - 移除了奖励裁剪（原 clamp(-1,1) 会把 ±10 的关键信号压缩为 ±1）
    - epsilon_decay 默认值统一为 0.995，与 train.py 保持一致
    - target_update 默认值统一为 10，与 train.py 保持一致
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=128,
        lr=3e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,   # 修复：与 train.py 保持一致（原默认 0.99）
        buffer_size=100000,
        batch_size=128,
        target_update=10,      # 修复：与 train.py 保持一致（原默认 100）
        use_double=False,
        use_dueling=False,
        device=None,
    ):
        self.state_dim     = state_dim
        self.action_dim    = action_dim
        self.gamma         = gamma
        self.epsilon       = epsilon_start
        self.epsilon_end   = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size    = batch_size
        self.target_update = target_update
        self.use_double    = use_double
        self.learn_step    = 0

        # 设备选择（Ubuntu / NVIDIA 优先 CUDA）
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)   # 支持 "cuda:0" / "cuda:1"
        else:
            self.device = device

        # 打印 GPU 详细信息
        if self.device.type == "cuda":
            idx  = self.device.index if self.device.index is not None else 0
            name = torch.cuda.get_device_name(idx)
            mem  = torch.cuda.get_device_properties(idx).total_memory / 1024 ** 3
            print(f"Using device: {self.device}  [{name},  {mem:.1f} GB VRAM]")
        else:
            print(f"Using device: {self.device}  [WARNING: GPU not found, training will be slow]")

        # 网络
        NetworkClass = DuelingDQN if use_dueling else DQN
        self.q_network      = NetworkClass(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_network = NetworkClass(state_dim, action_dim, hidden_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.AdamW(self.q_network.parameters(), lr=lr, weight_decay=1e-5)

        self.buffer = ReplayBuffer(buffer_size)
        self.losses = []

    # ------------------------------------------------------------------ #

    def select_action(self, state, eval_mode=False):
        """ε-greedy 动作选择"""
        if not eval_mode and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return self.q_network(state_t).argmax(dim=1).item()

    def store_transition(self, state, action, reward, next_state, done):
        """存储经验"""
        self.buffer.push(state, action, reward, next_state, done)

    def learn(self):
        """训练一步"""
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states      = torch.FloatTensor(states).to(self.device)
        actions     = torch.LongTensor(actions).to(self.device)
        rewards     = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones       = torch.FloatTensor(dones).to(self.device)

        # ----------------------------------------------------------------
        # 修复：移除 rewards 裁剪。
        # 原代码 torch.clamp(rewards, -1.0, 1.0) 把环境的 ±10 奖励信号
        # 压缩为 ±1，严重削弱了"通过管道"和"碰撞"这两个关键事件的学习信号。
        # Q 值端已有 clamp(-100, 100) 足以防止数值爆炸，无需再压缩奖励。
        # ----------------------------------------------------------------

        # 当前 Q 值
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 目标 Q 值
        with torch.no_grad():
            if self.use_double:
                next_actions = self.q_network(next_states).argmax(dim=1)
                next_q = self.target_network(next_states).gather(
                    1, next_actions.unsqueeze(1)
                ).squeeze(1)
            else:
                next_q = self.target_network(next_states).max(dim=1)[0]

            next_q   = torch.clamp(next_q, -100, 100)
            target_q = rewards + self.gamma * next_q * (1 - dones)
            target_q = torch.clamp(target_q, -100, 100)

        loss = nn.SmoothL1Loss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.learn_step += 1
        if self.learn_step % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        self.losses.append(loss.item())
        return loss.item()

    def decay_epsilon(self):
        """衰减探索率"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path):
        """保存模型（含架构元信息，避免加载时依赖文件名推断）"""
        torch.save(
            {
                # 权重
                "q_network":      self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer":      self.optimizer.state_dict(),
                # 训练状态
                "epsilon":        self.epsilon,
                "learn_step":     self.learn_step,
                # 架构元信息（关键：加载时无需再从文件名推断）
                "arch": {
                    "state_dim":   self.state_dim,
                    "action_dim":  self.action_dim,
                    "use_double":  self.use_double,
                    "use_dueling": isinstance(self.q_network, DuelingDQN),
                },
            },
            path,
        )
        print(f"Model saved to {path}")

    def load(self, path):
        """加载模型。架构信息优先从 checkpoint 读取，无则降级到文件名推断。"""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)

        # 若 checkpoint 包含架构信息，自动校验网络类型是否匹配
        if "arch" in ckpt:
            arch = ckpt["arch"]
            expected_dueling = arch.get("use_dueling", False)
            actual_dueling   = isinstance(self.q_network, DuelingDQN)
            if expected_dueling != actual_dueling:
                raise RuntimeError(
                    f"网络类型不匹配：checkpoint 需要 "
                    f"{'DuelingDQN' if expected_dueling else 'DQN'}，"
                    f"但当前 agent 使用 {'DuelingDQN' if actual_dueling else 'DQN'}。\n"
                    f"请使用 DQNAgent.from_checkpoint(path) 自动创建匹配的 agent。"
                )

        self.q_network.load_state_dict(ckpt["q_network"])
        self.target_network.load_state_dict(ckpt["target_network"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon    = ckpt.get("epsilon",    self.epsilon_end)
        self.learn_step = ckpt.get("learn_step", 0)
        print(f"Model loaded from {path}")

    @classmethod
    def from_checkpoint(cls, path, device=None):
        """
        从 checkpoint 自动还原 agent，无需手动指定架构参数。

        用法:
            agent = DQNAgent.from_checkpoint("results/models/profile_aggressive_best.pth")
            agent.epsilon = 0
        """
        import torch as _torch
        _device = device or (
            _torch.device("cuda") if _torch.cuda.is_available() else
            _torch.device("cpu")
        )
        ckpt = _torch.load(path, map_location=_device, weights_only=True)

        if "arch" not in ckpt:
            # 旧格式 checkpoint：降级到文件名推断
            name = path
            arch = {
                "state_dim":   6,
                "action_dim":  2,
                "use_double":  "double"  in name,
                "use_dueling": "dueling" in name,
            }
            print(f"[警告] checkpoint 不含架构信息，按文件名推断: {arch}")
        else:
            arch = ckpt["arch"]

        agent = cls(
            state_dim=arch["state_dim"],
            action_dim=arch["action_dim"],
            use_double=arch["use_double"],
            use_dueling=arch["use_dueling"],
            device=_device,
        )
        agent.q_network.load_state_dict(ckpt["q_network"])
        agent.target_network.load_state_dict(ckpt["target_network"])
        agent.epsilon    = ckpt.get("epsilon",    agent.epsilon_end)
        agent.learn_step = ckpt.get("learn_step", 0)
        print(f"Model loaded from {path}  |  arch={arch}")
        return agent
