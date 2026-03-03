"""
公共工具函数
"""

import os
import random
import numpy as np
import torch


def get_device(device_str: str = None) -> torch.device:
    """
    统一的设备选择函数。

    Args:
        device_str: 指定设备字符串，如 "cuda"、"cuda:0"、"cuda:1"、"cpu"。
                    为 None 时自动选择：优先 CUDA，无 GPU 则 CPU。
    Returns:
        torch.device
    """
    if device_str is not None:
        device = torch.device(device_str)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        idx  = device.index if device.index is not None else 0
        name = torch.cuda.get_device_name(idx)
        mem  = torch.cuda.get_device_properties(idx).total_memory / 1024 ** 3
        vram_used = torch.cuda.memory_allocated(idx) / 1024 ** 3
        print(f"Device  : {device}  [{name}]")
        print(f"VRAM    : {mem:.1f} GB total  /  {vram_used:.2f} GB used")
        print(f"CUDA    : {torch.version.cuda}")
        print(f"cuDNN   : {torch.backends.cudnn.version()}")
    else:
        print(f"Device  : CPU  (no CUDA GPU detected)")

    return device


def set_seed(seed: int, deterministic: bool = True) -> None:
    """
    统一设置所有随机种子，确保实验可复现。

    Args:
        seed        : 随机种子
        deterministic: True = 完全确定性（实验复现用，略慢）
                       False = 允许 cuDNN 自动调优（生产加速用）
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)   # 多卡同步

    if deterministic:
        # 完全确定性：每次运行结果相同，用于消融实验和论文复现
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        # 性能模式：cuDNN 自动选择最快的卷积算法，速度可提升 10~30%
        # 注意：相同种子下结果可能有微小浮点差异
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark     = True


def print_gpu_info() -> None:
    """打印所有可用 GPU 的信息，用于多卡环境的调试。"""
    if not torch.cuda.is_available():
        print("No CUDA GPU available.")
        return

    count = torch.cuda.device_count()
    print(f"\n{'='*50}")
    print(f"CUDA available: {count} GPU(s)")
    for i in range(count):
        p    = torch.cuda.get_device_properties(i)
        mem  = p.total_memory / 1024 ** 3
        print(f"  cuda:{i}  {p.name}  {mem:.1f} GB  "
              f"SM×{p.multi_processor_count}  "
              f"CUDA cap {p.major}.{p.minor}")
    print(f"{'='*50}\n")
