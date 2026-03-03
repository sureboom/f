"""
Flappy Bird 游戏配置文件 — 所有游戏参数的中心化配置
"""

# ============= 屏幕设置 =============
SCREEN_WIDTH  = 400
SCREEN_HEIGHT = 600
FPS           = 90

# ============= 小鸟设置 =============
BIRD_X        = 80
BIRD_WIDTH    = 34
BIRD_HEIGHT   = 24
GRAVITY       = 0.35
FLAP_STRENGTH = -6.5

# ============= 管道设置 =============
PIPE_WIDTH    = 70
PIPE_GAP      = 140
PIPE_SPEED    = 2.5
PIPE_DISTANCE = 150

# ============= 训练限制 =============
MAX_STEPS = 5000

# ============= 结构化奖励权重（创新点 1 & 2 & 3） =============
# 基础奖励
R_SURVIVE      =  0.01   # 存活基础奖励
R_PASS         =  10.0   # 通过管道奖励
R_CRASH        = -10.0   # 碰撞惩罚
# 密集引导奖励（创新点 1）
R_CENTER_MAX   =  0.1    # 靠近间隙中心最大奖励
# 控制平滑性惩罚（创新点 2）
R_FLAP_PENALTY = -0.05   # 连续拍打惩罚（抑制抽搐行为）

# ============= 偏好模式预设（创新点 3） =============
# 每种模式用字典覆盖上面的权重
REWARD_PROFILES = {
    "default": {
        "r_survive":      0.01,
        "r_pass":         10.0,
        "r_crash":       -10.0,
        "r_center_max":   0.1,
        "r_flap_penalty": 0.0,   # 关闭平滑约束（基准）
    },
    "aggressive": {
        # 激进型：重视得分，弱化安全边距，无平滑约束
        "r_survive":      0.01,
        "r_pass":         15.0,
        "r_crash":        -5.0,
        "r_center_max":   0.05,
        "r_flap_penalty": 0.0,
    },
    "conservative": {
        # 稳健型：重视安全，强化靠近中心，加入平滑约束
        "r_survive":      0.02,
        "r_pass":         10.0,
        "r_crash":       -15.0,
        "r_center_max":   0.2,
        "r_flap_penalty": -0.05,
    },
    "smooth": {
        # 纯平滑型：专门测试控制平滑性约束效果
        "r_survive":      0.01,
        "r_pass":         10.0,
        "r_crash":       -10.0,
        "r_center_max":   0.1,
        "r_flap_penalty": -0.1,
    },
}

# ============= 颜色定义 =============
WHITE  = (255, 255, 255)
BLACK  = (0,   0,   0)
RED    = (255, 0,   0)
GREEN  = (0,   255, 0)
BLUE   = (135, 206, 235)
YELLOW = (255, 255, 0)
