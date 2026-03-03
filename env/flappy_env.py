"""
Flappy Bird 强化学习环境（毕设增强版）

创新点实现：
  创新点1 — 结构化密集奖励：存活+通过+靠近中心，三层叠加
  创新点2 — 控制平滑性约束：连续拍打施加惩罚，抑制抽搐飞行
  创新点3 — 偏好模式切换：激进型/稳健型/平滑型，通过 reward_profile 参数选择
  创新点4 — 先验引导特征：dist_to_gap_center 作为第6维关键状态特征

状态空间 (6维):
    0. bird_y_norm       : 小鸟Y位置归一化 [0,1]
    1. velocity_norm     : 速度归一化 [0,1]
    2. pipe_x_norm       : 到下一管道水平距离归一化 [0,1]
    3. pipe_top_norm     : 管道上边界归一化 [0,1]
    4. pipe_bottom_norm  : 管道下边界归一化 [0,1]
    5. dist_to_gap_norm  : 小鸟中心到间隙中心的有符号距离（创新点4）

动作空间 (2): 0=不跳, 1=跳跃
"""

import os
import pygame
import random
import numpy as np
from env.config import *

# ── Ubuntu 服务器 headless 保护 ──────────────────────────────────────────
# 训练时 render_mode=False，pygame 不需要真实显示器。
# 但 pygame.init() 仍会尝试连接 X11，在无显示器的服务器上会报错：
#   "No available video device" / "cannot connect to X server"
# 解决方案：在 import pygame 之前强制设置 SDL 使用虚拟视频驱动。
# 仅当环境变量未设置时才覆盖（保留用户自定义配置的权利）。
if "DISPLAY" not in os.environ and "SDL_VIDEODRIVER" not in os.environ:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"

_ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")


class Bird:
    def __init__(self):
        self.x        = BIRD_X
        self.y        = SCREEN_HEIGHT // 2
        self.velocity = 0
        self.width    = BIRD_WIDTH
        self.height   = BIRD_HEIGHT

    def flap(self):
        self.velocity = FLAP_STRENGTH

    def update(self):
        self.velocity += GRAVITY
        self.velocity  = min(self.velocity, 10)
        self.y        += self.velocity

    def get_rect(self):
        return pygame.Rect(int(self.x), int(self.y), self.width, self.height)

    def get_center(self):
        return self.y + self.height / 2


class Pipe:
    def __init__(self, x):
        self.x     = x
        self.width = PIPE_WIDTH
        min_y      = 100
        max_y      = SCREEN_HEIGHT - PIPE_GAP - 100
        if max_y <= min_y:
            min_y, max_y = 50, SCREEN_HEIGHT - PIPE_GAP - 50
        self.gap_y  = random.randint(min_y, max_y)
        self.passed = False

    def update(self):
        self.x -= PIPE_SPEED

    def get_rects(self):
        top    = pygame.Rect(int(self.x), 0, self.width, self.gap_y)
        bottom = pygame.Rect(int(self.x), self.gap_y + PIPE_GAP,
                             self.width, SCREEN_HEIGHT - self.gap_y - PIPE_GAP)
        return top, bottom

    def get_gap_center(self):
        return self.gap_y + PIPE_GAP / 2


class FlappyBirdEnv:
    """
    Flappy Bird RL 环境

    Args:
        render_mode    : 是否渲染画面
        reward_profile : 奖励偏好配置名称，可选 'default' / 'aggressive' /
                         'conservative' / 'smooth'；也可传入自定义字典
        use_prior_feature : 是否加入 dist_to_gap 先验特征（创新点4消融用）
    """

    def __init__(self, render_mode=False, reward_profile="default",
                 use_prior_feature=True):
        self.render_mode       = render_mode
        self.use_prior_feature = use_prior_feature

        # ---- 加载奖励配置（创新点 1 & 2 & 3） ----
        if isinstance(reward_profile, dict):
            profile = reward_profile
        else:
            profile = REWARD_PROFILES.get(reward_profile, REWARD_PROFILES["default"])

        self.r_survive      = profile["r_survive"]
        self.r_pass         = profile["r_pass"]
        self.r_crash        = profile["r_crash"]
        self.r_center_max   = profile["r_center_max"]
        self.r_flap_penalty = profile["r_flap_penalty"]
        self.profile_name   = reward_profile if isinstance(reward_profile, str) else "custom"

        # 状态维度：有/无先验特征时分别为 6 / 5
        self.state_dim  = 6 if use_prior_feature else 5
        self.action_dim = 2

        self.screen = self.clock = self.font = None
        self.bird   = None
        self.pipes  = []
        self.score  = self.steps = 0

        # 创新点2：追踪上一步动作，用于判断连续拍打
        self.last_action = 0

        # 渲染素材
        self.background_img = None
        self.pipe_img        = None
        self.bird_images     = []
        self.anim_index      = 0
        self.anim_timer      = 0

        # 统计：记录本局拍打次数（用于平滑性分析）
        self.flap_count = 0

    # ------------------------------------------------------------------ #
    #  内部辅助                                                            #
    # ------------------------------------------------------------------ #

    def _load_assets(self):
        try:
            bg = pygame.image.load(
                os.path.join(_ASSETS_DIR, "background.png")).convert()
            self.background_img = pygame.transform.scale(bg, (SCREEN_WIDTH, SCREEN_HEIGHT))

            pipe_raw  = pygame.image.load(
                os.path.join(_ASSETS_DIR, "pipe_green.png")).convert_alpha()
            self.pipe_img = pygame.transform.scale(pipe_raw, (PIPE_WIDTH, SCREEN_HEIGHT))

            for name in ("bird_up.png", "bird_mid.png", "bird_down.png"):
                img = pygame.image.load(
                    os.path.join(_ASSETS_DIR, name)).convert_alpha()
                self.bird_images.append(
                    pygame.transform.scale(img, (BIRD_WIDTH, BIRD_HEIGHT)))
        except Exception as e:
            print(f"[警告] 素材加载失败: {e}，回退几何图形模式")

    def _init_pygame(self):
        if self.screen is None and self.render_mode:
            pygame.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption(f"Flappy Bird DQN [{self.profile_name}]")
            self._load_assets()
            self.clock = pygame.time.Clock()
            self.font  = pygame.font.Font(None, 30)

    def _get_next_pipe(self):
        """返回小鸟前方最近的管道，若无则返回 None"""
        for pipe in self.pipes:
            if pipe.x + pipe.width > self.bird.x:
                return pipe
        return None

    def _get_state(self):
        """
        构造状态向量。

        创新点4：dist_to_gap 提供目标导向先验，使网络无需从
        绝对坐标中隐式学习"偏差"概念，显著加速早期收敛。
        """
        next_pipe = self._get_next_pipe()
        if next_pipe is None:
            base = np.array([0.5, 0.5, 1.0, 0.5, 0.5], dtype=np.float32)
            return np.append(base, 0.0).astype(np.float32) if self.use_prior_feature else base

        bird_y_norm    = np.clip(self.bird.y / SCREEN_HEIGHT, 0.0, 1.0)
        velocity_norm  = np.clip((self.bird.velocity + 10) / 20, 0.0, 1.0)
        pipe_x_norm    = np.clip(
            (next_pipe.x - self.bird.x) / SCREEN_WIDTH, 0.0, 1.0)
        pipe_top_norm    = next_pipe.gap_y / SCREEN_HEIGHT
        pipe_bottom_norm = (next_pipe.gap_y + PIPE_GAP) / SCREEN_HEIGHT

        base = np.array([bird_y_norm, velocity_norm, pipe_x_norm,
                         pipe_top_norm, pipe_bottom_norm], dtype=np.float32)

        if self.use_prior_feature:
            gap_center  = next_pipe.get_gap_center()
            dist_to_gap = (self.bird.get_center() - gap_center) / SCREEN_HEIGHT
            return np.append(base, dist_to_gap).astype(np.float32)
        return base

    # ------------------------------------------------------------------ #
    #  公共接口                                                            #
    # ------------------------------------------------------------------ #

    def reset(self):
        self.bird        = Bird()
        self.pipes       = [Pipe(SCREEN_WIDTH + 150)]
        self.score       = 0
        self.steps       = 0
        self.last_action = 0
        self.flap_count  = 0
        return self._get_state()

    def step(self, action):
        """
        执行动作，返回 (next_state, reward, done)。

        奖励构成（创新点 1 + 2）：
            reward = r_survive                          # 存活
                   + r_pass         (if 通过管道)       # 目标达成
                   + r_center_max × 中心接近度           # 密集引导
                   + r_flap_penalty (if 连续拍打)        # 平滑约束
                   | r_crash        (if 碰撞)            # 终止惩罚
        """
        self.steps += 1

        if self.render_mode:
            self.anim_timer += 1
            if self.anim_timer % 5 == 0:
                self.anim_index = (self.anim_index + 1) % 3

        if action == 1:
            self.bird.flap()
            self.flap_count += 1

        self.bird.update()
        for pipe in self.pipes:
            pipe.update()
        self.pipes = [p for p in self.pipes if p.x > -PIPE_WIDTH - 50]
        if not self.pipes or self.pipes[-1].x < SCREEN_WIDTH - PIPE_DISTANCE:
            self.pipes.append(Pipe(SCREEN_WIDTH + 50))

        # ---- 奖励计算（创新点 1） ----
        reward   = self.r_survive
        passed   = False

        for pipe in self.pipes:
            if not pipe.passed and pipe.x + pipe.width < self.bird.x:
                pipe.passed = True
                self.score += 1
                reward      = self.r_pass
                passed      = True
                break

        if not passed:
            next_pipe = self._get_next_pipe()
            if next_pipe and next_pipe.x < SCREEN_WIDTH and next_pipe.x > self.bird.x - 50:
                gap_center  = next_pipe.get_gap_center()
                dist        = abs(self.bird.get_center() - gap_center)
                if dist < PIPE_GAP / 2:
                    reward += self.r_center_max * (1 - dist / (PIPE_GAP / 2))

        # ---- 控制平滑性约束（创新点 2） ----
        # 连续两步都拍打时施加惩罚，鼓励 agent 利用重力惯性飞行
        if action == 1 and self.last_action == 1 and self.r_flap_penalty != 0:
            reward += self.r_flap_penalty

        self.last_action = action

        # ---- 碰撞检测 ----
        done = False
        if self.bird.y <= 0 or self.bird.y + self.bird.height >= SCREEN_HEIGHT:
            done   = True
            reward = self.r_crash

        if not done:
            bird_rect = self.bird.get_rect()
            for pipe in self.pipes:
                if abs(pipe.x - self.bird.x) < 100:
                    tr, br = pipe.get_rects()
                    if bird_rect.colliderect(tr) or bird_rect.colliderect(br):
                        done   = True
                        reward = self.r_crash
                        break

        if self.steps >= MAX_STEPS:
            done = True

        return self._get_state(), reward, done

    def get_episode_stats(self):
        """返回本局统计信息（用于平滑性分析）"""
        flap_rate = self.flap_count / max(self.steps, 1)
        return {
            "score":      self.score,
            "steps":      self.steps,
            "flap_count": self.flap_count,
            "flap_rate":  flap_rate,   # 拍打频率，越低越平滑
        }

    def render(self, info_text=None):
        if not self.render_mode:
            return True
        self._init_pygame()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

        if self.background_img:
            self.screen.blit(self.background_img, (0, 0))
        else:
            self.screen.fill(BLUE)

        for pipe in self.pipes:
            if self.pipe_img:
                flipped = pygame.transform.flip(self.pipe_img, False, True)
                self.screen.blit(flipped, (pipe.x, 0),
                                 (0, SCREEN_HEIGHT - pipe.gap_y, PIPE_WIDTH, pipe.gap_y))
                self.screen.blit(self.pipe_img, (pipe.x, pipe.gap_y + PIPE_GAP))
            else:
                tr, br = pipe.get_rects()
                pygame.draw.rect(self.screen, GREEN, tr)
                pygame.draw.rect(self.screen, GREEN, br)

        if self.bird_images:
            angle   = -self.bird.velocity * 3
            rotated = pygame.transform.rotate(self.bird_images[self.anim_index], angle)
            self.screen.blit(rotated, (self.bird.x, self.bird.y))
        else:
            pygame.draw.ellipse(self.screen, YELLOW, self.bird.get_rect())

        self.screen.blit(self.font.render(f"Score: {self.score}", True, WHITE), (10, 10))
        self.screen.blit(self.font.render(f"Step:  {self.steps}", True, WHITE), (10, 38))
        self.screen.blit(self.font.render(f"Mode:  {self.profile_name}", True, WHITE), (10, 66))
        if info_text:
            self.screen.blit(self.font.render(info_text, True, WHITE), (10, 94))

        pygame.display.flip()
        self.clock.tick(FPS)
        return True

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = self.clock = self.font = None
