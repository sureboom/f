"""
Flappy Bird DQN — 多模型同屏对比演示

用法:
  # 单模型（原有用法保持不变）
  python gui_demo.py --models results/models/profile_aggressive_best.pth

  # 多模型同屏对比（最多4个）
  python gui_demo.py --models results/models/profile_aggressive_best.pth \
                               results/models/profile_smooth_best.pth \
                               results/models/profile_conservative_best.pth \
                               results/models/double_dueling_default_best.pth

  # 加速播放
  python gui_demo.py --models ... --speed 2

操作:
  SPACE / R  : 立即重置所有小鸟
  Q / ESC    : 退出
  ↑ ↓        : 加速 / 减速
"""

import argparse
import os
import sys
import time
import pygame
import numpy as np

from env.flappy_env import FlappyBirdEnv
from env.config import (
    SCREEN_WIDTH, SCREEN_HEIGHT, FPS,
    BIRD_X, BIRD_WIDTH, BIRD_HEIGHT,
    PIPE_WIDTH, PIPE_GAP,
    WHITE, BLACK,
)
from rl.agent import DQNAgent


# ─────────────────────────────────────────────────────────────
#  视觉配置
# ─────────────────────────────────────────────────────────────
CELL_W  = 320      # 每个游戏面板的显示宽度（原始400→缩放）
CELL_H  = 480      # 每个游戏面板的显示高度（原始600→缩放）
STATS_W = 300      # 右侧统计面板宽度
FOOTER_H = 36      # 底部信息栏高度

PROFILE_COLORS = {
    "aggressive":   (255,  70,  87),
    "smooth":       ( 46, 213, 115),
    "conservative": (255, 165,   2),
    "default":      (180, 190, 200),
}
FALLBACK_COLORS = [
    ( 52, 152, 219),
    (155,  89, 182),
    (230, 126,  34),
    ( 26, 188, 156),
]

C_BG    = ( 12,  18,  36)
C_PANEL = ( 18,  26,  48)
C_BORDER= ( 35,  55,  90)
C_TEXT  = (220, 228, 245)
C_MUTED = ( 90, 110, 150)
C_ACCENT= (244, 208,  63)


# ─────────────────────────────────────────────────────────────
#  辅助函数
# ─────────────────────────────────────────────────────────────
def detect_profile(path):
    for p in ("aggressive", "conservative", "smooth"):
        if p in path.lower():
            return p
    return "default"

def detect_algorithm(agent):
    dueling = hasattr(agent.q_network, "value_stream")
    double  = agent.use_double
    if double and dueling: return "Double Dueling DQN"
    if double:             return "Double DQN"
    if dueling:            return "Dueling DQN"
    return "DQN"

def assign_color(profile, index):
    return PROFILE_COLORS.get(profile, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


# ─────────────────────────────────────────────────────────────
#  单模型状态容器
# ─────────────────────────────────────────────────────────────
class ModelSlot:
    def __init__(self, path, index):
        self.path    = path
        self.index   = index
        self.agent   = DQNAgent.from_checkpoint(path)
        self.agent.epsilon = 0
        self.profile   = detect_profile(path)
        self.algorithm = detect_algorithm(self.agent)
        self.color     = assign_color(self.profile, index)
        base = os.path.basename(path).replace(".pth", "")
        self.label = base[:22] + ("…" if len(base) > 22 else "")
        self.env = FlappyBirdEnv(
            render_mode=False,
            reward_profile=self.profile,
            use_prior_feature=(self.agent.state_dim == 6),
        )
        self.state        = self.env.reset()
        self.alive        = True
        self.episode      = 1
        self.score        = 0
        self.best_score   = 0
        self.total_scores = []
        self.flap_count   = 0
        self.step_count   = 0
        self.last_action  = 0

    def reset(self):
        self.state       = self.env.reset()
        self.alive       = True
        self.score       = 0
        self.flap_count  = 0
        self.step_count  = 0
        self.last_action = 0

    def step(self):
        if not self.alive:
            return
        action = self.agent.select_action(self.state, eval_mode=True)
        self.state, _, done = self.env.step(action)
        self.step_count += 1
        if action == 1:
            self.flap_count += 1
        self.last_action = action
        self.score = self.env.score
        if done:
            self.alive = False
            if self.score > self.best_score:
                self.best_score = self.score
            self.total_scores.append(self.score)

    @property
    def flap_rate(self):
        return self.flap_count / max(self.step_count, 1)

    @property
    def avg_score(self):
        return sum(self.total_scores) / len(self.total_scores) if self.total_scores else 0.0


# ─────────────────────────────────────────────────────────────
#  资源加载
# ─────────────────────────────────────────────────────────────
_ASSETS = os.path.join(os.path.dirname(__file__), "assets")

def load_assets():
    a = {}
    try:
        bg = pygame.image.load(os.path.join(_ASSETS, "background.png")).convert()
        a["bg"] = pygame.transform.scale(bg, (SCREEN_WIDTH, SCREEN_HEIGHT))
        pipe = pygame.image.load(os.path.join(_ASSETS, "pipe_green.png")).convert_alpha()
        a["pipe"] = pygame.transform.scale(pipe, (PIPE_WIDTH, SCREEN_HEIGHT))
        a["birds"] = []
        for nm in ("bird_up.png", "bird_mid.png", "bird_down.png"):
            img = pygame.image.load(os.path.join(_ASSETS, nm)).convert_alpha()
            a["birds"].append(pygame.transform.scale(img, (BIRD_WIDTH, BIRD_HEIGHT)))
    except Exception as e:
        print(f"[警告] 素材加载失败: {e}，使用几何图形")
    return a


# ─────────────────────────────────────────────────────────────
#  渲染单个游戏格子 → 400×600 Surface
# ─────────────────────────────────────────────────────────────
def render_cell(slot, assets, anim_idx, frame):
    surf = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))

    # 背景
    if not slot.alive:
        surf.fill((16, 10, 10))
    elif "bg" in assets:
        surf.blit(assets["bg"], (0, 0))
    else:
        surf.fill((135, 206, 235))

    if slot.alive:
        # 管道
        for pipe in slot.env.pipes:
            if "pipe" in assets:
                flipped = pygame.transform.flip(assets["pipe"], False, True)
                surf.blit(flipped, (int(pipe.x), 0),
                          (0, SCREEN_HEIGHT - pipe.gap_y, PIPE_WIDTH, pipe.gap_y))
                surf.blit(assets["pipe"], (int(pipe.x), pipe.gap_y + PIPE_GAP))
            else:
                pygame.draw.rect(surf, (34,139,34),
                                 (int(pipe.x), 0, PIPE_WIDTH, pipe.gap_y))
                pygame.draw.rect(surf, (34,139,34),
                                 (int(pipe.x), pipe.gap_y + PIPE_GAP,
                                  PIPE_WIDTH, SCREEN_HEIGHT))

        # 小鸟
        bird = slot.env.bird
        if "birds" in assets:
            angle   = max(-45, min(30, -bird.velocity * 3))
            rotated = pygame.transform.rotate(assets["birds"][anim_idx % 3], angle)
            # 主题色光晕
            glow = pygame.Surface((BIRD_WIDTH + 14, BIRD_HEIGHT + 14), pygame.SRCALPHA)
            pygame.draw.ellipse(glow, (*slot.color, 90),
                                (0, 0, BIRD_WIDTH + 14, BIRD_HEIGHT + 14))
            surf.blit(glow, (int(bird.x) - 7, int(bird.y) - 7))
            surf.blit(rotated, (int(bird.x), int(bird.y)))
        else:
            rect = bird.get_rect()
            pygame.draw.ellipse(surf, slot.color, rect)
            pygame.draw.ellipse(surf, WHITE,
                                pygame.Rect(rect.right-10, rect.top+4, 8, 8))
            pygame.draw.circle(surf, BLACK, (rect.right-6, rect.top+8), 3)

    # HUD
    f_lg = pygame.font.Font(None, 56)
    f_sm = pygame.font.Font(None, 24)

    # 得分（右上，带阴影）
    for dx, dy, col in [(2, 2, BLACK), (0, 0, WHITE)]:
        s = f_lg.render(str(slot.score), True, col)
        surf.blit(s, s.get_rect(topright=(SCREEN_WIDTH - 10 + dx, 10 + dy)))

    # 最高分
    surf.blit(f_sm.render(f"BEST  {slot.best_score}", True, C_ACCENT),
              (SCREEN_WIDTH - 100, 62))

    # 拍打率 & 步数（左上）
    fc = slot.color if slot.alive else C_MUTED
    surf.blit(f_sm.render(f"FLAP  {slot.flap_rate:.3f}", True, fc), (10, 10))
    surf.blit(f_sm.render(f"STEP  {slot.step_count}",    True, C_MUTED), (10, 34))

    # 死亡遮罩
    if not slot.alive:
        ov = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        ov.fill((0, 0, 0, 150))
        surf.blit(ov, (0, 0))
        df = pygame.font.Font(None, 68)
        ds = df.render("DEAD", True, (220, 60, 60))
        surf.blit(ds, ds.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2)))
        es = f_sm.render(f"Ep {slot.episode}  |  Score {slot.score}", True, WHITE)
        surf.blit(es, es.get_rect(center=(SCREEN_WIDTH//2, SCREEN_HEIGHT//2 + 46)))

    return surf


# ─────────────────────────────────────────────────────────────
#  渲染右侧统计面板
# ─────────────────────────────────────────────────────────────
def render_stats(slots, cell_h, round_num, frame, speed):
    surf = pygame.Surface((STATS_W, cell_h))
    surf.fill(C_PANEL)
    pygame.draw.line(surf, C_BORDER, (0, 0), (0, cell_h), 1)

    ft  = pygame.font.Font(None, 20)
    fv  = pygame.font.Font(None, 32)
    flg = pygame.font.Font(None, 48)

    y = 18
    surf.blit(ft.render("STRATEGY  COMPARISON", True, C_MUTED), (14, y)); y += 22
    pygame.draw.line(surf, C_BORDER, (14, y), (STATS_W-14, y)); y += 12

    # 全局最高分
    gb = max((s.best_score for s in slots), default=0)
    surf.blit(ft.render("GLOBAL BEST", True, C_MUTED), (14, y))
    gs = flg.render(str(gb), True, C_ACCENT)
    surf.blit(gs, (STATS_W - gs.get_width() - 14, y - 6))
    y += 34
    pygame.draw.line(surf, C_BORDER, (14, y), (STATS_W-14, y)); y += 12

    for slot in slots:
        col = slot.color if slot.alive else C_MUTED
        mark = "●" if slot.alive else "○"

        # 名称
        surf.blit(ft.render(f"{mark}  {slot.label}", True, col), (14, y)); y += 18
        surf.blit(ft.render(f"[{slot.profile.upper()}]  {slot.algorithm}", True, C_MUTED), (26, y)); y += 18

        # 得分行
        line = f"Now {slot.score:>4}  Best {slot.best_score:>4}  Avg {slot.avg_score:>5.1f}"
        surf.blit(ft.render(line, True, C_TEXT), (14, y)); y += 18

        # 拍打率进度条
        bar_w  = STATS_W - 28
        filled = int(min(slot.flap_rate, 1.0) * bar_w)
        pygame.draw.rect(surf, C_BORDER, (14, y, bar_w, 5), border_radius=2)
        if filled > 0:
            pygame.draw.rect(surf, col, (14, y, filled, 5), border_radius=2)
        surf.blit(ft.render(f"Flap Rate  {slot.flap_rate:.3f}", True, C_MUTED), (14, y+8)); y += 24

        # 轮次 & 步
        surf.blit(ft.render(f"Ep {slot.episode:>3}   Step {slot.step_count:>5}", True, C_MUTED), (14, y)); y += 18
        pygame.draw.line(surf, C_BORDER, (14, y+2), (STATS_W-14, y+2)); y += 14

    # 底部操作提示
    y = cell_h - 76
    pygame.draw.line(surf, C_BORDER, (14, y), (STATS_W-14, y)); y += 10
    surf.blit(ft.render(f"Round {round_num}   Frame {frame}   ×{speed}", True, C_ACCENT), (14, y)); y += 18
    surf.blit(ft.render("SPACE/R  Reset  |  ↑↓  Speed", True, C_MUTED), (14, y)); y += 16
    surf.blit(ft.render("Q/ESC    Quit", True, C_MUTED), (14, y))

    return surf


# ─────────────────────────────────────────────────────────────
#  主循环
# ─────────────────────────────────────────────────────────────
def run(args):
    n = len(args.models)
    assert 1 <= n <= 4, "最多同时显示 4 个模型"

    print(f"\n加载 {n} 个模型...")
    slots = []
    for i, path in enumerate(args.models):
        print(f"  [{i+1}] {path}")
        slots.append(ModelSlot(path, i))
    print("加载完成\n")

    pygame.init()
    total_w = n * CELL_W + STATS_W
    total_h = CELL_H + FOOTER_H
    screen  = pygame.display.set_mode((total_w, total_h))
    pygame.display.set_caption(f"Flappy Bird DQN — {n} 模型对比")
    clock  = pygame.time.Clock()
    assets = load_assets()
    ff     = pygame.font.Font(None, 22)

    running    = True
    speed      = args.speed
    frame      = 0
    anim_idx   = 0
    anim_timer = 0
    round_num  = 1

    def reset_all():
        nonlocal round_num
        round_num += 1
        for s in slots:
            s.episode += 1
            s.reset()

    while running:
        # 事件
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif event.key in (pygame.K_SPACE, pygame.K_r):
                    reset_all()
                elif event.key == pygame.K_UP:
                    speed = min(speed + 1, 10)
                elif event.key == pygame.K_DOWN:
                    speed = max(speed - 1, 1)

        # 仿真步
        for _ in range(speed):
            frame += 1
            anim_timer += 1
            if anim_timer % 5 == 0:
                anim_idx = (anim_idx + 1) % 3
            for slot in slots:
                slot.step()

        # 全死 → 短暂停顿后重置
        if all(not s.alive for s in slots):
            # 渲染一帧死亡状态
            screen.fill(C_BG)
            for i, slot in enumerate(slots):
                cs = render_cell(slot, assets, anim_idx, frame)
                screen.blit(pygame.transform.scale(cs, (CELL_W, CELL_H)), (i * CELL_W, 0))
                pygame.draw.rect(screen, slot.color, (i * CELL_W, 0, CELL_W, 4))
            screen.blit(render_stats(slots, CELL_H, round_num, frame, speed),
                        (n * CELL_W, 0))
            pygame.display.flip()
            pygame.time.wait(500)
            reset_all()
            continue

        # 渲染
        screen.fill(C_BG)

        for i, slot in enumerate(slots):
            cell = render_cell(slot, assets, anim_idx, frame)
            screen.blit(pygame.transform.scale(cell, (CELL_W, CELL_H)), (i * CELL_W, 0))

            # 顶部彩色条
            col = slot.color if slot.alive else (50, 50, 60)
            pygame.draw.rect(screen, col, (i * CELL_W, 0, CELL_W, 4))

            # 格子分隔线
            if i > 0:
                pygame.draw.line(screen, C_BORDER,
                                 (i * CELL_W, 0), (i * CELL_W, CELL_H), 1)

            # 模型标签（格子底部）
            lb = ff.render(slot.label, True, col)
            screen.blit(lb, (i * CELL_W + (CELL_W - lb.get_width()) // 2,
                              CELL_H - lb.get_height() - 6))

        # 统计面板
        screen.blit(render_stats(slots, CELL_H, round_num, frame, speed),
                    (n * CELL_W, 0))

        # 底部栏
        pygame.draw.rect(screen, C_PANEL, (0, CELL_H, total_w, FOOTER_H))
        pygame.draw.line(screen, C_BORDER, (0, CELL_H), (total_w, CELL_H))
        for i, slot in enumerate(slots):
            bx = i * CELL_W + 8
            by = CELL_H + 7
            bw = CELL_W - 16
            bh = FOOTER_H - 14
            col = slot.color if slot.alive else (45, 45, 55)
            pygame.draw.rect(screen, col, (bx, by, bw, bh), border_radius=3)
            txt = ff.render(f"{slot.profile.upper()}  {slot.score}", True,
                            BLACK if slot.alive else C_MUTED)
            screen.blit(txt, (bx + (bw - txt.get_width()) // 2,
                               by + (bh - txt.get_height()) // 2))

        # 速度标记（右下）
        sv = ff.render(f"×{speed}", True, C_ACCENT)
        screen.blit(sv, (total_w - sv.get_width() - 10,
                         CELL_H + (FOOTER_H - sv.get_height()) // 2))

        pygame.display.flip()
        clock.tick(FPS)

    # 退出统计
    print(f"\n{'='*60}")
    print(f"{'模型':<28} {'总局':>5} {'均分':>8} {'最高':>6} {'拍打率':>8}")
    print("-" * 60)
    for s in slots:
        print(f"{s.label:<28} {s.episode:>5} "
              f"{s.avg_score:>8.2f} {s.best_score:>6} {s.flap_rate:>8.3f}")
    print("=" * 60)

    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Flappy Bird DQN 多模型对比演示",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--models", nargs="+", required=True,
                        metavar="MODEL_PATH",
                        help="一个或多个 .pth 路径（最多4个）")
    parser.add_argument("--speed", type=int, default=1,
                        choices=range(1, 11),
                        help="初始仿真速度（1~10，默认1）")
    args = parser.parse_args()
    if len(args.models) > 4:
        print("[错误] 最多同时显示 4 个模型"); sys.exit(1)
    run(args)
