#!/bin/bash
# ═══════════════════════════════════════════════════════════════
#  Flappy Bird DQN — Ubuntu + NVIDIA 一键部署脚本
#  使用方法: bash setup_ubuntu.sh
# ═══════════════════════════════════════════════════════════════
set -e   # 任意命令失败立即退出

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log()  { echo -e "${GREEN}[✓]${NC} $1"; }
warn() { echo -e "${YELLOW}[!]${NC} $1"; }
err()  { echo -e "${RED}[✗]${NC} $1"; exit 1; }
info() { echo -e "${BLUE}[→]${NC} $1"; }

echo ""
echo "═══════════════════════════════════════════════════════"
echo "   Flappy Bird DQN — Ubuntu / NVIDIA 部署脚本"
echo "═══════════════════════════════════════════════════════"
echo ""

# ── 1. 系统检查 ──────────────────────────────────────────────
info "检查系统环境..."

# 检查 Python 版本
PYTHON_VER=$(python3 --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo $PYTHON_VER | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VER | cut -d. -f2)
if [ "$PYTHON_MAJOR" -lt 3 ] || [ "$PYTHON_MINOR" -lt 10 ]; then
    err "Python 版本需要 >= 3.10，当前版本: $PYTHON_VER"
fi
log "Python $PYTHON_VER"

# 检查 NVIDIA GPU
if ! command -v nvidia-smi &> /dev/null; then
    warn "未检测到 nvidia-smi，将使用 CPU 模式训练（速度较慢）"
    CUDA_VERSION=""
else
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)
    log "GPU: $GPU_INFO"
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
    log "CUDA Version: $CUDA_VERSION"
fi

# ── 2. 创建虚拟环境 ───────────────────────────────────────────
info "创建 Python 虚拟环境..."
if [ -d "venv" ]; then
    warn "venv 目录已存在，跳过创建"
else
    python3 -m venv venv
    log "虚拟环境创建完成: ./venv"
fi

source venv/bin/activate
log "已激活虚拟环境"

pip install --upgrade pip --quiet

# ── 3. 安装 PyTorch（根据 CUDA 版本自动选择） ─────────────────
info "安装 PyTorch..."

if [ -z "$CUDA_VERSION" ]; then
    warn "无 GPU，安装 CPU 版本 PyTorch"
    pip install torch torchvision --quiet
else
    CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d. -f1)
    CUDA_MINOR=$(echo $CUDA_VERSION | cut -d. -f2)

    if [ "$CUDA_MAJOR" -ge 12 ] && [ "$CUDA_MINOR" -ge 4 ]; then
        TORCH_URL="https://download.pytorch.org/whl/cu124"
        CUDA_TAG="cu124"
    elif [ "$CUDA_MAJOR" -ge 12 ] && [ "$CUDA_MINOR" -ge 1 ]; then
        TORCH_URL="https://download.pytorch.org/whl/cu121"
        CUDA_TAG="cu121"
    elif [ "$CUDA_MAJOR" -ge 11 ] && [ "$CUDA_MINOR" -ge 8 ]; then
        TORCH_URL="https://download.pytorch.org/whl/cu118"
        CUDA_TAG="cu118"
    else
        warn "CUDA $CUDA_VERSION 版本较旧，尝试安装 cu118 版本 PyTorch"
        TORCH_URL="https://download.pytorch.org/whl/cu118"
        CUDA_TAG="cu118"
    fi

    info "安装 PyTorch (${CUDA_TAG})..."
    pip install torch torchvision --index-url "$TORCH_URL" --quiet
    log "PyTorch 安装完成 (${CUDA_TAG})"
fi

# ── 4. 安装其他依赖 ────────────────────────────────────────────
info "安装项目依赖..."
pip install pygame numpy matplotlib tqdm --quiet
log "依赖安装完成"

# ── 5. pygame headless 配置 ────────────────────────────────────
info "配置 pygame headless 模式..."

# Ubuntu 服务器通常没有显示器，需要虚拟显示支持
# 训练时代码已内置 SDL_VIDEODRIVER=dummy，无需额外配置
# 若需要 gui_demo.py，需要安装 Xvfb

if command -v apt-get &> /dev/null; then
    info "检测到 apt，安装虚拟显示依赖 (xvfb)..."
    sudo apt-get install -y xvfb libsdl2-dev --quiet 2>/dev/null || \
        warn "xvfb 安装失败（可能需要 sudo 权限），gui_demo.py 将无法在无显示器环境下运行"
else
    warn "非 apt 系统，请手动安装 xvfb 以支持 gui_demo.py"
fi

# ── 6. 创建输出目录 ────────────────────────────────────────────
mkdir -p results/models
log "创建 results/ 目录"

# ── 7. 写入启动器脚本 ──────────────────────────────────────────
info "生成快捷启动脚本..."

cat > run_train.sh << 'TRAIN_EOF'
#!/bin/bash
# 快速训练启动器
source venv/bin/activate
python train.py \
    --algorithm double_dueling \
    --profile default \
    --episodes 1000 \
    --device cuda \
    --seed 42 \
    "$@"
TRAIN_EOF

cat > run_ablations.sh << 'ABL_EOF'
#!/bin/bash
# 一键运行所有消融实验
source venv/bin/activate
set -e

echo "=== 创新点4：先验特征消融 ==="
python ablation_feature.py --episodes 800 --seed 42

echo "=== 创新点1：结构化奖励消融 ==="
python ablation_reward.py --episodes 800 --seed 42

echo "=== 创新点2：平滑约束消融 ==="
python ablation_smooth.py --episodes 600 --seed 42

echo "=== 创新点3：偏好对比 ==="
python compare_profiles.py --episodes 1000 --seed 42

echo "=== 所有消融实验完成！结果在 results/ 目录 ==="
ABL_EOF

cat > run_demo.sh << 'DEMO_EOF'
#!/bin/bash
# 带虚拟显示的 gui_demo 启动器（需要 xvfb）
source venv/bin/activate
MODEL=${1:-"results/models/double_dueling_default_best.pth"}
if command -v Xvfb &> /dev/null; then
    Xvfb :99 -screen 0 1024x768x24 &
    XVFB_PID=$!
    export DISPLAY=:99
    python gui_demo.py --model "$MODEL"
    kill $XVFB_PID 2>/dev/null
else
    echo "Xvfb 未安装，无法运行 GUI demo"
    echo "安装命令: sudo apt-get install xvfb"
fi
DEMO_EOF

chmod +x run_train.sh run_ablations.sh run_demo.sh
log "启动脚本生成完成"

# ── 8. 验证安装 ────────────────────────────────────────────────
info "验证安装..."

python3 -c "
import torch
import pygame
import numpy
import matplotlib

print(f'torch     : {torch.__version__}')
print(f'CUDA ok   : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU       : {torch.cuda.get_device_name(0)}')
    print(f'CUDA ver  : {torch.version.cuda}')
print(f'pygame    : {pygame.__version__}')
print(f'numpy     : {numpy.__version__}')
print(f'matplotlib: {matplotlib.__version__}')
"
log "所有依赖验证通过"

# ── 9. 完成提示 ─────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════"
echo -e "${GREEN}  部署完成！${NC}"
echo "═══════════════════════════════════════════════════════"
echo ""
echo "  激活环境:      source venv/bin/activate"
echo ""
echo "  开始训练:      bash run_train.sh"
echo "  指定 GPU:      python train.py --device cuda:0 --episodes 1000"
echo "  多 GPU 信息:   python -c \"from utils import print_gpu_info; print_gpu_info()\""
echo ""
echo "  所有消融实验:  bash run_ablations.sh"
echo "  GUI 演示:      bash run_demo.sh [模型路径]"
echo ""
echo "  评估模型:"
echo "    python eval.py --model results/models/double_dueling_default_best.pth"
echo ""
