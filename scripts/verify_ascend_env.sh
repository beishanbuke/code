#!/bin/bash

# POPE 昇腾 NPU 环境验证脚本
# 快速检查环境配置是否正确

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

CHECKS_PASSED=0
CHECKS_FAILED=0

check_pass() {
    echo -e "${GREEN}✓${NC} $1"
    ((CHECKS_PASSED++))
}

check_fail() {
    echo -e "${RED}✗${NC} $1"
    ((CHECKS_FAILED++))
}

check_warn() {
    echo -e "${YELLOW}⚠${NC} $1"
}

check_info() {
    echo -e "${BLUE}ℹ${NC} $1"
}

echo "=========================================="
echo "POPE 昇腾 NPU 环境验证"
echo "=========================================="
echo ""

# 1. 检查 CANN 环境
echo -e "${BLUE}[1/7] 检查 CANN 环境...${NC}"
if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    if [ -n "$ASCEND_TOOLKIT_HOME" ]; then
        check_pass "CANN 已加载: $ASCEND_TOOLKIT_HOME"
    else
        check_warn "CANN 配置文件存在但环境变量未设置"
    fi
else
    check_fail "CANN 未安装或路径不正确"
    check_info "请先安装 CANN 或检查路径"
fi
echo ""

# 2. 检查 npu-smi
echo -e "${BLUE}[2/7] 检查 NPU 驱动...${NC}"
if command -v npu-smi &> /dev/null; then
    check_pass "npu-smi 命令可用"
    npu-smi info 2>/dev/null | head -10 | sed 's/^/    /' || true
else
    check_warn "npu-smi 未找到（可能在计算节点可用）"
fi
echo ""

# 3. 检查 Python 和 PyTorch
echo -e "${BLUE}[3/7] 检查 Python 和 PyTorch...${NC}"
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
check_info "Python 版本: $PYTHON_VERSION"

if python3 -c "import torch" 2>/dev/null; then
    TORCH_VERSION=$(python3 -c "import torch; print(torch.__version__)")
    check_pass "PyTorch: $TORCH_VERSION"
else
    check_fail "PyTorch 未安装"
fi

if python3 -c "import torch_npu" 2>/dev/null; then
    NPU_VERSION=$(python3 -c "import torch_npu; print(torch_npu.__version__)")
    check_pass "torch_npu: $NPU_VERSION"
    
    # 检查 NPU 可用性
    NPU_AVAILABLE=$(python3 -c "import torch; print(torch.npu.is_available())" 2>/dev/null || echo "False")
    NPU_COUNT=$(python3 -c "import torch; print(torch.npu.device_count())" 2>/dev/null || echo "0")
    
    if [ "$NPU_AVAILABLE" = "True" ]; then
        check_pass "NPU 可用，设备数: $NPU_COUNT"
        python3 -c "import torch; [print(f'    NPU {i}: {torch.npu.get_device_name(i)}') for i in range(torch.npu.device_count())]" 2>/dev/null || true
    else
        check_warn "NPU 不可用（可能运行在 CPU-only 节点）"
    fi
else
    check_fail "torch_npu 未安装"
    check_info "运行: pip install torch_npu==2.6.0.post5"
fi
echo ""

# 4. 检查项目依赖
echo -e "${BLUE}[4/7] 检查项目依赖...${NC}"
DEPS=("transformers" "accelerate" "datasets" "deepspeed" "hydra-core" "omegaconf")
for dep in "${DEPS[@]}"; do
    if python3 -c "import $dep" 2>/dev/null; then
        check_pass "$dep"
    else
        check_fail "$dep"
    fi
done
echo ""

# 5. 检查 pipelinerl
echo -e "${BLUE}[5/7] 检查 POPE 项目...${NC}"
if [ -d "/data/user/user77/self/code" ]; then
    check_pass "代码目录存在: /data/user/user77/self/code"
    
    if python3 -c "import sys; sys.path.insert(0, '/data/user/user77/self/code'); from pipelinerl.ascend_utils import IS_ASCEND" 2>/dev/null; then
        IS_ASCEND=$(python3 -c "import sys; sys.path.insert(0, '/data/user/user77/self/code'); from pipelinerl.ascend_utils import IS_ASCEND; print(IS_ASCEND)" 2>/dev/null || echo "False")
        if [ "$IS_ASCEND" = "True" ]; then
            check_pass "昇腾适配模块 (IS_ASCEND=True)"
        else
            check_warn "昇腾适配模块 (IS_ASCEND=False)"
        fi
    else
        check_warn "pipelinerl.ascend_utils 未找到"
    fi
else
    check_fail "代码目录不存在: /data/user/user77/self/code"
fi
echo ""

# 6. 检查数据集
echo -e "${BLUE}[6/7] 检查数据集...${NC}"
DATASET_ROOT="/data/user/user77/self/data/pope_datasets"
if [ -d "$DATASET_ROOT" ]; then
    check_pass "数据集目录存在"
    
    count=$(find "$DATASET_ROOT" -maxdepth 1 -type d 2>/dev/null | wc -l)
    count=$((count - 1))
    check_info "数据集子目录数: $count"
    
    ls -d "$DATASET_ROOT"/*/ 2>/dev/null | head -5 | xargs -I {} basename {} | sed 's/^/    /' | while read dir; do
        echo -e "    - $dir"
    done
else
    check_warn "数据集目录不存在: $DATASET_ROOT"
fi
echo ""

# 7. 检查配置文件
echo -e "${BLUE}[7/7] 检查配置文件...${NC}"
CONFIGS=(
    "/data/user/user77/self/code/conf/ascend_base.yaml"
    "/data/user/user77/self/code/conf/ascend_math.yaml"
    "/data/user/user77/self/code/conf/deepspeed/ascend_stage3_bf16.json"
)
for cfg in "${CONFIGS[@]}"; do
    if [ -f "$cfg" ]; then
        check_pass "$(basename $cfg)"
    else
        check_fail "$(basename $cfg) 不存在"
    fi
done
echo ""

# 总结
echo "=========================================="
echo "验证结果"
echo "=========================================="
echo -e "通过: ${GREEN}$CHECKS_PASSED${NC}"
echo -e "失败: ${RED}$CHECKS_FAILED${NC}"
echo ""

if [ $CHECKS_FAILED -eq 0 ]; then
    echo -e "${GREEN}✓ 环境配置正确！可以开始训练。${NC}"
    echo ""
    echo "启动命令:"
    echo -e "  ${BLUE}cd /data/user/user77/self/code${NC}"
    echo -e "  ${BLUE}source /usr/local/Ascend/ascend-toolkit/set_env.sh${NC}"
    echo -e "  ${BLUE}./scripts/start_ascend_training.sh${NC}"
    exit 0
else
    echo -e "${YELLOW}⚠ 环境配置不完整，请修复失败项${NC}"
    echo ""
    echo "快速修复:"
    echo -e "  ${BLUE}./install_ascend.sh${NC}  # 一键安装"
    echo -e "  ${BLUE}cat ASCEND_ONE_CLICK_SETUP.md${NC}  # 查看详细文档"
    exit 1
fi
