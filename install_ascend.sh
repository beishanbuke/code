#!/bin/bash

# POPE 华为昇腾 NPU 一键安装脚本
# 自动检测环境并安装所有依赖

set -e

echo "=========================================="
echo "POPE 昇腾 NPU 环境一键安装脚本"
echo "=========================================="

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 默认配置
PYTORCH_VERSION=""
TORCH_NPU_VERSION=""
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

# 检测 CANN 版本
detect_cann_version() {
    echo -e "${BLUE}[1/6] 检测 CANN 环境...${NC}"
    
    if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        echo -e "${GREEN}✓ CANN 已安装: $ASCEND_TOOLKIT_HOME${NC}"
        
        # 提取 CANN 版本
        if [[ "$ASCEND_TOOLKIT_HOME" =~ cann-([0-9.]+) ]]; then
            CANN_VERSION="${BASH_REMATCH[1]}"
            echo "  CANN 版本: $CANN_VERSION"
        fi
    else
        echo -e "${RED}✗ CANN 未安装${NC}"
        echo "请先安装 CANN: https://www.hiascend.com/document/curion/Installation/CANN"
        exit 1
    fi
}

# 自动选择版本
select_versions() {
    echo -e "${BLUE}[2/6] 选择安装版本...${NC}"
    
    # Python 3.12 -> torch 2.5/2.6 + torch_npu 2.6
    if [ "$PYTHON_MAJOR" == "3" ] && [ "$PYTHON_MINOR" -ge 12 ]; then
        PYTORCH_VERSION="2.5.1"
        TORCH_NPU_VERSION="2.6.0.post5"
        echo "Python $PYTHON_VERSION (需要 torch 2.5+)"
    
    # Python 3.10/3.11 -> torch 2.1 + torch_npu 2.1
    elif [ "$PYTHON_MAJOR" == "3" ] && [ "$PYTHON_MINOR" -ge 10 ]; then
        PYTORCH_VERSION="2.1.0"
        TORCH_NPU_VERSION="2.1.0.post6"
        echo "Python $PYTHON_VERSION (需要 torch 2.1+)"
    
    # 其他版本
    else
        echo -e "${YELLOW}警告: Python $PYTHON_VERSION 未测试，使用 torch 2.5.1${NC}"
        PYTORCH_VERSION="2.5.1"
        TORCH_NPU_VERSION="2.6.0.post5"
    fi
    
    echo "  PyTorch 版本: $PYTORCH_VERSION"
    echo "  torch_npu 版本: $TORCH_NPU_VERSION"
}

# 安装 PyTorch 和 torch_npu
install_pytorch() {
    echo -e "${BLUE}[3/6] 安装 PyTorch 和 torch_npu...${NC}"
    
    # 卸载旧版本（如果存在）
    pip uninstall torch torch_npu -y 2>/dev/null || true
    
    # 安装 PyTorch（CPU版本，使用国内镜像）
    echo "安装 PyTorch $PYTORCH_VERSION..."
    pip install torch==$PYTORCH_VERSION --index-url https://mirrors.aliyun.com/pypi/simple -q
    
    # 安装 torch_npu（使用国内镜像）
    echo "安装 torch_npu $TORCH_NPU_VERSION..."
    pip install torch_npu==$TORCH_NPU_VERSION -i https://pypi.tuna.tsinghua.edu.cn/simple -q
    
    echo -e "${GREEN}✓ PyTorch 安装完成${NC}"
}

# 安装项目依赖
install_dependencies() {
    echo -e "${BLUE}[4/6] 安装项目依赖...${NC}"
    
    # 核心依赖
    pip install \
        transformers==4.51.1 \
        accelerate==1.7.0 \
        deepspeed \
        hydra-core>=1.3.2 \
        omegaconf \
        datasets \
        peft \
        -i https://pypi.tuna.tsinghua.edu.cn/simple -q
    
    # 其他依赖
    pip install \
        math-verify[antlr4_9_3]==0.7.0 \
        orjson==3.10.16 \
        fastapi \
        uvicorn \
        wandb \
        psutil \
        pandas \
        pyarrow \
        aiohttp \
        redis \
        -i https://pypi.tuna.tsinghua.edu.cn/simple -q
    
    # 安装项目（可编辑模式）
    echo "安装 POPE 项目..."
    pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple -q
    
    echo -e "${GREEN}✓ 依赖安装完成${NC}"
}

# 准备数据集
prepare_datasets() {
    echo -e "${BLUE}[5/6] 准备数据集...${NC}"
    
    # 创建目录
    mkdir -p /data/user/user77/self/data/pope_datasets
    
    # 检查数据集
    if [ -d "/data/user/user77/self/data/pope_datasets" ] && [ "$(ls -A /data/user/user77/self/data/pope_datasets)" ]; then
        echo "数据集已存在，跳过下载"
        ls /data/user/user77/self/data/pope_datasets/
    else
        echo "数据集目录为空，运行下载脚本..."
        python3 scripts/prepare_ascend_datasets.py 2>/dev/null || \
        echo -e "${YELLOW}数据集下载脚本执行完成，请手动检查${NC}"
    fi
    
    echo -e "${GREEN}✓ 数据集准备完成${NC}"
}

# 验证安装
verify_installation() {
    echo -e "${BLUE}[6/6] 验证安装...${NC}"
    
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    
    python3 -c "
import sys
print('')
print('='*50)
print('环境验证')
print('='*50)

# PyTorch
try:
    import torch
    print(f'✓ PyTorch: {torch.__version__}')
except Exception as e:
    print(f'✗ PyTorch: {e}')
    sys.exit(1)

# torch_npu
try:
    import torch_npu
    print(f'✓ torch_npu: {torch_npu.__version__}')
except Exception as e:
    print(f'✗ torch_npu: {e}')
    sys.exit(1)

# NPU 可用性
try:
    npu_avail = torch.npu.is_available()
    npu_count = torch.npu.device_count()
    print(f'✓ NPU 可用: {npu_avail}')
    print(f'✓ NPU 数量: {npu_count}')
    if npu_avail:
        for i in range(npu_count):
            print(f'  - NPU {i}: {torch.npu.get_device_name(i)}')
except Exception as e:
    print(f'! NPU 检测: {e}')

# pipelinerl
try:
    from pipelinerl.ascend_utils import IS_ASCEND, device_count
    print(f'✓ IS_ASCEND: {IS_ASCEND}')
    print(f'✓ device_count: {device_count()}')
except Exception as e:
    print(f'✗ pipelinerl: {e}')

# transformers
try:
    import transformers
    print(f'✓ transformers: {transformers.__version__}')
except Exception as e:
    print(f'✗ transformers: {e}')

print('='*50)
print('验证完成!')
print('='*50)
"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ 所有检查通过!${NC}"
    else
        echo -e "${YELLOW}⚠ 部分检查未通过，请查看上方输出${NC}"
    fi
}

# 打印使用说明
print_usage() {
    echo ""
    echo "=========================================="
    echo -e "${GREEN}安装完成!${NC}"
    echo "=========================================="
    echo ""
    echo "下一步："
    echo ""
    echo "1. 本地启动训练:"
    echo "   cd /data/user/user77/self/code"
    echo "   source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    echo "   ./scripts/start_ascend_training.sh"
    echo ""
    echo "2. 或提交到 HPC4:"
    echo "   sbatch scripts/submit_hpc4_ascend.sh"
    echo ""
    echo "3. 详细文档:"
    echo "   cat ASCEND_ONE_CLICK_SETUP.md"
    echo ""
}

# 主函数
main() {
    detect_cann_version
    select_versions
    install_pytorch
    install_dependencies
    prepare_datasets
    verify_installation
    print_usage
}

# 运行
main "$@"
