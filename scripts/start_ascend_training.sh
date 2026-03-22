#!/bin/bash

# POPE 华为昇腾 NPU 训练启动脚本
# 在有 NPU 硬件的设备上运行

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}POPE 华为昇腾 NPU 训练启动脚本${NC}"
echo -e "${GREEN}======================================${NC}"

# 检查昇腾环境
check_ascend() {
    echo -e "${YELLOW}检查昇腾环境...${NC}"
    
    # 加载 CANN 环境
    if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
        source /usr/local/Ascend/ascend-toolkit/set_env.sh
        echo -e "${GREEN}已加载 CANN 环境${NC}"
    else
        echo -e "${RED}错误: 未找到 CANN 环境${NC}"
        exit 1
    fi
    
    # 检查 NPU 设备
    NPU_COUNT=$(python3 -c "import torch_npu; print(torch_npu.npu.device_count())" 2>/dev/null || echo "0")
    if [ "$NPU_COUNT" -eq "0" ]; then
        echo -e "${RED}警告: 未检测到 NPU 设备${NC}"
        echo "请确保:"
        echo "  1. NPU 驱动已正确安装"
        echo "  2. NPU 设备已连接"
        echo "  3. 运行环境有权限访问 NPU"
        echo ""
        echo -e "${YELLOW}是否继续? (y/N)${NC}"
        read -r response
        if [[ ! "$response" =~ ^[Yy]$ ]]; then
            exit 1
        fi
    else
        echo -e "${GREEN}检测到 $NPU_COUNT 个 NPU 设备${NC}"
    fi
}

# 设置环境变量
setup_env() {
    echo -e "${YELLOW}设置环境变量...${NC}"
    
    # 昇腾环境变量
    export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    
    # Python 路径
    export PYTHONPATH="/data/user/user77/self/code:$PYTHONPATH"
    
    # DeepSpeed 环境
    export DS_ENV_FILE="/data/user/user77/self/code/.deepspeed_env"
    
    # HuggingFace 镜像（国内加速）
    export HF_ENDPOINT=https://hf-mirror.com
    export HF_DATASETS_DISABLE_PROGRESS_BARS="1"
    
    echo -e "${GREEN}环境变量设置完成${NC}"
}

# 显示 NPU 信息
show_npu_info() {
    echo -e "${YELLOW}NPU 信息:${NC}"
    python3 -c "
import torch
import torch_npu

print(f'PyTorch 版本: {torch.__version__}')
print(f'torch_npu 版本: {torch_npu.__version__}')
print(f'NPU 可用: {torch_npu.npu.is_available()}')
print(f'NPU 数量: {torch_npu.npu.device_count()}')

if torch_npu.npu.is_available():
    for i in range(torch_npu.npu.device_count()):
        print(f'  NPU {i}: {torch_npu.npu.get_device_name(i)}')
"
}

# 主函数
main() {
    check_ascend
    setup_env
    show_npu_info
    
    # 解析参数
    CONFIG_NAME="${1:-ascend_math}"
    OUTPUT_DIR="${2:-./outputs/ascend-$(date +%Y%m%d-%H%M%S)}"
    MODEL_PATH="${3:-Qwen/Qwen2.5-7B-Instruct}"
    
    echo ""
    echo -e "${YELLOW}启动训练:${NC}"
    echo "  配置: $CONFIG_NAME"
    echo "  输出目录: $OUTPUT_DIR"
    echo "  模型: $MODEL_PATH"
    echo ""
    
    # 启动训练
    cd /data/user/user77/self/code
    
    python -m pipelinerl.launch \
        --config-name=$CONFIG_NAME \
        output_dir=$OUTPUT_DIR \
        model_path=$MODEL_PATH \
        finetune.use_flash_attention=false \
        finetune.attn_implementation=eager \
        use_deepspeed=true \
        deepspeed_config=ascend_stage3_bf16
    
    echo -e "${GREEN}训练完成!${NC}"
}

# 运行主函数
main "$@"
