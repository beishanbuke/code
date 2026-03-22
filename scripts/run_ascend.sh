#!/bin/bash

# POPE 华为昇腾 NPU 训练启动脚本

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
    
    if ! python3 -c "import torch_npu; print(f'torch_npu: {torch_npu.__version__}')" 2>/dev/null; then
        echo -e "${RED}错误: torch_npu 未安装${NC}"
        echo "请先运行: ./install_ascend.sh"
        exit 1
    fi
    
    if ! python3 -c "import torch; import torch_npu; print(f'NPU available: {torch.npu.is_available()}')" 2>/dev/null; then
        echo -e "${RED}错误: NPU 不可用${NC}"
        exit 1
    fi
    
    echo -e "${GREEN}昇腾环境正常${NC}"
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
    
    # 禁用某些可能冲突的功能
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
print(f'NPU 可用: {torch.npu.is_available()}')
print(f'NPU 数量: {torch.npu.device_count()}')

for i in range(torch.npu.device_count()):
    print(f'  NPU {i}: {torch.npu.get_device_name(i)}')
"
}

# 主函数
main() {
    check_ascend
    setup_env
    show_npu_info
    
    # 默认配置
    CONFIG_NAME="${1:-ascend_math}"
    OUTPUT_DIR="${2:-./outputs/ascend-$(date +%Y%m%d-%H%M%S)}"
    
    echo ""
    echo -e "${YELLOW}启动训练:${NC}"
    echo "  配置: $CONFIG_NAME"
    echo "  输出目录: $OUTPUT_DIR"
    echo ""
    
    # 启动训练
    cd /data/user/user77/self/code
    
    python -m pipelinerl.launch \
        --config-name=$CONFIG_NAME \
        output_dir=$OUTPUT_DIR \
        finetune.use_flash_attention=false \
        finetune.attn_implementation=eager \
        use_deepspeed=true \
        deepspeed_config=ascend_stage3_bf16 \
        model_path=Qwen/Qwen2.5-7B-Instruct
    
    echo -e "${GREEN}训练完成!${NC}"
}

# 运行主函数
main "$@"
