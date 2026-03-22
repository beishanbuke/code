#!/bin/bash
#SBATCH --job-name=pope-ascend-training
#SBATCH --partition=ascend          # Ascend NPU  partition
#SBATCH --nodes=1                  # Number of nodes
#SBATCH --ntasks-per-node=1        # Tasks per node
#SBATCH --cpus-per-task=64         # CPUs per task
#SBATCH --mem=512G                 # Memory per node
#SBATCH --time=7-00:00:00          # Time limit (7 days)
#SBATCH --output=%x_%j.out         # Output file
#SBATCH --error=%x_%j.err          # Error file
#SBATCH --account=hpc4             # Account
#SBATCH --qos=normal               # QoS

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}POPE Ascend NPU 训练任务${NC}"
echo -e "${GREEN}======================================${NC}"
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_JOB_NODELIST"
echo "Partition: $SLURM_JOB_PARTITION"
echo "======================================"
echo ""

# 环境设置
echo -e "${YELLOW}加载环境...${NC}"

# 加载 conda
eval "$(/data/miniconda3/bin/conda shell.bash hook)"

# 激活训练环境
conda activate base

# 加载 CANN 环境
if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    echo -e "${GREEN}已加载 CANN 环境${NC}"
else
    echo -e "${RED}警告: 未找到 CANN 环境${NC}"
fi

# 设置环境变量
export PYTHONPATH="/data/user/user77/self/code:$PYTHONPATH"
export HF_ENDPOINT=https://hf-mirror.com
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
export NCCL_CUMEM_ENABLE=0
export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1
export VLLM_LOGGING_LEVEL=DEBUG
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Ascend NPU 环境变量
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# 检查 NPU 可用性
echo -e "${YELLOW}检查 NPU 环境...${NC}"
python -c "
import torch
import torch_npu
print(f'PyTorch 版本: {torch.__version__}')
print(f'torch_npu 版本: {torch_npu.__version__}')
print(f'NPU 可用: {torch.npu.is_available()}')
print(f'NPU 数量: {torch.npu.device_count()}')
if torch.npu.is_available():
    for i in range(torch.npu.device_count()):
        print(f'  NPU {i}: {torch.npu.get_device_name(i)}')
"

# 检查数据集
echo -e "${YELLOW}检查数据集...${NC}"
if [ -d "/data/user/user77/self/data/pope_datasets" ]; then
    echo "数据集目录存在:"
    ls -la /data/user/user77/self/data/pope_datasets/
else
    echo -e "${RED}警告: 数据集目录不存在${NC}"
fi

# 训练参数
CONFIG_NAME="${1:-ascend_math}"
MODEL_PATH="${2:-Qwen/Qwen2.5-7B-Instruct}"
OUTPUT_DIR="${3:-/data/user/user77/self/code/outputs/pope-ascend-${SLURM_JOB_ID}}"

echo -e "${GREEN}训练参数:${NC}"
echo "  配置: $CONFIG_NAME"
echo "  模型: $MODEL_PATH"
echo "  输出目录: $OUTPUT_DIR"
echo ""

# 创建输出目录
mkdir -p $OUTPUT_DIR

# 启动训练
echo -e "${GREEN}启动训练...${NC}"
cd /data/user/user77/self/code

python -m pipelinerl.launch \
    --config-name=$CONFIG_NAME \
    output_dir=$OUTPUT_DIR \
    model_path=$MODEL_PATH \
    finetune.use_flash_attention=false \
    finetune.attn_implementation=eager \
    use_deepspeed=true \
    deepspeed_config=ascend_stage3_bf16 \
    wandb.use_wandb=true \
    wandb.wandb_project_name=pipeline-rl-ascend \
    2>&1 | tee $OUTPUT_DIR/training.log

echo -e "${GREEN}训练完成!${NC}"
echo "日志文件: $OUTPUT_DIR/training.log"
