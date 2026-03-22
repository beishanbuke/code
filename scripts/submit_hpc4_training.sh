#!/bin/bash
#SBATCH --job-name=pope-training
#SBATCH --partition=hpc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --account=hpc4
#SBATCH --qos=normal

# POPE 模型训练 HPC4 提交脚本
# 适用于 CPU 训练（注意：深度学习模型在 CPU 上训练非常慢）

set -e

echo "======================================"
echo "POPE 模型训练任务"
echo "======================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_JOB_NODELIST"
echo "======================================"

# 环境设置
eval "$(/data/miniconda3/bin/conda shell.bash hook)"
conda activate base

export PYTHONPATH="/data/user/user77/self/code:$PYTHONPATH"
export HF_ENDPOINT=https://hf-mirror.com
export HF_DATASETS_DISABLE_PROGRESS_BARS=1

# 训练参数（可通过命令行传入）
CONFIG_NAME="${1:-pope-hard-w-guide}"
MODEL_PATH="${2:-Qwen/Qwen2.5-7B-Instruct}"
OUTPUT_DIR="${3:-/data/user/user77/self/code/outputs/pope-${SLURM_JOB_ID}}"

echo "训练参数:"
echo "  配置: $CONFIG_NAME"
echo "  模型: $MODEL_PATH"
echo "  输出目录: $OUTPUT_DIR"

mkdir -p $OUTPUT_DIR

cd /data/user/user77/self/code

# 注意：此配置使用 CPU 进行训练，非常慢
# 如需 GPU/NPU 训练，请使用相应的 GPU 集群
python -m pipelinerl.launch \
    --config-name=$CONFIG_NAME \
    output_dir=$OUTPUT_DIR \
    model_path=$MODEL_PATH \
    use_deepspeed=false \
    use_fsdp=false \
    wandb.use_wandb=true \
    wandb.wandb_project_name=pipeline-rl \
    2>&1 | tee $OUTPUT_DIR/training.log

echo "训练完成! 日志文件: $OUTPUT_DIR/training.log"
