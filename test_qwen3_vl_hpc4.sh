#!/bin/bash
#SBATCH --job-name=qwen3_vl_test
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --partition=hpc

# ============================================================
# HPC4 Environment Setup for Huawei Ascend NPU
# ============================================================

# Source conda
source /data/miniconda3/etc/profile.d/conda.sh

# Activate q3vl environment (has torch_npu installed)
conda activate q3vl

# Install PIL if not present
pip install Pillow -q

# Verify environment
echo "=============================================="
echo "Checking environment..."
python -c "import torch; print('PyTorch:', torch.__version__); print('NPU available:', hasattr(torch, 'npu'))"
echo "=============================================="

# Run the test
cd /data/user/user77/self
python test_qwen3_vl_npu.py
