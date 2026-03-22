# POPE 华为昇腾 NPU 适配指南

## 概述

本指南说明如何在华为昇腾 NPU (如 910B) 上运行 POPE 训练框架。

**重要说明**: 由于 vLLM 仅支持 NVIDIA GPU，昇腾版本使用 Transformers 原生接口替代 vLLM 进行推理。这会导致推理速度较慢，但功能完整。

---

## 已完成适配工作

### 1. 代码修改

| 文件 | 修改内容 |
|------|----------|
| `pipelinerl/ascend_utils.py` | 新增: 昇腾工具模块，封装 CUDA/NPU 兼容性接口 |
| `pipelinerl/ascend_inference.py` | 新增: 昇腾兼容的推理服务器 (替代 vLLM) |
| `pipelinerl/finetune_loop.py` | 修改: 使用 ascend_utils 替代直接 CUDA 调用 |
| `pipelinerl/world.py` | 修改: 设备数量检测兼容 NPU |
| `pipelinerl/utils.py` | 修改: 设备字符串生成函数重命名 |
| `pipelinerl/launch.py` | 修改: 环境变量名称适配昇腾 |
| `pipelinerl/finetune/checkpoints.py` | 修改: FlashAttention 检查适配 |

### 2. 新增配置文件

| 文件 | 说明 |
|------|------|
| `conf/ascend_base.yaml` | 昇腾基础配置 |
| `conf/ascend_math.yaml` | 昇腾数学任务配置 |
| `conf/deepspeed/ascend_stage3_bf16.json` | 昇腾 DeepSpeed 配置 |

### 3. 新增脚本

| 文件 | 说明 |
|------|------|
| `install_ascend.sh` | 昇腾环境安装脚本 |
| `scripts/run_ascend.sh` | 昇腾训练启动脚本 |
| `scripts/prepare_ascend_datasets.py` | 数据集准备脚本 |

---

## 安装步骤

### 1. 前提条件

- 华为昇腾 NPU 服务器 (如 Atlas 800 训练服务器)
- 已安装 CANN (Compute Architecture for Neural Networks) 工具包
- Python 3.10 或更高版本

### 2. 设置 CANN 环境

```bash
# 在 ~/.bashrc 中添加
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 立即生效
source ~/.bashrc
```

### 3. 运行安装脚本

```bash
cd /data/user/user77/self/code

# 修改安装脚本中的 PyTorch 和 torch_npu 版本（如果需要）
vim install_ascend.sh

# 运行安装
./install_ascend.sh
```

安装脚本会自动：
- 检查昇腾环境
- 安装 PyTorch 和 torch_npu
- 安装其他依赖 (transformers, accelerate, deepspeed 等)
- 验证安装
- 准备数据集

### 4. 验证安装

```bash
python3 -c "
import torch
import torch_npu
from pipelinerl.ascend_utils import IS_ASCEND, device_count

print(f'PyTorch: {torch.__version__}')
print(f'torch_npu: {torch_npu.__version__}')
print(f'NPU 可用: {torch.npu.is_available()}')
print(f'NPU 数量: {device_count()}')
print(f'IS_ASCEND: {IS_ASCEND}')
"
```

---

## 运行训练

### 快速启动

```bash
cd /data/user/user77/self/code
./scripts/run_ascend.sh
```

### 自定义配置

```bash
# 指定配置和输出目录
./scripts/run_ascend.sh ascend_math ./outputs/my-experiment

# 或直接使用 Python
cd /data/user/user77/self/code
python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/ascend-test \
    model_path=Qwen/Qwen2.5-7B-Instruct \
    finetune.learning_rate=1e-6 \
    finetune.max_train_steps=1000
```

### 环境变量

```bash
# 设置可见 NPU
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# DeepSpeed 环境
export DS_ENV_FILE=/data/user/user77/self/code/.deepspeed_env

# 其他
export HF_DATASETS_DISABLE_PROGRESS_BARS=1
```

---

## 数据集位置

数据集已准备到以下位置：

```
/data/user/user77/self/data/pope_datasets/
├── pope-hard-w-guide/
│   └── train.jsonl
├── open_reasoner_zero_57k/
│   └── train.jsonl
├── open_reasoner_zero_extended_72k/
│   └── train.jsonl
├── open_reasoner_zero_hard_13k/
│   └── train.jsonl
├── aime_2024/
│   └── train.jsonl
├── amc_2023/
│   └── train.jsonl
├── math_500/
│   └── test.jsonl
└── ascend_dataset_config.json
```

---

## 与 CUDA 版本的主要区别

### 1. 推理引擎

| 功能 | CUDA 版本 | 昇腾版本 |
|------|-----------|----------|
| 推理引擎 | vLLM | Transformers |
| 速度 | 快 | 较慢 |
| 内存效率 | 高 | 中等 |
| 动态批处理 | 支持 | 不支持 |

### 2. Flash Attention

- CUDA: 支持 Flash Attention 2
- 昇腾: 不支持，使用 eager attention

### 3. 分布式后端

- CUDA: NCCL
- 昇腾: HCCL (Huawei Collective Communication Library)

### 4. 环境变量

- CUDA: `CUDA_VISIBLE_DEVICES`
- 昇腾: `ASCEND_VISIBLE_DEVICES` 或 `ASCEND_RT_VISIBLE_DEVICES`

---

## 性能优化建议

### 1. 调整批次大小

由于昇腾版本使用 Transformers 而非 vLLM，建议减小批次大小：

```yaml
# conf/ascend_base.yaml
finetune:
  train_batch_size: 2  # 原来是 4
  gradient_accumulation_passes: 128  # 原来是 64
```

### 2. 调整序列长度

如果内存不足，减小序列长度：

```yaml
finetune:
  seq_length: 8192  # 原来是 20000
```

### 3. 使用 DeepSpeed ZeRO-3

昇腾环境 DeepSpeed 配置已优化，使用 `ascend_stage3_bf16`：

```yaml
use_deepspeed: true
deepspeed_config: ascend_stage3_bf16
```

### 4. 减少 Actor 并行度

```yaml
world:
  actor_fraction: 2  # 原来是 4
  finetune_fraction: 6
```

---

## 故障排除

### 问题1: torch_npu 导入失败

```
ImportError: No module named 'torch_npu'
```

**解决**: 确保已安装 torch_npu，且 CANN 环境已设置：
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
pip install torch_npu==2.1.0.post6
```

### 问题2: NPU 不可用

```
RuntimeError: NPU not available
```

**解决**: 检查 NPU 状态：
```bash
npu-smi info
```

### 问题3: DeepSpeed 错误

```
RuntimeError: NCCL error
```

**解决**: DeepSpeed 需要使用 HCCL 后端，确保使用 `ascend_stage3_bf16.json` 配置。

### 问题4: 内存不足 (OOM)

**解决**: 
1. 减小 batch_size
2. 减小 seq_length
3. 启用 DeepSpeed ZeRO-3 offloading：

```json
{
  "zero_optimization": {
    "offload_optimizer": {
      "device": "cpu"
    },
    "offload_param": {
      "device": "cpu"
    }
  }
}
```

### 问题5: 推理速度慢

**这是预期行为**，因为昇腾版本使用 Transformers 替代 vLLM。可以通过以下方式优化：
1. 使用更大的 batch size（如果内存允许）
2. 减少 rollout 数量
3. 使用模型量化（如 INT8）

---

## 已知限制

1. **推理速度**: 比 vLLM 版本慢 3-5 倍
2. **动态批处理**: 不支持
3. **Flash Attention**: 不支持
4. **FP8**: 昇腾 910B 支持，但需额外配置

---

## 联系与支持

- 华为昇腾社区: https://www.hiascend.com/
- torch_npu 文档: https://gitee.com/ascend/pytorch
- POPE 项目: https://github.com/CMU-AIRe/POPE

---

## 更新日志

### 2024-03-20
- 初始昇腾适配版本
- 完成基础 CUDA→NPU 代码迁移
- 添加昇腾推理服务器 (替代 vLLM)
- 创建昇腾配置文件和脚本
