# POPE 华为昇腾 NPU 环境配置实战经验

> 配置日期: 2026-03-20
> 配置环境: Python 3.12, CANN 8.5.0
> 目标: 在昇腾 NPU 上运行 POPE 强化学习训练框架

---

## 一、环境概述

### 1.1 硬件/软件环境
| 项目 | 版本/型号 |
|------|----------|
| 操作系统 | Linux (aarch64) |
| Python | 3.12.12 |
| CANN | 8.5.0 |
| PyTorch | 2.6.0+cpu |
| torch_npu | 2.6.0.post5 |

### 1.2 项目结构
```
/data/user/user77/self/
├── code/                       # POPE 代码目录
│   ├── pipelinerl/            # 核心代码
│   ├── conf/                  # 配置文件
│   ├── scripts/               # 辅助脚本
│   ├── install_ascend.sh      # 昇腾安装脚本
│   └── pyproject.toml         # 项目依赖
├── data/
│   └── pope_datasets/         # 数据集
└── ASCEND_SETUP_EXPERIENCE.md # 本文档
```

---

## 二、安装步骤详解

### 2.1 加载 CANN 环境
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

**验证 CANN 环境:**
```bash
env | grep -E "(ASCEND|CANN)"
# 应输出:
# ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-8.5.0
# ASCEND_HOME_PATH=/usr/local/Ascend/cann-8.5.0
```

### 2.2 安装 PyTorch 和 torch_npu

**问题1: Python 3.12 不支持 torch 2.1.0**
- 原始脚本要求 torch==2.1.0，但 Python 3.12 最低支持 torch 2.2.0+
- **解决方案**: 使用 torch 2.5.1 和 torch_npu 2.6.0.post5

```bash
# 使用国内源加速
pip install torch==2.5.1 --index-url https://mirrors.aliyun.com/pypi/simple
pip install torch_npu==2.6.0.post5 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**注意**: torch_npu 版本必须与 CANN 版本兼容，详见 [昇腾兼容性列表](https://gitee.com/ascend/pytorch)

### 2.3 修改项目依赖

**问题2: 原始依赖包含 CUDA 专属包**

原始 `pyproject.toml` 依赖:
```toml
dependencies = [
    "torch>=2.6",
    "vllm==0.8.5.post1",          # ❌ 昇腾不支持
    "flash-attn==2.7.4.post1",    # ❌ 昇腾不支持
    "ring-flash-attn==0.1.6",     # ❌ 昇腾不支持
    ...
]
```

**修改后的依赖** (已保存到 `code/pyproject.toml`):
```toml
dependencies = [
    "torch>=2.5.0",
    "accelerate==1.7.0",
    "transformers==4.51.1",
    "math-verify[antlr4_9_3]==0.7.0",
    "orjson==3.10.16",
    "redis==5.2.1",
    "hydra-core>=1.3.2",
    "datasets",
    "peft",
    "deepspeed",
    "fastapi",
    "uvicorn",
    "aiohttp",
    "wandb",
    "psutil",
    "pandas",
    "pyarrow",
]
```

**关键修改:**
1. 移除 `vllm` - 昇腾使用 Transformers 替代
2. 移除 `flash-attn` 和 `ring-flash-attn` - 昇腾不支持
3. 添加 `datasets`, `deepspeed`, `fastapi` 等必需依赖

### 2.4 安装项目
```bash
cd /data/user/user77/self/code
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2.5 验证安装
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "
import torch
import torch_npu
from pipelinerl.ascend_utils import IS_ASCEND, device_count

print(f'PyTorch: {torch.__version__}')
print(f'torch_npu: {torch_npu.__version__}')
print(f'NPU 可用: {torch_npu.npu.is_available()}')
print(f'NPU 数量: {torch_npu.npu.device_count()}')
print(f'IS_ASCEND: {IS_ASCEND}')
"
```

---

## 三、数据集准备

### 3.1 已有数据集
数据集已下载到 `/data/user/user77/self/data/pope_datasets/`:

| 数据集 | 条数 | 用途 |
|--------|------|------|
| pope-hard-w-guide | 512 | 训练 |
| open_reasoner_zero_57k | 57,000 | 训练 |
| open_reasoner_zero_extended_72k | 72,000 | 训练 |
| open_reasoner_zero_hard_13k | 13,000 | 训练 |
| aime_2024 | 30 | 测试 |
| amc_2023 | 40 | 测试 |
| math_500 | 500 | 测试 |

### 3.2 使用国内镜像下载
```bash
export HF_ENDPOINT=https://hf-mirror.com
python3 scripts/prepare_ascend_datasets.py
```

---

## 四、配置文件说明

### 4.1 昇腾基础配置 (conf/ascend_base.yaml)

**关键配置项:**
```yaml
# 不使用 Flash Attention
finetune:
  use_flash_attention: false
  attn_implementation: eager

# 不使用 vLLM，使用 Transformers
use_vllm: false

# DeepSpeed 配置
use_deepspeed: true
deepspeed_config: ascend_stage3_bf16

# 资源分配 (根据实际 NPU 数量调整)
world:
  replicas: 1
  actor_fraction: 4      # Actor 占用 NPU 数
  finetune_fraction: 4   # 训练占用 NPU 数
  env_replicas: 2        # Environment 副本数
```

### 4.2 DeepSpeed 配置 (conf/deepspeed/ascend_stage3_bf16.json)

**昇腾优化配置:**
```json
{
    "bf16": {"enabled": true},
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {"device": "none"},
        "offload_param": {"device": "none"},
        "overlap_comm": true,
        "contiguous_gradients": true
    }
}
```

**注意**: 昇腾使用 HCCL 替代 NCCL 作为通信后端

---

## 五、运行训练

### 5.1 启动脚本
已创建 `/data/user/user77/self/code/scripts/start_ascend_training.sh`

**使用方法:**
```bash
cd /data/user/user77/self/code
./scripts/start_ascend_training.sh [配置名] [输出目录] [模型路径]

# 示例
./scripts/start_ascend_training.sh ascend_math ./outputs/test Qwen/Qwen2.5-7B-Instruct
```

### 5.2 手动启动
```bash
# 1. 加载环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 设置环境变量
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH="/data/user/user77/self/code:$PYTHONPATH"

# 3. 启动训练
cd /data/user/user77/self/code
python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/ascend-test \
    model_path=Qwen/Qwen2.5-7B-Instruct \
    finetune.use_flash_attention=false \
    finetune.attn_implementation=eager \
    use_deepspeed=true \
    deepspeed_config=ascend_stage3_bf16
```

---

## 六、常见问题与解决方案

### Q1: torch_npu 导入失败
```
ImportError: No module named 'torch_npu'
```
**解决:**
```bash
pip install torch_npu==2.6.0.post5 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### Q2: NPU 不可用
```
RuntimeError: NPU not available
```
**解决:**
```bash
# 检查 NPU 设备
npu-smi info

# 检查驱动
ls /dev/davinci*

# 确保 CANN 环境已加载
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### Q3: DeepSpeed NCCL 错误
```
RuntimeError: NCCL error
```
**解决:** 确保使用 `ascend_stage3_bf16.json` 配置，它会自动使用 HCCL 后端

### Q4: 内存不足 (OOM)
**解决:**
1. 减小 batch_size: `finetune.train_batch_size=2`
2. 减小序列长度: `finetune.seq_length=8192`
3. 启用 ZeRO-3 offloading:
```json
{
  "zero_optimization": {
    "offload_optimizer": {"device": "cpu"},
    "offload_param": {"device": "cpu"}
  }
}
```

### Q5: 推理速度慢
**说明**: 昇腾版本使用 Transformers 替代 vLLM，速度预期慢 3-5 倍

**优化建议:**
1. 增加 gradient_accumulation_passes
2. 减少 actor rollouts 数量
3. 使用更小的模型进行测试

---

## 七、CUDA vs 昇腾 差异对比

| 功能 | CUDA 版本 | 昇腾版本 |
|------|-----------|----------|
| 推理引擎 | vLLM | Transformers |
| Flash Attention | ✅ 支持 | ❌ 不支持 |
| 通信后端 | NCCL | HCCL |
| 精度 | FP16/BF16 | BF16 (推荐) |
| 设备变量 | CUDA_VISIBLE_DEVICES | ASCEND_VISIBLE_DEVICES |

---

## 八、性能优化建议

### 8.1 批次大小调整
```yaml
finetune:
  train_batch_size: 2          # 原来是 4
  gradient_accumulation_passes: 128  # 原来是 64
```

### 8.2 序列长度调整
```yaml
finetune:
  seq_length: 8192             # 原来是 20000
```

### 8.3 资源分配优化
```yaml
world:
  actor_fraction: 2            # 减小 Actor NPU 数
  finetune_fraction: 6         # 增加训练 NPU 数
```

---

## 九、参考链接

- [华为昇腾社区](https://www.hiascend.com/)
- [torch_npu 文档](https://gitee.com/ascend/pytorch)
- [POPE 项目](https://github.com/CMU-AIRe/POPE)
- [CANN 文档](https://www.hiascend.com/document)

---

## 十、附录

### A. 环境验证脚本
```bash
#!/bin/bash
# verify_env.sh

echo "=== POPE 昇腾环境验证 ==="

# 检查 CANN
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "❌ CANN 环境未加载"
    exit 1
else
    echo "✅ CANN: $ASCEND_HOME_PATH"
fi

# 检查 Python 包
python3 -c "
import torch
import torch_npu
from pipelinerl.ascend_utils import IS_ASCEND
print(f'✅ PyTorch: {torch.__version__}')
print(f'✅ torch_npu: {torch_npu.__version__}')
print(f'✅ IS_ASCEND: {IS_ASCEND}')
"

# 检查数据集
if [ -d "/data/user/user77/self/data/pope_datasets" ]; then
    echo "✅ 数据集已准备"
    ls /data/user/user77/self/data/pope_datasets/
else
    echo "❌ 数据集未找到"
fi

echo "=== 验证完成 ==="
```

### B. 快速启动命令
```bash
# 一键启动训练
cd /data/user/user77/self/code && \
source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
export HF_ENDPOINT=https://hf-mirror.com && \
export ASCEND_VISIBLE_DEVICES=0,1,2,3 && \
python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/quick-start \
    model_path=Qwen/Qwen2.5-7B-Instruct
```

---

*文档版本: 1.0*
*最后更新: 2026-03-20*
