# POPE 项目训练流程完整指南

## 项目概述

**POPE (Privileged On-Policy Exploration)** 是 CMU AIRe 开发的强化学习方法，用于训练大语言模型解决数学推理难题。核心思想是利用参考答案作为特权信息来指导难题的探索。

---

## 🚀 快速开始（已配置环境）

### 当前环境状态

| 组件 | 状态 | 版本/路径 |
|------|------|----------|
| CANN | ✅ 已安装 | 8.5.0 |
| PyTorch | ✅ 已安装 | 2.6.0+cpu |
| torch_npu | ✅ 已安装 | 2.6.0.post5 |
| pipelinerl | ✅ 已安装 | 0.1.0 |
| 数据集 | ✅ 已准备 | `/data/user/user77/self/data/pope_datasets/` |
| 配置文件 | ✅ 已配置 | `conf/ascend_*.yaml` |

### 一键启动命令

```bash
# 进入代码目录
cd /data/user/user77/self/code

# 方式1: 使用启动脚本（推荐）
./scripts/start_ascend_training.sh

# 方式2: 使用辅助脚本
./scripts/run_ascend.sh

# 方式3: 手动启动
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export HF_ENDPOINT=https://hf-mirror.com
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/ascend-test \
    model_path=Qwen/Qwen2.5-7B-Instruct
```

### 环境验证

```bash
# 验证环境配置
./scripts/verify_ascend_env.sh

# 预期输出: 环境验证通过！可以开始训练。
```

### 可用配置文件

| 配置文件 | 用途 |
|----------|------|
| `conf/ascend_math.yaml` | 昇腾数学任务训练 |
| `conf/ascend_base.yaml` | 昇腾基础配置 |
| `conf/deepspeed/ascend_stage3_bf16.json` | DeepSpeed ZeRO-3 |

### 相关文档

- 详细配置经验: `/data/user/user77/self/ASCEND_SETUP_EXPERIENCE.md`
- 快速参考: `/data/user/user77/self/ASCEND_QUICK_START.md`
- 昇腾适配指南: `/data/user/user77/self/ASCEND_SETUP_GUIDE.md`

---

## 1. 环境准备

### 1.1 系统要求

#### NVIDIA GPU 版本
- Python >= 3.11
- CUDA 支持 (推荐 CUDA 12.9+)
- 多 GPU 环境 (推荐 4+ GPUs)
- Redis (用于进程间通信)

#### 华为昇腾 NPU 版本 ✅ 当前已配置
- Python 3.12
- CANN 8.5.0+
- 昇腾 NPU (如 910B)
- 多 NPU 环境 (推荐 4+ NPUs)

### 1.2 安装步骤

#### NVIDIA GPU 版本

```bash
cd /data/user/user77/self/code

# 方式1: 使用 install_hf.sh (推荐)
./install_hf.sh

# 方式2: 手动安装
# 创建虚拟环境
uv venv prl --python 3.11
source prl/bin/activate

# 安装依赖
uv pip install vllm==0.8.5.post1
uv pip install -e .
```

#### 华为昇腾 NPU 版本 ✅ 当前已配置

**环境已配置完成，如需重新安装：**

```bash
cd /data/user/user77/self/code

# 1. 加载 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 安装 PyTorch 和 torch_npu (Python 3.12)
pip install torch==2.5.1 --index-url https://mirrors.aliyun.com/pypi/simple
pip install torch_npu==2.6.0.post5 -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 安装项目依赖 (已移除 CUDA 专属包)
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 验证安装
./scripts/verify_ascend_env.sh
```

**关键修改说明：**
- 移除了 `vllm` (昇腾不支持)，使用 Transformers 替代
- 移除了 `flash-attn` 和 `ring-flash-attn` (昇腾不支持)
- 使用国内 PyPI 镜像加速下载

### 1.3 Hugging Face 认证

```bash
huggingface-cli login
# 或使用 token
export HF_TOKEN=your_token_here
```

**国内镜像加速：**
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

---

## 2. 项目结构解析

```
code/
├── pipelinerl/              # 核心代码
│   ├── launch.py            # 主启动脚本
│   ├── finetune_loop.py     # RL 训练循环
│   ├── actor.py             # Actor 生成逻辑
│   ├── domains/math/        # 数学领域实现
│   │   ├── load_datasets.py # 数据集加载
│   │   ├── rollouts.py      # rollout 生成
│   │   └── verifier_api.py  # 答案验证
│   └── entrypoints/         # 各组件入口
│       ├── run_actor.py
│       ├── run_finetune.py
│       ├── run_preprocess.py
│       ├── run_vllm0.py
│       └── run_vllm1.py
├── conf/                    # 配置文件
│   ├── base.yaml           # 基础配置
│   ├── math.yaml           # 数学任务配置
│   ├── pope-hard-w-guide.yaml  # POPE 配置
│   ├── finetune/           # 训练配置
│   ├── rewards/            # 奖励配置
│   └── streams/            # 数据流配置
└── scripts/                # 辅助脚本
    └── run.sh              # 快速启动脚本
```

---

## 3. 核心组件架构

### 3.1 分布式架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         POPE 训练架构                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │  Actor LLM   │    │   Actor      │    │ Environment  │      │
│  │  (vLLM)      │◄───│  (生成样本)   │◄───│  (验证答案)   │      │
│  │  Port 8080+  │    │              │    │  Port 7777+  │      │
│  └──────────────┘    └──────┬───────┘    └──────────────┘      │
│                             │                                    │
│                             ▼                                    │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │Preprocessor  │◄───│  Training    │◄───│  Finetune    │      │
│  │   LLM        │    │   Data       │    │  (DeepSpeed) │      │
│  │  Port 8180+  │    │   Queue      │    │              │      │
│  └──────────────┘    └──────────────┘    └──────────────┘      │
│                             │                                    │
│                             ▼                                    │
│                       ┌──────────────┐                          │
│                       │    Redis     │                          │
│                       │  (消息队列)   │                          │
│                       └──────────────┘                          │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 数据流

1. **Actor** 从问题队列获取问题
2. **Actor LLM (vLLM)** 生成推理轨迹
3. **Environment** 验证答案正确性
4. **Actor** 计算奖励并生成训练样本
5. **Preprocessor** 处理样本并准备训练数据
6. **Finetune** 执行 RL 更新并同步权重到 Actor LLM

---

## 4. 配置文件详解

### 4.1 基础配置 (conf/base.yaml)

```yaml
# 模型配置
model_path: Qwen/Qwen3-4B-Instruct-2507  # 基础模型

# LLM 生成参数
llm:
  parameters:
    max_tokens: 16384       # 最大生成长度
    temperature: 0.8        # 采样温度

# vLLM 配置
vllm_config:
  vllm_kwargs:
    dtype: bfloat16
    gpu-memory-utilization: 0.9
    tensor-parallel-size: 1

# 分布式资源配置
world:
  replicas: 1
  actor_fraction: 4         # Actor 占用 GPU 数
  finetune_fraction: 4      # 训练占用 GPU 数
  env_replicas: 2           # Environment 副本数
```

### 4.2 数学任务配置 (conf/math.yaml)

```yaml
defaults:
  - base

actor:
  rollout_policy: pipelinerl.domains.math.generate_math_rollout
  system_prompt: "Please reason step by step, and put your final answer within \\boxed{}."
  task_template: "{task}"

environment:
  _target_: pipelinerl.domains.math.MathEnvironment

dataset_loader: pipelinerl.domains.math.load_datasets

# 训练数据集
train_dataset_names:
  - open_reasoner_zero_57k
  - open_reasoner_zero_extended_72k

# 测试数据集
test_dataset_names:
  - aime_2024
  - amc_2023
  - math_500
```

### 4.3 POPE 配置 (conf/pope-hard-w-guide.yaml)

```yaml
defaults:
  - base

actor:
  rollout_policy: pipelinerl.domains.math.generate_math_rollout
  system_prompt: "Please reason step by step, and put your final answer within \\boxed{}."
  task_template: "{task}"

environment:
  _target_: pipelinerl.domains.math.MathEnvironment

dataset_loader: pipelinerl.domains.math.load_datasets

# 使用 POPE-HARD 带引导的数据集
train_dataset_names:
  - hub_id: CMU-AIRe/POPE-HARD-w-guide
    split: train

test_dataset_names:
  - hub_id: CMU-AIRe/POPE-HARD-w-guide
    split: train
```

### 4.4 训练配置 (conf/finetune/grpo.yaml)

```yaml
attempts: 8                 # 每个问题的尝试次数
rl:
  policy_loss: ppo          # RL 算法: ppo/reinforce/grpo
```

### 4.5 奖励配置 (conf/rewards/pure_success.yaml)

```yaml
correct_answer_finished: 1.0      # 正确完成
wrong_answer_finished: 0          # 错误完成
no_answer_finished: 0             # 无答案
unparsable_finished: 0            # 无法解析
```

---

## 5. 完整训练流程

### 5.1 单节点训练 (Quick Start)

#### NVIDIA GPU 版本

```bash
cd /data/user/user77/self/code

# 方法1: 使用示例脚本
./scripts/run.sh

# 方法2: 直接运行
python -m pipelinerl.launch --config-name=pope-hard-w-guide output_dir=./outputs/pope-test
```

#### 华为昇腾 NPU 版本 ✅ 当前已配置

```bash
cd /data/user/user77/self/code

# 方法1: 使用昇腾启动脚本（推荐）
./scripts/start_ascend_training.sh

# 方法2: 使用昇腾辅助脚本
./scripts/run_ascend.sh

# 方法3: 手动运行
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_ENDPOINT=https://hf-mirror.com

python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/ascend-test
```

### 5.2 自定义配置训练

#### NVIDIA GPU 版本

```bash
# 数学任务训练
python -m pipelinerl.launch \
    --config-name=math \
    output_dir=./outputs/math-training \
    finetune.learning_rate=1e-6 \
    finetune.max_train_steps=1000

# POPE 训练
python -m pipelinerl.launch \
    --config-name=pope-hard-w-guide \
    output_dir=./outputs/pope-training \
    model_path=Qwen/Qwen2.5-7B
```

#### 华为昇腾 NPU 版本 ✅ 当前已配置

```bash
# 数学任务训练
python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/ascend-math \
    model_path=Qwen/Qwen2.5-7B-Instruct \
    finetune.learning_rate=1e-6 \
    finetune.max_train_steps=1000

# POPE 训练 (使用带引导的数据集)
python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/ascend-pope \
    model_path=Qwen/Qwen2.5-7B-Instruct \
    train_dataset_names=[CMU-AIRe/POPE-HARD-w-guide] \
    finetune.learning_rate=1e-6
```

**昇腾版本关键参数：**
```bash
python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/ascend-custom \
    model_path=Qwen/Qwen2.5-7B-Instruct \
    finetune.use_flash_attention=false \      # 昇腾不支持 Flash Attention
    finetune.attn_implementation=eager \      # 使用 eager attention
    use_deepspeed=true \                      # 启用 DeepSpeed
    deepspeed_config=ascend_stage3_bf16       # 使用昇腾 DeepSpeed 配置
```

### 5.3 多节点训练

```bash
# 设置环境变量
export MASTER_ADDR=node0-ip
export MASTER_PORT=29500
export RANK=0  # 在每个节点上不同
export WORLD_SIZE=2

# 启动训练
python -m pipelinerl.launch \
    --config-name=math \
    output_dir=./outputs/multi-node \
    world.replicas=2
```

---

## 6. 数据集准备

### 6.1 支持的数据集

| 数据集名称 | 类型 | 说明 |
|-----------|------|------|
| open_reasoner_zero_57k | 训练 | Open Reasoner Zero 57K 数学问题 |
| open_reasoner_zero_extended_72k | 训练 | 扩展版 72K 问题 |
| open_reasoner_zero_hard_13k | 训练 | 难题 13K |
| aime_2024, aime_2023, aime_2022 | 测试 | AIME 竞赛题 |
| amc_2023, amc_2022 | 测试 | AMC 竞赛题 |
| math_500 | 测试 | MATH-500 基准 |
| CMU-AIRe/POPE-HARD-w-guide | 训练 | POPE 难题带引导 |

### 6.2 自定义数据集

创建 JSON/JSONL/Parquet 文件，格式如下：

```json
{
  "prompt": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "问题内容"}
  ],
  "reward_model": {
    "ground_truth": "答案"
  },
  "data_source": "数据集名称"
}
```

在配置中添加：

```yaml
train_dataset_names:
  - hub_id: your-username/your-dataset
    split: train
```

---

## 7. 关键超参数调优

### 7.1 RL 训练参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| finetune.learning_rate | 学习率 | 1e-6 ~ 1e-7 |
| finetune.max_train_steps | 最大训练步数 | 1000-10000 |
| finetune.train_batch_size | 批次大小 | 4-8 |
| finetune.gradient_accumulation_passes | 梯度累积 | 64-256 |
| finetune.rl.kl_coef | KL 散度系数 | 0.0-0.01 |
| finetune.rl.entropy_bonus | 熵奖励 | 0.0001 |

### 7.2 生成参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| llm.parameters.max_tokens | 最大生成长度 | 8192-16384 |
| llm.parameters.temperature | 采样温度 | 0.8-1.0 |
| actor.llm_max_rollouts | 最大 rollout 数 | 64-128 |

### 7.3 资源分配

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| world.actor_fraction | Actor GPU 数 | 2-4 |
| world.finetune_fraction | 训练 GPU 数 | 2-4 |
| world.env_replicas | Environment 数 | 2-4 |

---

## 8. 监控与日志

### 8.1 输出目录结构

```
outputs/
└── experiment-name/
    ├── conf/
    │   └── exp_config.yaml      # 保存的完整配置
    ├── finetune/                 # 训练相关
    │   ├── current/             # 当前最佳模型
    │   ├── intermediate/        # 中间检查点
    │   ├── training_state/      # 训练状态
    │   └── logs/                # 训练日志
    ├── actor/                    # Actor 日志
    ├── actor_vllm_0/            # Actor LLM 日志
    ├── environment_0/           # Environment 日志
    ├── preprocess/              # Preprocessor 日志
    └── launcher/                # Launcher 日志
```

### 8.2 Weights & Biases 监控

```yaml
wandb:
  use_wandb: true
  wandb_project_name: pope-training
  wandb_entity_name: your-username
```

### 8.3 关键指标

- `rl/loss`: RL 损失
- `rl/kl_div`: KL 散度
- `rl/advantage_mean`: 优势函数均值
- `rl/ratio_new_old`: 新旧策略比率
- `rl/ess`: Effective Sample Size
- `throughput/tokens_per_sec`: 吞吐量

---

## 9. 评估模型

### 9.1 自动评估

训练过程中会自动在测试集上评估：

```yaml
eval_every_n_versions: 12800  # 每 12800 样本评估一次
test_dataset_names:
  - aime_2024
  - math_500
```

### 9.2 手动评估

```python
from pipelinerl.domains.math.load_datasets import load_datasets
from pipelinerl.domains.math.verifier_api import verify_answer

# 加载测试数据
test_data = load_datasets(["aime_2024"])

# 验证答案
result = verify_answer(prediction="\\boxed{42}", gold="42")
print(result)  # "correct" or "wrong"
```

---

## 10. 故障排除

### 10.1 常见问题

| 问题 | 可能原因 | 解决方案 |
|------|---------|---------|
| CUDA OOM | 显存不足 | 减小 batch_size 或 seq_length |
| vLLM 启动失败 | 端口冲突 | 修改 world.actor_group_port |
| Redis 连接失败 | Redis 未启动 | 检查 Redis 服务状态 |
| 训练卡住 | 数据流阻塞 | 检查 actor 和环境日志 |

### 10.2 Debug 模式

```bash
# 仅测试训练部分
python -m pipelinerl.launch \
    --config-name=math \
    debug.mode=finetune \
    debug.streams_from=/path/to/existing/run

# 仅测试 Actor
python -m pipelinerl.launch \
    --config-name=math \
    debug.mode=actor
```

---

## 11. 进阶使用

### 11.1 使用不同的基础模型

```bash
# Qwen2.5
python -m pipelinerl.launch \
    --config-name=math \
    model_path=Qwen/Qwen2.5-7B-Instruct

# DeepSeek
python -m pipelinerl.launch \
    --config-name=math \
    model_path=deepseek-ai/deepseek-math-7b-instruct
```

### 11.2 多任务训练

```yaml
train_dataset_names:
  - open_reasoner_zero_57k
  - gsm8k_train
  - math_train
```

### 11.3 保存到 Hugging Face Hub

```yaml
finetune:
  push_to_hub: true
  hub_model_id: your-username/pope-model
  hub_private: true
```

---

## 12. 完整示例脚本

```bash
#!/bin/bash
# complete_training.sh

set -e

# 环境设置
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_TOKEN=$(cat ~/.hf_token)

# 激活环境
source /data/user/user77/self/code/prl/bin/activate

cd /data/user/user77/self/code

# 运行 POPE 训练
python -m pipelinerl.launch \
    --config-name=pope-hard-w-guide \
    output_dir=/data/user/user77/self/outputs/pope-run-$(date +%Y%m%d-%H%M%S) \
    model_path=Qwen/Qwen3-4B-Instruct-2507 \
    finetune.learning_rate=1e-6 \
    finetune.max_train_steps=5000 \
    finetune.save_checkpoint_steps=100 \
    wandb.use_wandb=true \
    wandb.wandb_project_name=pope-training

echo "训练完成！"
```

---

## 13. 昇腾环境特别说明 ✅ 当前已配置

### 13.1 与 CUDA 版本的主要区别

| 功能 | CUDA 版本 | 昇腾版本 |
|------|-----------|----------|
| 推理引擎 | vLLM | Transformers |
| Flash Attention | ✅ 支持 | ❌ 不支持 |
| 通信后端 | NCCL | HCCL |
| 设备变量 | `CUDA_VISIBLE_DEVICES` | `ASCEND_VISIBLE_DEVICES` |
| 速度 | 快 | 较慢 (3-5倍) |

### 13.2 昇腾环境故障排除

| 问题 | 解决方案 |
|------|---------|
| torch_npu 导入失败 | `pip install torch_npu==2.6.0.post5` |
| NPU 不可用 | 检查 `npu-smi info`，确保驱动正常 |
| DeepSpeed NCCL 错误 | 使用 `ascend_stage3_bf16.json` 配置 |
| 内存不足 (OOM) | 减小 `finetune.train_batch_size` 和 `finetune.seq_length` |

### 13.3 昇腾性能优化

```yaml
# conf/ascend_base.yaml 推荐配置
finetune:
  train_batch_size: 2                  # 减小批次大小
  gradient_accumulation_passes: 128    # 增加梯度累积
  seq_length: 8192                     # 减小序列长度

world:
  actor_fraction: 2                    # 减少 Actor NPU 数
  finetune_fraction: 6                 # 增加训练 NPU 数
```

### 13.4 昇腾完整示例脚本

```bash
#!/bin/bash
# ascend_training.sh - 昇腾版本训练脚本

set -e

# 加载 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 设置环境变量
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_ENDPOINT=https://hf-mirror.com
export HF_DATASETS_DISABLE_PROGRESS_BARS=1

# 验证环境
cd /data/user/user77/self/code
./scripts/verify_ascend_env.sh || exit 1

# 启动训练
python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=/data/user/user77/self/outputs/ascend-run-$(date +%Y%m%d-%H%M%S) \
    model_path=Qwen/Qwen2.5-7B-Instruct \
    finetune.learning_rate=1e-6 \
    finetune.max_train_steps=5000 \
    finetune.save_checkpoint_steps=100 \
    wandb.use_wandb=true \
    wandb.wandb_project_name=pope-ascend-training

echo "训练完成！"
```

### 13.5 相关文档

- 详细配置经验: `/data/user/user77/self/ASCEND_SETUP_EXPERIENCE.md`
- 快速参考: `/data/user/user77/self/ASCEND_QUICK_START.md`
- 昇腾适配指南: `/data/user/user77/self/ASCEND_SETUP_GUIDE.md`
- 华为昇腾社区: https://www.hiascend.com/
- torch_npu 文档: https://gitee.com/ascend/pytorch

---

## 参考链接

- 论文: https://arxiv.org/abs/2601.18779
- 博客: https://blog.ml.cmu.edu/2025/11/26/how-to-explore-to-scale-rl-training-of-llms-on-hard-problems/
- 数据集: https://huggingface.co/collections/CMU-AIRe/pope
- 代码: https://github.com/CMU-AIRe/POPE
