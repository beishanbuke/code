# POPE 项目设计要求

## 项目概述

**POPE (Privileged On-Policy Exploration)** 是 CMU AIRe 开发的强化学习方法，用于训练大语言模型解决数学推理难题。核心是利用参考答案作为特权信息来指导难题的探索。

---

## 📁 目录结构

```
/data/user/user77/self/
├── code/                    # 核心代码库 (Git 仓库)
│   ├── pipelinerl/          # 主模块
│   │   ├── launch.py        # 主启动脚本
│   │   ├── finetune_loop.py # RL 训练循环
│   │   ├── actor.py         # Actor 生成逻辑
│   │   ├── domains/        # 领域实现
│   │   │   ├── math/        # 数学领域
│   │   │   ├── chartqa/     # 图表问答
│   │   │   ├── counting/    # 计数任务
│   │   │   └── guessing/    # 猜测任务
│   │   ├── finetune/        # 训练模块
│   │   └── entrypoints/     # 组件入口
│   ├── conf/                # 配置文件 (Hydra YAML)
│   │   ├── base.yaml        # 基础配置
│   │   ├── ascend_base.yaml # 昇腾 NPU 适配
│   │   ├── math.yaml        # 数学任务
│   │   ├── finetune/        # RL 算法配置
│   │   │   ├── grpo.yaml
│   │   │   ├── ppo.yaml
│   │   │   └── actor_critic.yaml
│   │   ├── rewards/         # 奖励函数
│   │   │   ├── pure_success.yaml
│   │   │   ├── success.yaml
│   │   │   └── format.yaml
│   │   ├── accelerate/      # Accelerate 配置
│   │   └── deepspeed/       # DeepSpeed ZeRO 配置
│   └── scripts/             # 启动脚本
│       ├── run.sh           # 快速启动
│       ├── start_ascend_training.sh
│       └── verify_ascend_env.sh
├── data/                    # 本地数据集
│   └── pope_datasets/       # 数学推理数据集
│       ├── aime_2024/
│       ├── amc_2023/
│       ├── math_500/
│       ├── open_reasoner_zero_57k/
│       ├── open_reasoner_zero_extended_72k/
│       ├── open_reasoner_zero_hard_13k/
│       └── pope-hard-w-guide/
└── model/                   # 预训练模型权重
    └── qwen3_vl_4b_instruct/
```

---

## 🏗️ 核心架构设计

### 分布式组件架构

| 组件 | 功能 | GPU分配 |
|------|------|---------|
| **Actor LLM** | 生成推理轨迹 (vLLM/Transformers) | 4 GPU |
| **Environment** | 验证答案正确性 | 2 replicas |
| **Preprocessor** | 处理训练样本 | 0 GPU |
| **Finetune** | RL 更新 (DeepSpeed) | 4 GPU |

### 数据流

```
问题 → Actor LLM 生成轨迹 → Environment 验证 → 计算奖励 → Preprocessor 处理 → Finetune 更新权重
```

---

## ⚙️ 配置系统 (Hydra)

### 配置文件层级

| 配置文件 | 用途 |
|----------|------|
| `conf/base.yaml` | 基础配置 |
| `conf/ascend_base.yaml` | 昇腾 NPU 适配 |
| `conf/math.yaml` | 数学任务 |
| `conf/finetune/*.yaml` | RL 算法 (GRPO/PPO) |
| `conf/rewards/*.yaml` | 奖励函数 |
| `conf/deepspeed/*.json` | DeepSpeed ZeRO 配置 |

### 关键超参数

| 模块 | 参数 | 默认值 |
|------|------|--------|
| **LLM** | `model_path` | Qwen/Qwen3-4B-Instruct-2507 |
| | `max_tokens` | 16384 |
| | `temperature` | 0.8 |
| **RL** | `policy_loss` | reinforce/grpo/ppo |
| | `learning_rate` | 1e-6 |
| | `kl_coef` | 0.0 |
| | `entropy_bonus` | 0.0001 |
| **训练** | `train_batch_size` | 4 |
| | `gradient_accumulation` | 64 |
| | `max_train_steps` | 100000 |

---

## 📊 支持的数据集

### 训练集
- `open_reasoner_zero_57k` - 57K 数学问题
- `open_reasoner_zero_extended_72k` - 扩展 72K
- `open_reasoner_zero_hard_13k` - 难题 13K
- `pope-hard-w-guide` - POPE 带引导数据

### 测试集
- `aime_2024`, `amc_2023`, `math_500`

---

## 🔧 环境要求

### NVIDIA GPU 版本
- Python ≥ 3.11
- CUDA 12.9+
- 4+ GPUs
- Redis

### 华为昇腾 NPU 版本 (当前环境)
- Python 3.12
- CANN 8.5.0+
- 昇腾 910B NPU
- 8 NPU (ASCEND_VISIBLE_DEVICES=0-7)

---

## 🚀 启动方式

```bash
# 昇腾环境
cd /data/user/user77/self/code
./scripts/start_ascend_training.sh

# 或手动
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pipelinerl.launch --config-name=ascend_math
```

---

## 📝 设计要点总结

1. **异步 RL 训练** - 支持分布式 Actor/Preprocessor/Finetune 并行
2. **多后端支持** - vLLM (NVIDIA) / Transformers (昇腾)
3. **DeepSpeed 集成** - ZeRO-3 优化 + BF16 训练
4. **LoRA 支持** - 可选的参数高效微调
5. **流式数据处理** - Redis/文件流 + 共享内存
6. **W&B 监控** - 训练指标可视化
7. **Hydra 配置** - 分层可覆盖的配置系统
