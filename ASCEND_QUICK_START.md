# POPE 昇腾环境快速参考

## 🚀 5分钟快速开始

### 1. 环境检查
```bash
# 检查 CANN
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info

# 检查 Python 环境
python3 -c "import torch; import torch_npu; print(f'PyTorch: {torch.__version__}')"
```

### 2. 启动训练
```bash
cd /data/user/user77/self/code
./scripts/start_ascend_training.sh
```

---

## 📋 常用命令

### 环境设置
```bash
# 加载 CANN
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 设置 NPU 设备
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# 设置国内镜像
export HF_ENDPOINT=https://hf-mirror.com
```

### 训练命令
```bash
# 基础训练
python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/run1

# 自定义参数
python -m pipelinerl.launch \
    --config-name=ascend_math \
    output_dir=./outputs/run2 \
    model_path=Qwen/Qwen2.5-7B-Instruct \
    finetune.learning_rate=1e-6 \
    finetune.max_train_steps=1000
```

### 监控训练
```bash
# 查看 NPU 使用率
npu-smi info

# 查看日志
tail -f outputs/run1/finetune/logs/training.log
```

---

## 🔧 故障排除

| 问题 | 解决命令 |
|------|---------|
| CANN 未加载 | `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| NPU 不可见 | `npu-smi info` 检查驱动 |
| 缺少依赖 | `pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple` |
| OOM 错误 | 减小 `finetune.train_batch_size` 和 `finetune.seq_length` |

---

## 📁 重要路径

| 路径 | 说明 |
|------|------|
| `/data/user/user77/self/code` | 代码目录 |
| `/data/user/user77/self/data/pope_datasets` | 数据集目录 |
| `/data/user/user77/self/code/conf` | 配置文件 |
| `/data/user/user77/self/code/scripts` | 脚本目录 |

---

## 📝 配置速查

### 关键参数
```yaml
# conf/ascend_base.yaml
finetune:
  train_batch_size: 2          # 训练批次
  seq_length: 8192             # 序列长度
  learning_rate: 1e-6          # 学习率
  max_train_steps: 1000        # 最大步数

world:
  actor_fraction: 4            # Actor NPU 数
  finetune_fraction: 4         # 训练 NPU 数
```

---

*快速参考版本: 1.0*
