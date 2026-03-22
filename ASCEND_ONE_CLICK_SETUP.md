# POPE 昇腾 NPU 环境一站式自动配置指南

> 本指南提供一键自动配置昇腾 NPU 环境，确保从零开始完成所有配置。

## 环境要求

- 华为昇腾 NPU (910/910B) 或模拟环境
- Linux (aarch64/x86_64)
- Python 3.10+
- CANN 8.0+

---

## 快速开始（一键配置）

### 方式一：自动脚本安装（推荐）

```bash
cd /data/user/user77/self/code

# 运行一键安装（自动检测环境并安装）
./install_ascend.sh
```

### 方式二：手动分步配置

如果自动脚本失败，按以下步骤手动配置：

---

## 第一步：环境检测

```bash
# 检测 CANN 是否已安装
source /usr/local/Ascend/ascend-toolkit/set_env.sh
echo $ASCEND_HOME_PATH

# 检测 npu-smi
npu-smi info 2>/dev/null || echo "npu-smi 不可用"
```

**如果 CANN 未安装：**
```bash
# 安装 CANN（需要 root 权限）
# 参考: https://www.hiascend.com/document/curion/Installation/CANN

# 通常步骤：
wget https://ascend-repo.obs.cn-south-1.myhuaweicloud.com/CANN/8.0.RC1/Ascend-cann-toolkit_8.0.RC1_linux-x86_64.run
chmod +x Ascend-cann-toolkit_8.0.RC1_linux-x86_64.run
./Ascend-cann-toolkit_8.0.RC1_linux-x86_64.run --full
```

---

## 第二步：Python 环境配置

```bash
# 检查 Python 版本
python3 --version

# 如果需要创建虚拟环境（推荐）
python3 -m venv /data/user/user77/self/venv_ascend
source /data/user/user77/self/venv_ascend/bin/activate
```

---

## 第三步：安装 PyTorch 和 torch_npu

**关键：根据 CANN 版本选择正确的 torch_npu 版本**

```bash
# 加载 CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 查看 CANN 版本
echo $ASCEND_TOOLKIT_HOME

# 根据版本安装（选择其一）：
# CANN 8.5.0 + Python 3.12:
pip install torch==2.5.1 --index-url https://mirrors.aliyun.com/pypi/simple
pip install torch_npu==2.6.0.post5 -i https://pypi.tuna.tsinghua.edu.cn/simple

# CANN 8.0 + Python 3.10:
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch_npu==2.1.0.post6 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**验证安装：**
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "import torch; import torch_npu; print(f'PyTorch: {torch.__version__}'); print(f'NPU: {torch_npu.__version__}'); print(f'NPU可用: {torch.npu.is_available()}')"
```

---

## 第四步：安装项目依赖

```bash
cd /data/user/user77/self/code

# 安装项目（可编辑模式）
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

# 或者手动安装依赖
pip install \
    transformers==4.51.1 \
    accelerate==1.7.0 \
    deepspeed \
    hydra-core>=1.3.2 \
    datasets \
    peft \
    math-verify[antlr4_9_3]==0.7.0 \
    orjson==3.10.16 \
    fastapi \
    uvicorn \
    wandb \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 第五步：准备数据集

```bash
# 使用脚本自动下载（如果数据集不存在）
python3 scripts/prepare_ascend_datasets.py

# 或者手动下载到指定目录
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p /data/user/user77/self/data/pope_datasets
# 下载数据集到上述目录
```

---

## 第六步：环境变量配置

将以下内容添加到 `~/.bashrc`（永久生效）：

```bash
# CANN 环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 昇腾设备
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Python 路径
export PYTHONPATH="/data/user/user77/self/code:$PYTHONPATH"

# HuggingFace 镜像（国内加速）
export HF_ENDPOINT=https://hf-mirror.com

# DeepSpeed HCCL 后端
export HCCL_BACKEND=1
```

```bash
# 生效
source ~/.bashrc
```

---

## 第七步：验证完整环境

```bash
# 运行验证脚本
bash scripts/verify_ascend_env.sh
```

**或手动验证：**
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "
import torch
import torch_npu
from pipelinerl.ascend_utils import IS_ASCEND, device_count

print('='*50)
print('POPE 昇腾环境验证')
print('='*50)
print(f'PyTorch: {torch.__version__}')
print(f'torch_npu: {torch_npu.__version__}')
print(f'NPU 可用: {torch.npu.is_available()}')
print(f'NPU 数量: {device_count()}')
print(f'IS_ASCEND: {IS_ASCEND}')

# 检查核心模块
from pipelinerl import launch
print('pipelinerl.launch: OK')

# 检查配置
from omegaconf import OmegaConf
cfg = OmegaConf.load('conf/ascend_base.yaml')
print('ascend_base.yaml: OK')

print('='*50)
print('环境验证通过!')
print('='*50)
"
```

---

## 一键启动训练

### 方式一：本地启动

```bash
cd /data/user/user77/self/code
source /usr/local/Ascend/ascend-toolkit/set_env.sh

./scripts/start_ascend_training.sh [配置名] [输出目录] [模型路径]

# 示例
./scripts/start_ascend_training.sh ascend_math ./outputs/test Qwen/Qwen2.5-7B-Instruct
```

### 方式二：HPC4 Slurm 提交

```bash
# 复制并修改脚本
cp scripts/submit_hpc4_ascend.sh /data/user/user77/self/

# 修改分区为有 NPU 的分区（如 ascend）
# 编辑脚本: --partition=ascend

# 提交任务
sbatch /data/user/user77/self/submit_hpc4_ascend.sh [配置名] [模型路径] [输出目录]

# 查看任务
squeue -u $USER
```

---

## 常用命令速查

| 命令 | 说明 |
|------|------|
| `source /usr/local/Ascend/ascend-toolkit/set_env.sh` | 加载 CANN |
| `npu-smi info` | 查看 NPU 状态 |
| `python -c "import torch_npu; print(torch_npu.npu.device_count())"` | 查看 NPU 数量 |
| `sinfo` | Slurm 查看分区 |
| `squeue -u $USER` | 查看任务队列 |

---

## 常见问题排查

### 问题 1：torch_npu 导入失败

```bash
# 解决方案
pip install torch_npu==2.6.0.post5 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 问题 2：NPU 不可用

```bash
# 检查
npu-smi info
ls /dev/davinci*

# 确保 CANN 已加载
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 问题 3：OOM 内存不足

```yaml
# 减小 conf/ascend_base.yaml 中的参数
finetune:
  train_batch_size: 2
  seq_length: 8192
```

### 问题 4：NCCL/HCCL 错误

```bash
# 昇腾必须使用 HCCL 后端
export HCCL_BACKEND=1

# 确保 deepspeed_config=ascend_stage3_bf16
```

---

## 文件结构

```
/data/user/user77/self/code/
├── pipelinerl/                 # 核心代码
│   ├── ascend_utils.py         # 昇腾兼容工具
│   ├── ascend_inference.py     # 昇腾推理（替代vLLM）
│   └── ...
├── conf/                       # 配置文件
│   ├── ascend_base.yaml        # 昇腾基础配置
│   ├── ascend_math.yaml        # 数学任务配置
│   └── deepspeed/
│       └── ascend_stage3_bf16.json  # DeepSpeed配置
├── scripts/                    # 脚本
│   ├── install_ascend.sh        # 安装脚本
│   ├── start_ascend_training.sh # 训练启动
│   ├── verify_ascend_env.sh    # 环境验证
│   └── submit_hpc4_ascend.sh   # HPC4提交
├── install_ascend.sh           # 主安装脚本
└── pyproject.toml              # 项目依赖
```

---

## 快速验证清单

- [ ] CANN 环境已加载
- [ ] `torch_npu` 可导入
- [ ] `torch.npu.is_available()` 返回 `True`
- [ ] `NPU` 设备数量 > 0
- [ ] `pipelinerl` 模块可导入
- [ ] 数据集目录存在
- [ ] 配置文件可加载

---

*文档版本: 1.0*
*最后更新: 2026-03-22*
