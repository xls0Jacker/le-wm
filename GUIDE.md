# LeWorldModel (LeWM) 训练与评估指南

## 项目简介

LeWM 是一个基于 Joint-Embedding Predictive Architecture (JEPA) 的世界模型，能够从原始像素端到端地稳定训练。模型仅使用两个损失项：下一嵌入预测损失（prediction loss）和高斯分布正则化损失（SIGReg），参数量约 15M，可在单 GPU 上数小时内完成训练。

## 1. 环境安装

```bash
uv venv --python=3.10
source .venv/bin/activate
uv pip install stable-worldmodel[train,env]
```

依赖的核心库：
- `stable-worldmodel` — 环境管理、规划与评估
- `stable-pretraining` — 训练框架（基于 PyTorch Lightning）
- `hydra-core` — 配置管理
- `wandb` — 实验日志

## 2. 数据准备

### 2.1 下载数据

从 [HuggingFace](https://huggingface.co/collections/quentinll/lewm) 下载 HDF5 格式的数据集，并解压：

```bash
tar --zstd -xvf archive.tar.zst
```
> unzstd pusht_expert_train.h5.zst

### 2.2 放置数据

将解压后的 `.h5` 文件放在 `$STABLEWM_HOME` 目录下（默认为 `~/.stable-wm/`）。可自定义路径：

```bash
export STABLEWM_HOME=/path/to/your/storage
```

### 2.3 可用数据集

| 数据集名称 | 配置文件 | 说明 |
|:---|:---|:---|
| `pusht_expert_train` | `config/train/data/pusht.yaml` | PushT 推块任务 |
| `tworoom` | `config/train/data/tworoom.yaml` | 双房间导航任务 |
| `ogbench/cube_single_expert` | `config/train/data/ogb.yaml` | OGBench 立方体操作 |
| `reacher` | `config/train/data/dmc.yaml` | DeepMind Control Reacher |

每个数据集加载 `pixels`（图像）、`action`（动作）以及任务相关的观测列（如 `proprio`、`state`、`observation`）。

## 3. 训练

### 3.1 配置 WandB

编辑 `config/train/lewm.yaml`，设置你的 WandB 账号信息：

```yaml
wandb:
  enabled: True  # 设为 False 可关闭日志
  config:
    entity: your_entity
    project: your_project
```
> WandB 是一个实验追踪平台，用来在训练过程中实时记录和可视化。

### 3.2 启动训练

```bash
# 训练 PushT 任务（默认）
python train.py data=pusht

# 训练其他任务
python train.py data=tworoom
python train.py data=ogbench
python train.py data=dmc
```

`data=xxx` 对应 `config/train/data/` 下的 YAML 文件名（不含 `.yaml` 后缀）。

### 3.3 关键训练参数

以下参数均在 `config/train/lewm.yaml` 中配置：

| 参数 | 默认值 | 说明 |
|:---|:---|:---|
| `trainer.max_epochs` | 100 | 训练轮数 |
| `trainer.precision` | bf16 | 混合精度训练 |
| `loader.batch_size` | 128 | 批大小 |
| `optimizer.lr` | 5e-5 | 学习率 |
| `optimizer.weight_decay` | 1e-3 | 权重衰减 |
| `encoder_scale` | tiny | ViT 编码器规模 |
| `img_size` | 224 | 输入图像尺寸 |
| `patch_size` | 14 | ViT patch 大小 |
| `wm.history_size` | 3 | 历史帧数 |
| `wm.num_preds` | 1 | 预测步数 |
| `wm.embed_dim` | 192 | 嵌入维度 |
| `loss.sigreg.weight` | 0.09 | SIGReg 正则化权重（唯一需要调的损失超参） |
| `train_split` | 0.9 | 训练集比例 |
| `seed` | 3072 | 随机种子 |

也可在命令行覆盖任意参数（Hydra 语法）：

```bash
python train.py data=pusht trainer.max_epochs=50 loader.batch_size=64 optimizer.lr=1e-4
```

### 3.4 训练输出

- 检查点保存在 `$STABLEWM_HOME/{hydra_job_id}/` 下
- 每个 epoch 结束保存 `lewm_epoch_{N}_object.ckpt`（模型对象）
- 训练结束保存 `lewm_weights.ckpt`（权重字典）
- 训练配置副本保存为 `config.yaml`

### 3.5 模型架构概要

训练流程（`train.py` 中的 `lejepa_forward`）：
1. 使用 ViT 编码器将图像序列编码为嵌入向量
2. 使用动作编码器将动作编码
3. 使用自回归 Transformer 预测器预测下一步嵌入
4. 计算预测损失（MSE）+ SIGReg 正则化损失

```
总损失 = pred_loss + λ × sigreg_loss
```

## 4. 评估（规划）

评估通过模型预测控制（MPC）在环境中规划动作，测试世界模型的有效性。

### 4.1 使用预训练检查点

从 [Google Drive](https://drive.google.com/drive/folders/1r31os0d4-rR0mdHc7OlY_e5nh3XT4r4e) 下载检查点，解压后放在 `$STABLEWM_HOME/` 下。

### 4.2 启动评估

```bash
> Evaluation configs live under config/eval/. Set the policy field to the checkpoint path relative to $STABLEWM_HOME, without the _object.ckpt suffix
# 评估 PushT 任务
python eval.py --config-name=pusht.yaml policy=pusht/lewm_epoch_10

# 评估 TwoRoom 任务
python eval.py --config-name=tworoom.yaml policy=tworoom/lewm_epoch_10

# 评估 Cube 任务
python eval.py --config-name=cube.yaml policy=ogbench/lewm_epoch_10

# 评估 Reacher 任务
python eval.py --config-name=reacher.yaml policy=dmc/lewm_epoch_10

# 使用随机策略作为基线
python eval.py --config-name=pusht.yaml policy=random
```

**注意**：`policy` 参数是检查点相对于 `$STABLEWM_HOME` 的路径，**不要**加 `_object.ckpt` 后缀。

### 4.3 评估参数

评估配置在 `config/eval/` 下的 YAML 文件中：

| 参数 | 默认值 | 说明 |
|:---|:---|:---|
| `eval.num_eval` | 50 | 评估的 episode 数量 |
| `eval.eval_budget` | 50 | 每个 episode 的最大步数 |
| `eval.goal_offset_steps` | 25 | 目标帧的偏移步数 |
| `plan_config.horizon` | 5 | 规划的时间步长 |
| `plan_config.action_block` | 5 | 动作块大小（等于 frameskip） |

### 4.4 求解器选择

支持两种 MPC 求解器（`config/eval/solver/`）：

- **CEM**（默认）— Cross-Entropy Method，采样 300 个候选动作，保留 top-30，迭代 30 步
- **Adam** — 基于梯度的优化器，100 个采样，学习率 0.1

```bash
# 使用 Adam 求解器
python eval.py --config-name=pusht.yaml policy=pusht/lewm solver=adam

# 使用 CEM 求解器（默认）
python eval.py --config-name=pusht.yaml policy=pusht/lewm solver=cem
```

### 4.5 评估输出

评估结果追加写入检查点同目录下的结果文件（如 `pusht_results.txt`），包含：
- 完整配置
- 评估指标（metrics）
- 评估耗时

## 5. 加载检查点（编程接口）

```python
import stable_worldmodel as swm

# 加载模型（用于 MPC 评估）
cost = swm.policy.AutoCostModel('pusht/lewm')

# 参数说明：
# - run_name: 相对于 $STABLEWM_HOME 的路径，不含 _object.ckpt 后缀
# - cache_dir: 可选，覆盖检查点根目录
```

## 6. 项目文件结构

```
le-wm/
├── train.py          # 训练入口
├── eval.py           # 评估入口
├── jepa.py           # JEPA 模型（编码、预测、rollout、cost 计算）
├── module.py         # 网络模块（Transformer、ARPredictor、SIGReg、MLP、Embedder）
├── utils.py          # 工具函数（图像预处理、数据标准化、模型保存回调）
├── config/
│   ├── train/
│   │   ├── lewm.yaml           # 主训练配置
│   │   ├── data/
│   │   │   ├── pusht.yaml      # PushT 数据配置
│   │   │   ├── tworoom.yaml    # TwoRoom 数据配置
│   │   │   ├── ogb.yaml        # OGBench 数据配置
│   │   │   └── dmc.yaml        # DMC Reacher 数据配置
│   │   └── launcher/
│   │       └── local.yaml      # 本地运行配置
│   └── eval/
│       ├── pusht.yaml          # PushT 评估配置
│       ├── tworoom.yaml        # TwoRoom 评估配置
│       ├── cube.yaml           # Cube 评估配置
│       ├── reacher.yaml        # Reacher 评估配置
│       ├── solver/
│       │   ├── cem.yaml        # CEM 求解器配置
│       │   └── adam.yaml       # Adam 求解器配置
│       └── launcher/
│           └── local.yaml      # 本地评估配置
```

## 7. 快速开始示例

```bash
# 1. 安装环境
uv venv --python=3.10 && source .venv/bin/activate
uv pip install stable-worldmodel[train,env]

# 2. 下载并放置 PushT 数据到 ~/.stable-wm/

# 3. 训练
python train.py data=pusht

# 4. 评估（使用训练好的检查点）
python eval.py --config-name=pusht.yaml policy=pusht/lewm
```
