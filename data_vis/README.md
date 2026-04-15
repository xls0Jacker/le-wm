# data_vis 目录说明

`data_vis` 用来放和数据集结构排查相关的辅助脚本与文档。目录本身不保存 HDF5 数据；真实数据集位于 `$STABLEWM_HOME` 下。

可以把这套数据组织理解成两层：

1. 仓库内的 `data_vis` 目录负责“看结构、写说明、做排查”。
2. 仓库外的 `$STABLEWM_HOME/<namespace>/<dataset>.h5` 负责“真正存轨迹数据”。

## `inspect_h5_layout.py`

`inspect_h5_layout.py` 用来打印 HDF5 文件的层级结构、字段名、shape、dtype、attributes，以及每个 dataset 的一个样例值。

当前脚本内置了 4 个默认数据集映射：

- `pusht_expert_train.h5` -> `pusht/pusht_expert_train.h5`
- `tworoom.h5` -> `tworoom/tworoom.h5`
- `cube_single_expert.h5` -> `ogbench/cube_single_expert.h5`
- `reacher.h5` -> `dmc/reacher.h5`

示例：

```bash
python data_vis/inspect_h5_layout.py --root /workspace/data/STABLEWM_HOME
python data_vis/inspect_h5_layout.py --root /workspace/data/STABLEWM_HOME --dataset reacher.h5
```

### 关于 `pixels` 没有样例值

当前本机环境下，4 个数据文件里的 `pixels` 都能正常显示结构信息，例如 shape=`(N, 224, 224, 3)`、dtype=`uint8`，但样例值会显示成 `sample=<unavailable: ...>`。

原因不是脚本主动跳过了 `pixels`，而是本机缺少读取该图像列所需的 HDF5 plugin 目录 `/usr/local/lib/plugin`。脚本现在的行为是：

- 能读样例值的字段，打印一个样例值。
- 读不到样例值的字段，保留结构输出，并把错误信息写在 `sample=<unavailable: ...>` 里。

所以目前 `pixels` 仍然属于数据集的一部分，只是这个环境下无法把它的单条样例直接解出来。

## 数据文件放在哪里

训练和评估都通过 `stable_worldmodel.data.HDF5Dataset` 读取数据。配置里的数据集名 `name` 会被解析成：

```text
$STABLEWM_HOME/<name>.h5
```

例如：

- `config/train/data/pusht.yaml` 里的 `name: pusht/pusht_expert_train`
- 实际读取文件：`$STABLEWM_HOME/pusht/pusht_expert_train.h5`

本机已验证存在的 4 个数据文件：

- `pusht/pusht_expert_train.h5`
- `tworoom/tworoom.h5`
- `ogbench/cube_single_expert.h5`
- `dmc/reacher.h5`

## HDF5 通用结构

这 4 个文件目前都是“单个 `.h5` 文件保存整套 episode 轨迹”的结构。文件根目录下直接挂多个 dataset，没有额外的 group 分层。

最常见的字段可以分成四类。

### 1. episode 切片元数据

这些字段决定如何把整张大表还原成一条条 episode：

| 字段 | 含义 | 典型用途 |
| --- | --- | --- |
| `ep_len` | 每个 episode 的长度，长度等于 episode 数量。 | `HDF5Dataset` 按 episode 切片时必需。 |
| `ep_offset` | 每个 episode 在全局表中的起始行号。 | `HDF5Dataset` 按 episode 切片时必需。 |
| `episode_idx` / `ep_idx` | 每一行样本属于哪个 episode。不同数据集命名不同。 | 评估时定位起点 episode。 |
| `step_idx` | 当前行在所属 episode 内的时间步编号。 | 评估时选择起点和未来目标帧。 |
| `id` | 全局样本编号，不是所有数据集都有。 | 诊断或对账用途，训练本身通常不依赖。 |

其中 `ep_len` 和 `ep_offset` 是最关键的两个元数据；没有它们就无法可靠按 episode 取子序列。

### 2. 模型主要消费的观测 / 动作 / 状态列

| 字段 | 含义 | 在本仓库中的典型作用 |
| --- | --- | --- |
| `pixels` | 图像观测，通常是 `(N, 224, 224, 3)` 的 `uint8`。 | 训练时做图像预处理，是视觉 world model 的主输入。 |
| `action` | 动作向量。维度依任务而定。 | 训练和规划都会直接使用；不会像其他列那样被 `frameskip` 下采样。 |
| `proprio` | 低维本体状态，如 agent 位置、末端位置等。 | 某些任务训练直接加载，也常作为评估 reset / goal 的低维状态。 |
| `state` | 环境完整状态或较完整状态。 | PushT 评估时直接传给环境 `_set_state`。 |
| `observation` | 环境提供的低维观测向量。 | Reacher / OGBench 训练配置直接读取该列。 |
| `qpos` / `qvel` | 物理引擎的关节位置 / 速度。 | Reacher / OGBench 评估时用来精确恢复环境状态。 |

### 3. 任务语义或辅助标注列

| 字段 | 含义 | 备注 |
| --- | --- | --- |
| `reward` | 每一步奖励。 | 当前训练配置不直接依赖它。 |
| `terminated` | 是否因为任务终止条件结束。 | 常用于分析 episode 结束原因。 |
| `truncated` | 是否因为时间上限等外部条件截断。 | 常用于分析 episode 结束原因。 |
| `success` / `score` | 成功标记或任务得分。 | 不是所有数据集都有。 |
| `render_time` | 生成或记录该帧图像时的时间信息。 | 当前训练 / 评估配置未直接使用。 |
| `time` | 当前时间步或时间特征。 | OGBench 中存在，当前配置未直接使用。 |

### 4. 数据集专用状态列

这些字段不是所有任务都有，但在各自环境里很重要：

| 字段 | 含义 |
| --- | --- |
| `pos_agent` | TwoRoom 中 agent 的二维位置。 |
| `pos_target` | TwoRoom 中目标点的二维位置。 |
| `distance_to_target` | TwoRoom 中 agent 到目标点的距离。 |
| `finger_pos` | Reacher 中末端执行器位置。 |
| `target_pos` | Reacher 中目标点位置。 |
| `control` | OGBench 中控制器相关状态。 |
| `prev_qpos` / `prev_qvel` | OGBench 中上一时刻的物理状态。 |
| `privileged_block_0_pos` / `privileged_block_0_quat` / `privileged_block_0_yaw` | OGBench 中方块的特权位姿信息。 |
| `privileged_target_block` | OGBench 中目标方块 id。 |
| `privileged_target_block_pos` / `privileged_target_block_yaw` | OGBench 中目标方块应达到的目标位姿。 |
| `privileged_target_task` | OGBench 中任务标签，例如本机样例值是 `'cube'`。 |
| `target` | OGBench 中与目标相关的向量，维度和 `observation` 一致；当前仓库未直接消费该列。 |
| `proprio_*` | OGBench 中拆开的多个本体子字段，加载时可合并成逻辑列 `proprio`。 |

## 配置文件如何映射这些字段

`config/train/data/*.yaml` 和 `config/eval/*.yaml` 决定了 HDF5 里哪些列会被真正消费。

### `keys_to_load`

训练时直接暴露给模型的数据列：

- PushT: `pixels`、`action`、`proprio`、`state`
- TwoRoom: `pixels`、`action`、`proprio`
- Reacher: `pixels`、`action`、`observation`
- OGBench: `pixels`、`action`、`observation`

### `keys_to_cache`

启动时一次性读入内存的列。当前配置里主要缓存低维列，避免每次重复解码：

- PushT: `action`、`proprio`、`state`
- TwoRoom: `action`、`proprio`
- Reacher: `action`、`observation`
- OGBench: `action`、`observation`

### `keys_to_merge`

用于把多个原始列拼成一个逻辑列。当前最典型的是 `config/train/data/ogb.yaml`：

```yaml
keys_to_merge:
  proprio: proprio
```

这里右侧 `proprio` 不是单个字段名，而是一个前缀匹配规则。加载器会把所有以 `proprio` 开头的列拼接成逻辑列 `proprio`。对 `cube_single_expert.h5` 来说，被合并的原始列包括：

- `proprio_effector_pos`
- `proprio_effector_yaw`
- `proprio_gripper_contact`
- `proprio_gripper_opening`
- `proprio_gripper_vel`
- `proprio_joint_pos`
- `proprio_joint_vel`

因此，OGBench 里“逻辑上的 `proprio`”存在于加载器视角，但并不是 `.h5` 原始字段名。

## 评估阶段的 `goal_*` 不是原始文件列

`config/eval/*.yaml` 里会出现 `goal_state`、`goal_proprio`、`goal_qpos`、`goal_privileged_block_0_pos` 这类名字，但它们不是 HDF5 文件原始列，而是评估时动态生成的目标列。

`stable_worldmodel.World.evaluate_from_dataset()` 的基本逻辑是：

1. 从数据集中截取一段轨迹。
2. 取片段第一帧作为环境初始状态。
3. 取片段最后一帧作为目标状态。
4. 把最后一帧的字段名重命名成 `goal_*`。

例如：

- `state` -> `goal_state`
- `proprio` -> `goal_proprio`
- `qpos` -> `goal_qpos`
- `privileged_block_0_pos` -> `goal_privileged_block_0_pos`
- `privileged_block_0_quat` -> `goal_privileged_block_0_quat`
- `pixels` 会单独变成 `goal`

所以阅读数据集时要分清三层：

- `.h5` 里的原始列
- 训练配置里要加载 / 缓存 / 合并的列
- 评估时从未来帧派生出来的 `goal_*` 列

## 四个已验证数据文件说明

下面的内容基于本机真实文件结构和仓库当前的训练 / 评估配置整理。

### 1. `pusht/pusht_expert_train.h5`

用途：PushT 专家轨迹训练集。

实际字段：

- `pixels`: 图像观测。
- `action`: 2 维动作。
- `proprio`: 4 维低维本体状态。
- `state`: 7 维环境状态，评估时直接传给环境 `_set_state`。
- `episode_idx`: 行到 episode 的映射。
- `step_idx`: episode 内步号。
- `ep_len`, `ep_offset`: episode 元数据。

在本仓库中的作用：

- 训练直接读取 `pixels`、`action`、`proprio`、`state`。
- 评估时起始帧的 `state` 传给 `_set_state`。
- 未来帧的 `state` 会被改名成 `goal_state`，再传给 `_set_goal_state`。

数据规模特征：

- `18685` 个 episode。
- 每个 episode 长度固定为 `109`。

### 2. `tworoom/tworoom.h5`

用途：TwoRoom 导航任务数据集。

实际字段：

- `pixels`: 图像观测。
- `action`: 2 维动作。
- `proprio`: 2 维低维位置，当前配置里它就是评估所需的状态表示。
- `observation`: 10 维低维观测。
- `pos_agent`: agent 的二维位置。
- `pos_target`: target 的二维位置。
- `distance_to_target`: agent 到目标的距离。
- `reward`, `terminated`, `truncated`: 奖励与终止信息。
- `ep_idx`, `step_idx`, `ep_len`, `ep_offset`, `id`: episode / 行索引信息。
- `render_time`: 渲染相关时间信息。

在本仓库中的作用：

- 训练直接读取 `pixels`、`action`、`proprio`。
- 评估时把当前帧的 `proprio` 传给 `_set_state`。
- 未来帧的 `proprio` 会被改名成 `goal_proprio`，再传给 `_set_goal_state`。
- `pos_agent`、`pos_target`、`distance_to_target` 更偏分析或解释性字段，当前配置不直接依赖它们。

数据规模特征：

- `10000` 个 episode。
- episode 长度不固定。

### 3. `ogbench/cube_single_expert.h5`

用途：OGBench 单方块操作任务专家轨迹。

实际字段可以分成几组：

- 训练主字段：`pixels`、`action`、`observation`
- 物理状态：`qpos`、`qvel`、`prev_qpos`、`prev_qvel`、`control`
- 方块特权状态：`privileged_block_0_pos`、`privileged_block_0_quat`、`privileged_block_0_yaw`
- 目标定义：`privileged_target_block`、`privileged_target_block_pos`、`privileged_target_block_yaw`、`privileged_target_task`
- 本体子字段：`proprio_effector_pos`、`proprio_effector_yaw`、`proprio_gripper_contact`、`proprio_gripper_opening`、`proprio_gripper_vel`、`proprio_joint_pos`、`proprio_joint_vel`
- 其他辅助列：`target`、`time`、`reward`、`success`、`terminated`、`truncated`、`render_time`
- 索引列：`ep_idx`、`step_idx`、`ep_len`、`ep_offset`、`id`

在本仓库中的作用：

- 训练配置直接加载 `pixels`、`action`、`observation`。
- 加载器会把所有 `proprio_*` 原始列合并成逻辑列 `proprio`，用于统一的数据接口。
- 评估时当前帧的 `qpos` / `qvel` 传给 `set_state`，用于精确恢复环境状态。
- 未来帧的 `privileged_block_0_pos` 和 `privileged_block_0_quat` 会变成 `goal_privileged_block_0_pos` / `goal_privileged_block_0_quat`，再传给 `set_target_pos`，作为方块目标位姿。
- `target`、`time`、`reward`、`success` 等字段当前配置不直接消费，但对理解原始数据仍有帮助。

数据规模特征：

- `10000` 个 episode。
- 每个 episode 长度固定为 `201`。

### 4. `dmc/reacher.h5`

用途：DMControl Reacher 任务数据集。

实际字段：

- `pixels`: 图像观测。
- `action`: 2 维动作。
- `observation`: 6 维低维观测。
- `qpos`, `qvel`: 机械臂状态。
- `finger_pos`: 末端执行器位置。
- `target_pos`: 目标位置。
- `reward`, `score`, `success`, `terminated`, `truncated`: 奖励与结果字段。
- `ep_idx`, `step_idx`, `ep_len`, `ep_offset`, `id`: episode / 行索引信息。
- `render_time`: 渲染相关时间信息。

在本仓库中的作用：

- 训练直接读取 `pixels`、`action`、`observation`。
- 评估时当前帧的 `qpos` / `qvel` 传给 `set_state`。
- 未来帧的 `qpos` 会变成 `goal_qpos`，再传给 `set_target_qpos` 作为目标姿态。
- `finger_pos` 和 `target_pos` 是理解任务几何关系的重要辅助列，但当前配置不直接把它们喂给模型。

数据规模特征：

- `10000` 个 episode。
- 每个 episode 长度固定为 `201`。

## 训练和评估如何消费这些字段

### 训练

`train.py` 会通过 `swm.data.HDF5Dataset(**cfg.data.dataset, transform=None)` 读取 `.h5`，随后：

- 对 `pixels` 做图像预处理。
- 对其他低维列做标准化。
- 把字段维度写回模型配置。

因此，数据文档最关键的是回答两件事：

1. 某个字段是否真的存在于 `.h5`。
2. 它在训练里是原始列、缓存列，还是合并后的逻辑列。

### 评估 / 可视化回放

`eval.py` 读取数据集后，会：

- 按 `episode_idx` / `ep_idx` 和 `step_idx` 选起点。
- 取未来 `goal_offset_steps` 之后的一帧作为目标。
- 生成 `goal_*` 目标列。
- 把这些值传进环境 `set_state`、`_set_state`、`set_target_pos`、`set_target_qpos` 或 `_set_goal_state` 等 callable。

因此，“看懂数据集”不能只看 `.h5` 字段名，还要同时看：

- 原始 HDF5 字段。
- Hydra 配置里声明的 `keys_to_load` / `keys_to_cache` / `keys_to_merge`。
- 评估时代码如何把原始字段映射成 `goal_*`。

## 排查建议

如果后续新增数据集，建议按下面顺序检查：

1. 先用 `python data_vis/inspect_h5_layout.py --root <STABLEWM_HOME>` 看结构。
2. 确认是否包含 `ep_len` 和 `ep_offset`。
3. 确认 episode 索引列叫 `episode_idx` 还是 `ep_idx`。
4. 确认 `pixels` 是否只是“样例值读不到”，还是整列本身都不存在。
5. 对照 `config/train/data/*.yaml` 检查 `keys_to_load` / `keys_to_cache` / `keys_to_merge` 是否和实际字段一致。
6. 对照 `config/eval/*.yaml` 检查 reset / goal 所依赖的字段是否存在，例如 `state`、`proprio`、`qpos`、`qvel`、`privileged_*`。

如果这些点对不上，通常不是模型问题，而是数据文件结构和配置没有对齐。
