import os

# 作用：在无头环境中强制 MuJoCo 使用 EGL 渲染后端。
os.environ["MUJOCO_GL"] = "egl"

import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm


# 作用：构造评估阶段使用的图像预处理流水线。
def img_transform(cfg):
    # 按顺序定义图像转换步骤，确保输入分布与训练时一致。
    transform = transforms.Compose(
        [
            # 把输入统一封装成 torchvision 的图像对象。
            transforms.ToImage(),
            # 转成 float32 并缩放到 [0, 1]。
            transforms.ToDtype(torch.float32, scale=True),
            # 使用 ImageNet 统计量做归一化，匹配视觉编码器预期。
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            # 把图像缩放到评估配置指定的尺寸。
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    # 返回完整的图像预处理流水线。
    return transform


# 作用：统计指定 episode 列表中每个 episode 的长度。
def get_episodes_length(dataset, episodes):
    # 兼容不同数据集对 episode 索引列的命名差异。
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    # 读取每一行所属的 episode 编号。
    episode_idx = dataset.get_col_data(col_name)
    # 读取每一行在 episode 内部的时间步编号。
    step_idx = dataset.get_col_data("step_idx")
    # 准备逐个 episode 收集长度。
    lengths = []
    # 遍历外部指定的 episode 编号。
    for ep_id in episodes:
        # 对同一 episode 的所有 step_idx 取最大值并加一，得到该 episode 的长度。
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    # 把长度列表转换成 numpy 数组返回。
    return np.array(lengths)


# 作用：根据配置从缓存目录中加载评估数据集。
def get_dataset(cfg, dataset_name):
    # 优先使用显式配置的 cache_dir，否则退回 stable_worldmodel 默认缓存目录。
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    # 构造 HDF5Dataset，只缓存评估需要访问的列。
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    # 返回加载完成的数据集对象。
    return dataset


# 作用：构造评估环境与策略，并在数据集采样的起点上执行世界模型评估。
@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    # 规划总步数不能超过评估预算，否则求解出来的动作序列无法完整执行。
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    # 把环境最大步数设置成评估预算的两倍，给规划策略留出充足执行空间。
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    # 创建 world 对象，后续会在其中挂载策略并执行评估。
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # 同时为当前观测和目标观测创建图像 transform。
    transform = {
        # 当前状态像素使用统一预处理。
        "pixels": img_transform(cfg),
        # 目标图像也使用同样的预处理，保证编码空间一致。
        "goal": img_transform(cfg),
    }

    # 加载实际用于评估采样的数据集。
    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    # 这里直接复用评估数据集作为统计量来源。
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    # 再次兼容 episode 索引列名差异。
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    # 取出所有唯一 episode 编号，后续用它们计算 episode 长度。
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    # process 用于保存每个非图像列的标准化器。
    process = {}
    # 遍历评估时需要缓存的所有列。
    for col in cfg.dataset.keys_to_cache:
        # 像素列由 transform 处理，不需要走标准化器。
        if col in ["pixels"]:
            continue
        # 为当前列创建 sklearn 的标准化器。
        processor = preprocessing.StandardScaler()
        # 读取当前列的全部数据。
        col_data = stats_dataset.get_col_data(col)
        # 剔除带有 NaN 的行，避免标准化器拟合出无效统计量。
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        # 根据有效数据拟合均值和方差。
        processor.fit(col_data)
        # 保存该列对应的标准化器。
        process[col] = processor

        # 非动作列额外复制一份给 goal_ 前缀字段使用。
        if col != "action":
            process[f"goal_{col}"] = process[col]

    # 从配置里读取评估策略名称，默认使用随机策略。
    policy = cfg.get("policy", "random")

    # 如果不是随机策略，就构造基于世界模型的规划策略。
    if policy != "random":
        # 根据策略配置加载自动代价模型。
        model = swm.policy.AutoCostModel(cfg.policy)
        # 把模型移动到 GPU 上运行评估。
        model = model.to("cuda")
        # 切到 eval 模式，关闭 dropout 等训练行为。
        model = model.eval()
        # 显式关闭梯度，减少评估开销。
        model.requires_grad_(False)
        # 允许插值位置编码，适配不同长度或分辨率输入。
        model.interpolate_pos_encoding = True
        # 构造规划配置对象。
        config = swm.PlanConfig(**cfg.plan_config)
        # 按 Hydra 配置实例化求解器。
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        # 将求解器、配置、标准化器和图像变换组合成世界模型策略。
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )

    else:
        # 随机策略不依赖模型，只作为基线使用。
        policy = swm.policy.RandomPolicy()

    # 非随机策略把结果输出到模型目录附近；随机策略则输出到当前脚本目录。
    results_path = (
        Path(swm.data.utils.get_cache_dir(), cfg.policy).parent
        if cfg.policy != "random"
        else Path(__file__).parent
    )

    # 先统计每个 episode 的总长度。
    episode_len = get_episodes_length(dataset, ep_indices)
    # 对每个 episode 计算允许作为起点的最大 step_idx。
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    # 建立 episode id 到最大起始索引的映射表。
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    # 再次兼容 episode 索引列名。
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    # 为数据集的每一行查出所在 episode 对应的最大合法起点。
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    # 只保留 step_idx 不超过合法起点上界的行。
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    # 取出所有合法起点在数据集中的行号。
    valid_indices = np.nonzero(valid_mask)[0]
    # 打印合法起点数量，便于排查评估样本不足的问题。
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    # 用固定随机种子创建 numpy 采样器。
    g = np.random.default_rng(cfg.seed)
    # 从合法起点中无放回采样若干评估起点。
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )

    # 对采样出的索引排序，避免 HDF5Dataset 在乱序 fancy indexing 下出问题。
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    # 打印选中的数据集行号，便于复现实验。
    print(random_episode_indices)

    # 根据采样行号取出对应的 episode 编号。
    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    # 同时取出这些样本在 episode 中的起始 step_idx。
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    # 如果合法 episode 数量不足，直接报错提示配置不合理。
    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    # 把策略挂载到 world 上，后续评估由 world 统一调度。
    world.set_policy(policy)

    # 记录评估开始时间，用于统计总耗时。
    start_time = time.time()
    # 从数据集起点回放评估，执行策略并收集指标。
    metrics = world.evaluate_from_dataset(
        dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset_steps=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video_path=results_path,
    )
    # 记录评估结束时间。
    end_time = time.time()
    
    # 在终端打印最终指标。
    print(metrics)

    # 拼出结果文件完整路径。
    results_path = results_path / cfg.output.filename
    # 确保结果文件所在目录存在。
    results_path.parent.mkdir(parents=True, exist_ok=True)

    # 以追加方式写入评估配置和结果，保留历史运行记录。
    with results_path.open("a") as f:
        # 先写一个空行，把这次评估与之前的结果分隔开。
        f.write("\n")  # separate from previous runs

        # 写入配置标题。
        f.write("==== CONFIG ====\n")
        # 把当前完整配置写入结果文件。
        f.write(OmegaConf.to_yaml(cfg))
        # 在配置和结果之间补一个空行。
        f.write("\n")

        # 写入结果标题。
        f.write("==== RESULTS ====\n")
        # 写入指标字典的字符串表示。
        f.write(f"metrics: {metrics}\n")
        # 写入本次评估耗时。
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")


# 作用：允许该文件被直接运行时作为评估脚本入口。
if __name__ == "__main__":
    # 调用 Hydra 入口函数开始评估。
    run()
