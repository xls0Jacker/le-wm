from functools import partial
from pathlib import Path, PurePosixPath

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from jepa import JEPA
from module import ARPredictor, Embedder, MLP, SIGReg
from utils import get_column_normalizer, get_img_preprocessor, ModelObjectCallBack


# 作用：从数据集名称中提取顶层命名空间，用于组织训练输出目录。
def get_dataset_namespace(dataset_name: str) -> str:
    # 把配置中的数据集名称统一转成 Posix 路径片段，兼容带有多级目录的数据集名。
    parts = PurePosixPath(str(dataset_name)).parts
    # 如果没有任何片段，说明配置缺失有效的数据集名称，直接报错阻止训练继续。
    if not parts:
        raise ValueError("cfg.data.dataset.name must not be empty")
    # 返回第一段作为命名空间，让同一类数据集的实验输出落到同一目录树下。
    return parts[0]


# 作用：定义 LeJEPA 的单步前向逻辑，完成编码、预测和损失计算。
def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""

    # 读取历史窗口长度，决定用多少帧上下文来预测未来表征。
    ctx_len = cfg.wm.history_size
    # 读取预测步长，决定目标表征在时间上向后错开多少步。
    n_preds = cfg.wm.num_preds
    # 读取 SIGReg 的损失权重，用于平衡预测损失和正则项。
    lambd = cfg.loss.sigreg.weight

    # 序列边界上的动作可能被填成 NaN，这里统一替换成 0，避免动作编码器收到非法输入。
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    # 先让底层 JEPA 模型把观测和动作编码成时序表征。
    output = self.model.encode(batch)

    # 取出观测嵌入，形状为 (B, T, D)。
    emb = output["emb"]  # (B, T, D)
    # 取出动作嵌入，稍后将与观测上下文一起送入预测器。
    act_emb = output["act_emb"]

    # 取前 ctx_len 帧观测嵌入作为预测器上下文。
    ctx_emb = emb[:, :ctx_len]
    # 取前 ctx_len 帧动作嵌入作为条件输入。
    ctx_act = act_emb[:, : ctx_len]

    # 目标是未来 n_preds 步之后的观测表征，因此这里向后切片得到监督信号。
    tgt_emb = emb[:, n_preds:] # label
    # 用上下文观测和动作条件预测未来的表征序列。
    pred_emb = self.model.predict(ctx_emb, ctx_act) # pred

    # 预测损失使用均方误差，直接约束预测嵌入接近目标嵌入。
    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    # SIGReg 需要以 (T, B, D) 的布局接收输入，因此这里先转置时间和 batch 维。
    output["sigreg_loss"]= self.sigreg(emb.transpose(0, 1))
    # 总损失等于预测损失与带权重的分布正则之和。
    output["loss"] = output["pred_loss"] + lambd * output["sigreg_loss"]

    # 只把带有 loss 字样的项挑出来记录，避免日志里混入大张量输出。
    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    # 在 step 级别记录损失，并在分布式训练时做同步。
    self.log_dict(losses_dict, on_step=True, sync_dist=True)
    # 返回包含损失和中间结果的字典，供 stable_pretraining 框架继续处理。
    return output


# 作用：构建数据集、模型、优化器与 Trainer，并启动训练流程。
@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    # 按配置创建 HDF5 数据集对象，初始时先不挂接 transform。
    dataset = swm.data.HDF5Dataset(**cfg.data.dataset, transform=None)
    # 首先加入图像预处理，把像素转换成模型可直接编码的张量形式。
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]
    
    # open_dict 允许在 OmegaConf 的结构化配置上临时写入新字段。
    with open_dict(cfg):
        # 遍历所有需要加载的列，为非图像列追加标准化处理。
        for col in cfg.data.dataset.keys_to_load:
            # 像素列已经由图像预处理负责，直接跳过。
            if col.startswith("pixels"):
                continue

            # 为当前列构造按数据集统计量归一化的 transform。
            normalizer = get_column_normalizer(dataset, col, col)
            # 把该归一化步骤追加到 transform 链中。
            transforms.append(normalizer)

            # 同时把列维度写回模型配置，供后续网络构建时读取。
            setattr(cfg.wm, f"{col}_dim", dataset.get_dim(col))

    # 将所有预处理顺序组合成一个统一的 transform。
    transform = spt.data.transforms.Compose(*transforms)
    # 把最终 transform 挂到数据集上，让 DataLoader 读取时自动生效。
    dataset.transform = transform

    # 创建带固定随机种子的生成器，保证数据划分和打乱可复现。
    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    # 按 train_split 将数据集切成训练集和验证集。
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    # 训练集开启 shuffle 和 drop_last，保证 batch 形状稳定且采样顺序随机。
    train = torch.utils.data.DataLoader(train_set, **cfg.loader,shuffle=True, drop_last=True, generator=rnd_gen)
    # 验证集关闭 shuffle，并保留尾部样本以完整评估验证性能。
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    
    ##############################
    ##       model / optim      ##
    ##############################

    # 使用 stable_pretraining 提供的 ViT 工具函数创建视觉编码器。
    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale,
        patch_size=cfg.patch_size,
        image_size=cfg.img_size,
        pretrained=False,
        use_mask_token=False,
    )

    # 读取编码器隐藏维度，作为后续模块的默认内部维度。
    hidden_dim = encoder.config.hidden_size
    # 如果配置里显式给了嵌入维度就使用，否则退回到编码器隐藏维度。
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    # 一条高层动作可能覆盖多个环境步，因此有效动作输入维度要乘以 frameskip。
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim

    # 构造自回归预测器，根据历史表征和动作条件预测未来表征。
    predictor = ARPredictor(
        num_frames=cfg.wm.history_size,
        input_dim=embed_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        **cfg.predictor,
    )

    # 构造动作编码器，把原始动作序列映射到与视觉表征同量级的嵌入空间。
    action_encoder = Embedder(input_dim=effective_act_dim, emb_dim=embed_dim)
    
    # 构造观测投影头，把编码器输出压到训练目标使用的嵌入空间。
    projector = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )

    # 构造预测结果投影头，把预测器输出对齐到目标嵌入空间。
    predictor_proj = MLP(
        input_dim=hidden_dim,
        output_dim=embed_dim,
        hidden_dim=2048,
        norm_fn=torch.nn.BatchNorm1d,
    )

    # 组装完整的 JEPA 世界模型，包括视觉编码、动作编码和未来表征预测。
    world_model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=predictor_proj,
    )

    # 定义 stable_pretraining 所需的优化器配置字典。
    optimizers = {
        'model_opt': {
            # 指定优化器作用在 Module 中名为 model 的子模块上。
            "modules": 'model',
            # 直接复用配置文件中的优化器参数。
            "optimizer": dict(cfg.optimizer),
            # 学习率调度器采用线性预热加余弦退火。
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            # 按 epoch 更新调度器。
            "interval": "epoch",
        },
    }

    # 把训练集和验证集包装成 stable_pretraining 的 DataModule。
    data_module = spt.data.DataModule(train=train, val=val)
    # 用 stable_pretraining.Module 封装底层模型、损失逻辑和优化器配置。
    world_model = spt.Module(
        model = world_model,
        sigreg = SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##       training       ##
    ##########################

    # 根据数据集名称生成训练输出目录的命名空间。
    dataset_namespace = get_dataset_namespace(cfg.data.dataset.name)
    # 默认把实验结果放在 stable_worldmodel 的缓存目录下。
    run_dir = Path(swm.data.utils.get_cache_dir(), dataset_namespace)
    # 如果配置里提供了子目录，再进一步细分本次实验输出位置。
    if cfg.get("subdir"):
        run_dir = run_dir / cfg.subdir

    # 默认不开启 logger，只有在 wandb.enabled 为真时才创建 WandbLogger。
    logger = None
    if cfg.wandb.enabled:
        # 根据配置创建 Weights & Biases 日志器。
        logger = WandbLogger(**cfg.wandb.config)
        # 将完整超参数写入 wandb，便于后续复现实验。
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    # 确保训练输出目录存在。
    run_dir.mkdir(parents=True, exist_ok=True)
    # 把本次实际使用的配置另存一份，便于离线复查。
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    # 每隔若干 epoch 额外保存一次完整模型对象，方便评估阶段直接加载。
    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir, filename=cfg.output_model_name, epoch_interval=1,
    )

    # 创建 Lightning Trainer，接管训练循环、设备调度与日志记录。
    trainer = pl.Trainer(
        **cfg.trainer,
        # 把默认输出目录指向当前实验目录。
        default_root_dir=str(run_dir),
        # 注册模型对象保存回调。
        callbacks=[object_dump_callback],
        # 只跑一次 sanity validation，尽早发现数据或模型问题。
        num_sanity_val_steps=1,
        # 挂载可选的 wandb logger。
        logger=logger,
        # 启用 Lightning checkpoint，保存权重状态。
        enable_checkpointing=True,
    )

    # Manager 负责把 trainer、module 和 data 组合起来并统一启动训练。
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        # 指定权重 checkpoint 的保存路径。
        ckpt_path=run_dir / f"{cfg.output_model_name}_weights.ckpt",
    )

    # 真正启动训练主循环。
    manager()
    # 显式返回，保持入口函数语义清晰。
    return


# 作用：允许该文件被直接执行时以脚本方式启动训练。
if __name__ == "__main__":
    # 调用 Hydra 装饰后的入口函数。
    run()
