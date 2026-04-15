import numpy as np
import torch
from pathlib import Path
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback


# 作用：构造图像列的预处理流水线，使输入适配视觉编码器。
def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    # 读取 ImageNet 的均值和方差，保持与预训练视觉模型的输入分布一致。
    imagenet_stats = dt.dataset_stats.ImageNet
    # 创建将原始图像转成张量并按 ImageNet 统计量归一化的变换。
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    # 创建把图像缩放到目标分辨率的变换。
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    # 按先转图像再缩放的顺序组合变换并返回。
    return dt.transforms.Compose(to_image, resize)


# 作用：为指定数据列构造按均值和标准差标准化的变换。
def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    # 读取整列原始数据。
    col_data = dataset.get_col_data(source)
    # 转成 torch 张量，便于后续计算均值和标准差。
    data = torch.from_numpy(np.array(col_data))
    # 去掉包含 NaN 的无效行，避免统计量被污染。
    data = data[~torch.isnan(data).any(dim=1)]
    # 计算列特征的均值。
    mean = data.mean(0, keepdim=True).clone()
    # 计算列特征的标准差。
    std = data.std(0, keepdim=True).clone()

    # 作用：对输入张量执行按列标准化。
    def norm_fn(x):
        # 用预先计算好的均值和标准差进行标准化，并确保输出是 float。
        return ((x - mean) / std).float()

    # 把普通 torch 函数封装成 stable_pretraining 可识别的数据变换对象。
    normalizer = dt.transforms.WrapTorchTransform(norm_fn, source=source, target=target)
    # 返回标准化变换。
    return normalizer


class ModelObjectCallBack(Callback):
    """Callback to pickle model object after each epoch."""

    # 作用：初始化完整模型对象保存回调的输出目录和命名规则。
    def __init__(self, dirpath, filename="model_object", epoch_interval: int = 1):
        # 调用父类构造函数初始化 Callback。
        super().__init__()
        # 保存输出目录路径。
        self.dirpath = Path(dirpath)
        # 保存输出文件名前缀。
        self.filename = filename
        # 保存按多少个 epoch 导出一次模型对象。
        self.epoch_interval = epoch_interval

    # 作用：在每个训练 epoch 结束后按规则导出完整模型对象。
    def on_train_epoch_end(self, trainer, pl_module):
        # 先执行父类默认逻辑。
        super().on_train_epoch_end(trainer, pl_module)

        # 生成当前 epoch 对应的模型对象输出路径。
        output_path = (
            self.dirpath
            / f"{self.filename}_epoch_{trainer.current_epoch + 1}_object.ckpt"
        )

        # 只允许全局主进程执行保存，避免分布式训练重复写文件。
        if trainer.is_global_zero:
            # 如果当前 epoch 命中保存间隔，就导出一次模型对象。
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._dump_model(pl_module.model, output_path)

            # 无论是否命中间隔，最后一个 epoch 都再额外保存一次。
            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._dump_model(pl_module.model, output_path)

    # 作用：将完整模型对象序列化到磁盘，并在失败时打印错误。
    def _dump_model(self, model, path):
        # 用 torch.save 持久化整个模型对象。
        try:
            torch.save(model, path)
        # 如果保存失败，就打印异常信息，避免训练静默出错。
        except Exception as e:
            print(f"Error saving model object: {e}")
