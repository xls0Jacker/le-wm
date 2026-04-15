"""JEPA Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


# 作用：复制张量并切断梯度，避免 rollout 过程中意外共享计算图。
def detach_clone(v):
    # 如果输入是张量，就先 detach 再 clone；否则原样返回非张量对象。
    return v.detach().clone() if torch.is_tensor(v) else v


class JEPA(nn.Module):

    # 作用：初始化 JEPA 世界模型的各个子模块。
    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
    ):
        # 调用父类构造函数初始化 Module。
        super().__init__()

        # 保存视觉编码器，用于把观测图像编码成时序表征。
        self.encoder = encoder
        # 保存自回归预测器，用于根据上下文预测未来表征。
        self.predictor = predictor
        # 保存动作编码器，用于把动作序列映射到条件空间。
        self.action_encoder = action_encoder
        # 保存观测投影头；如果未提供则退化为恒等映射。
        self.projector = projector or nn.Identity()
        # 保存预测投影头；如果未提供则退化为恒等映射。
        self.pred_proj = pred_proj or nn.Identity()

    # 作用：把观测图像和动作编码成后续训练或规划使用的嵌入表示。
    def encode(self, info):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """

        # 取出像素观测并转成 float，保证编码器输入类型正确。
        pixels = info['pixels'].float()
        # 保存 batch 大小，稍后把拍平后的结果恢复成 (B, T, D)。
        b = pixels.size(0)
        # 把 batch 维和时间维拍平，便于一次性送入视觉编码器。
        pixels = rearrange(pixels, "b t ... -> (b t) ...") # flatten for encoding
        # 调用视觉编码器得到 patch/CLS 特征。
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        # 取 CLS token 作为每帧图像的全局表征。
        pixels_emb = output.last_hidden_state[:, 0]  # cls token
        # 通过观测投影头把编码器输出映射到目标嵌入空间。
        emb = self.projector(pixels_emb)
        # 把拍平后的嵌入恢复成按 batch 和时间组织的张量。
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        # 如果输入里包含动作，就同步编码动作序列。
        if "action" in info:
            # 动作嵌入将作为预测器的条件输入保存到字典中。
            info["act_emb"] = self.action_encoder(info["action"])

        # 返回带有嵌入字段的 info 字典。
        return info

    # 作用：根据历史观测嵌入和动作条件预测未来观测嵌入。
    def predict(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """
        # 先用自回归预测器在隐藏空间里生成未来表征。
        preds = self.predictor(emb, act_emb)
        # 将时序张量拍平成二维，便于预测投影头逐向量处理。
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        # 再恢复成按 batch 和时间组织的三维张量。
        preds = rearrange(preds, "(b t) d -> b t d", b=emb.size(0))
        # 返回预测后的未来嵌入序列。
        return preds

    ####################
    ## Inference only ##
    ####################

    # 作用：给定初始状态和候选动作序列，按自回归方式展开未来表征轨迹。
    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, T, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon
        """

        # 要做 rollout，输入里必须至少包含像素观测。
        assert "pixels" in info, "pixels not in info_dict"
        # 从像素张量中读出已有的历史长度 H。
        H = info["pixels"].size(2)
        # 读取 batch、大量候选样本数和动作规划总长度。
        B, S, T = action_sequence.shape[:3]
        # 将动作序列拆成初始历史动作和未来待展开动作两段。
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        # 把初始历史动作写回 info，供初始编码使用。
        info["action"] = act_0
        # 计算需要继续向前 rollout 的步数。
        n_steps = T - H

        # 从 info 中取出每个候选共享的初始观测，只保留第 0 个 sample 分支。
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        # 对初始观测执行一次编码，得到初始嵌入状态。
        _init = self.encode(_init)
        # 把初始嵌入沿 sample 维复制给每条动作候选轨迹。
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
        # 对初始状态做 detach+clone，防止后续 rollout 原地修改共享张量。
        _init = {k: detach_clone(v) for k, v in _init.items()}

        # 把 batch 维和 sample 维合并，方便并行计算所有候选轨迹。
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        # 对历史动作做同样的维度拍平。
        act = rearrange(act_0, "b s ... -> (b s) ...")
        # 对未来动作也做同样的维度拍平。
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        # 保存历史窗口大小，只保留最近 history_size 步作为预测上下文。
        HS = history_size
        # 自回归地逐步向前展开未来轨迹。
        for t in range(n_steps):
            # 对当前累计动作序列重新编码。
            act_emb = self.action_encoder(act)
            # 截取最近 HS 步观测嵌入作为上下文。
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            # 截取最近 HS 步动作嵌入作为条件。
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            # 预测下一个时间步的表征，并只取最后一步。
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            # 把新预测的表征拼到当前轨迹末尾。
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            # 取出当前时刻对应的真实候选动作。
            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            # 将该动作接到累计动作序列后面。
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # rollout 结束后再额外预测一步，使最终轨迹长度和目标比较逻辑对齐。
        act_emb = self.action_encoder(act)  # (BS, T, A_emb)
        # 继续截取最近 HS 步的观测嵌入。
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        # 继续截取最近 HS 步的动作嵌入。
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        # 再预测最后一个状态嵌入。
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
        # 把最后一步表征拼接回轨迹末尾。
        emb = torch.cat([emb, pred_emb], dim=1)

        # 把拍平过的 (B*S) 维恢复成 (B, S) 两个维度。
        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        # 将预测得到的整段轨迹保存回 info 字典。
        info["predicted_emb"] = pred_rollout

        # 返回带有 rollout 结果的 info 字典。
        return info

    # 作用：比较预测轨迹和目标轨迹，计算每条动作候选的代价。
    def criterion(self, info_dict: dict):
        """Compute the cost between predicted embeddings and goal embeddings."""
        # 读取预测得到的未来嵌入轨迹。
        pred_emb = info_dict["predicted_emb"]  # (B,S, T-1, dim)
        # 读取目标嵌入轨迹。
        goal_emb = info_dict["goal_emb"]  # (B, S, T, dim)

        # 只取目标轨迹的最后一步，并扩展到与预测轨迹相同的形状。
        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

        # 计算预测末步与目标末步之间的逐元素 MSE，不立即做均值约简。
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))  # (B, S)

        # 返回每个 batch、每条候选动作对应的总代价。
        return cost

    # 作用：对一批动作候选执行编码、rollout 和代价计算，供规划器搜索使用。
    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """ Compute the cost of action candidates given an info dict with goal and initial state."""

        # 规划代价计算要求输入中必须包含目标观测。
        assert "goal" in info_dict, "goal not in info_dict"

        # 取出模型当前所在设备，后续把所有张量搬到同一设备上。
        device = next(self.parameters()).device
        # 遍历输入字典中的所有键。
        for k in list(info_dict.keys()):
            # 如果当前值是张量，就移动到模型所在设备。
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        # 从输入字典中抽取每个样本第 0 个候选对应的目标/观测张量。
        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        # 将 goal 图像放到 pixels 键下，以复用 encode 的图像编码逻辑。
        goal["pixels"] = goal["goal"]

        # 把所有 goal_ 前缀字段还原成 encode 所需的普通字段名。
        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)

        # 目标编码时不需要动作，因此移除 action 键。
        goal.pop("action")
        # 对目标状态执行编码，得到目标嵌入。
        goal = self.encode(goal)

        # 把目标嵌入写回输入字典，供 criterion 读取。
        info_dict["goal_emb"] = goal["emb"]
        # 对所有动作候选执行 rollout，得到预测轨迹嵌入。
        info_dict = self.rollout(info_dict, action_candidates)

        # 根据预测轨迹和目标嵌入计算代价。
        cost = self.criterion(info_dict)
        
        # 返回每条动作候选的代价值。
        return cost
