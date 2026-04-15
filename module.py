import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange


# 作用：对输入特征执行 AdaLN-zero 风格的 shift/scale 调制。
def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
    # 先把输入按 (1 + scale) 做缩放，再叠加 shift 偏置，得到调制后的特征。
    return x * (1 + scale) + shift


class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (single-GPU!)"""

    # 作用：初始化 SIGReg 所需的投影数量、高斯窗口采样点和积分权重。
    def __init__(self, knots=17, num_proj=1024):
        # 调用父类构造函数，完成 Module 初始化。
        super().__init__()
        # 保存随机投影条数，决定统计量估计的精度。
        self.num_proj = num_proj
        # 在 [0, 3] 区间上均匀采样若干节点，作为 Epps-Pulley 统计量的积分离散点。
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        # 计算相邻节点间隔，用于后续梯形积分。
        dt = 3 / (knots - 1)
        # 先为每个节点分配默认的梯形积分权重。
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        # 将首尾节点权重减半，符合梯形积分规则。
        weights[[0, -1]] = dt
        # 根据标准高斯密度构造窗口函数。
        window = torch.exp(-t.square() / 2.0)
        # 注册采样节点为 buffer，保证移动设备时自动同步。
        self.register_buffer("t", t)
        # 注册目标高斯特征函数值。
        self.register_buffer("phi", window)
        # 注册积分权重与窗口函数乘积。
        self.register_buffer("weights", weights * window)

    # 作用：计算表征在随机投影下与各向同性高斯分布的偏离程度。
    def forward(self, proj):
        """
        proj: (T, B, D)
        """
        # 按当前特征维度随机采样若干投影方向。
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        # 把每个投影方向归一化成单位向量，避免尺度影响统计量。
        A = A.div_(A.norm(p=2, dim=0))
        # 将高维表征投到每个随机方向上，并与离散采样点相乘。
        x_t = (proj @ A).unsqueeze(-1) * self.t
        # 计算 Epps-Pulley 统计量中的余弦项和正弦项误差。
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        # 对误差按积分权重求和，并乘上 batch 维度进行尺度校正。
        statistic = (err @ self.weights) * proj.size(-2)
        # 对时间维和投影维求平均，返回最终正则值。
        return statistic.mean() # average over projections and time
    

class FeedForward(nn.Module):
    """FeedForward network used in Transformers"""

    # 作用：初始化 Transformer 中使用的前馈网络子层。
    def __init__(self, dim, hidden_dim, dropout=0.0):
        # 调用父类构造函数初始化 Module。
        super().__init__()
        # 依次堆叠层归一化、线性层、激活和 dropout。
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    # 作用：执行前馈网络前向传播。
    def forward(self, x):
        # 直接把输入送入顺序网络并返回输出。
        return self.net(x)


class Attention(nn.Module):
    """Scaled dot-product attention with causal masking"""

    # 作用：初始化带可选因果掩码的多头注意力层。
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        # 调用父类构造函数初始化 Module。
        super().__init__()
        # 计算所有注意力头拼接后的总维度。
        inner_dim = dim_head * heads
        # 只有在输出维度不天然匹配时才需要额外输出投影层。
        project_out = not (heads == 1 and dim_head == dim)
        # 记录头数，供 forward 中重排张量使用。
        self.heads = heads
        # 记录缩放因子，虽然最终用的是 PyTorch 内置实现，但保留该属性便于理解。
        self.scale = dim_head**-0.5
        # 记录 dropout 概率，训练时会传给 scaled_dot_product_attention。
        self.dropout = dropout
        # 进入注意力前先做层归一化。
        self.norm = nn.LayerNorm(dim)
        # 定义 softmax 层，虽未直接调用，但保留语义上的完整性。
        self.attend = nn.Softmax(dim=-1)
        # 一次线性投影同时生成 q、k、v。
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        # 根据是否需要维度对齐，决定使用线性投影还是恒等映射作为输出层。
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    # 作用：计算输入序列的多头自注意力结果。
    def forward(self, x, causal=True):
        """
        x : (B, T, D)
        """
        # 先对输入做层归一化，稳定注意力计算。
        x = self.norm(x)
        # 训练阶段启用 dropout，评估阶段则关闭。
        drop = self.dropout if self.training else 0.0
        # 一次线性映射后沿最后一维切成 q、k、v 三个张量。
        qkv = self.to_qkv(x).chunk(3, dim=-1)  # q, k, v: (B, heads, T, dim_head)
        # 把每个张量重排成多头注意力要求的形状。
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        # 调用 PyTorch 原生缩放点积注意力实现，并根据参数决定是否使用因果掩码。
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        # 将多头结果重新拼回 (B, T, D) 的形状。
        out = rearrange(out, "b h t d -> b t (h d)")
        # 经过可选输出投影后返回。
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning"""

    # 作用：初始化带条件调制的 Transformer Block。
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        # 调用父类构造函数初始化 Module。
        super().__init__()

        # 创建注意力子层。
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        # 创建前馈子层。
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        # 创建不带可学习仿射参数的第一层归一化。
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        # 创建不带可学习仿射参数的第二层归一化。
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        # 条件网络一次输出六组参数，分别控制两个残差分支的 shift、scale 和 gate。
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )

        # 按 AdaLN-zero 论文做法，将最后一层权重初始化为 0。
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        # 同时将最后一层偏置初始化为 0，使初始行为接近恒等映射。
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    # 作用：在条件向量 c 的调制下执行注意力与前馈更新。
    def forward(self, x, c):
        # 从条件向量中拆出两条残差分支各自的 shift、scale 和门控系数。
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        # 对注意力分支的输入先做归一化和调制，再乘以门控系数加入残差。
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        # 对前馈分支执行同样的调制与门控，再加入残差。
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        # 返回更新后的序列特征。
        return x


class Block(nn.Module):
    """Standard Transformer block"""

    # 作用：初始化标准的 Transformer Block。
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        # 调用父类构造函数初始化 Module。
        super().__init__()

        # 创建注意力子层。
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        # 创建前馈子层。
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        # 创建第一层归一化。
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        # 创建第二层归一化。
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    # 作用：执行标准 Transformer Block 的残差更新。
    def forward(self, x):
        # 先经过归一化和注意力，再与输入做残差相加。
        x = x + self.attn(self.norm1(x))
        # 再经过归一化和前馈网络，并再次做残差相加。
        x = x + self.mlp(self.norm2(x))
        # 返回更新后的特征。
        return x


class Transformer(nn.Module):
    """Standard Transformer with support for AdaLN-zero blocks"""

    # 作用：初始化可插拔 Block 类型的 Transformer 主体。
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        block_class=Block,
    ):
        # 调用父类构造函数初始化 Module。
        super().__init__()
        # 定义最终输出前的层归一化。
        self.norm = nn.LayerNorm(hidden_dim)
        # 用 ModuleList 存储所有 Block。
        self.layers = nn.ModuleList([])

        # 如果输入维度和隐藏维度不同，则先做线性投影对齐。
        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        # 条件向量同样在需要时投影到隐藏维度。
        self.cond_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        # 如果输出维度和隐藏维度不同，则最后再做一次输出投影。
        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )

        # 按 depth 重复堆叠指定类型的 Block。
        for _ in range(depth):
            self.layers.append(
                block_class(hidden_dim, heads, dim_head, mlp_dim, dropout)
            )

    # 作用：执行整个 Transformer 的前向传播，兼容条件与非条件两种 Block。
    def forward(self, x, c=None):

        # 先把输入映射到 Transformer 隐藏维度。
        if hasattr(self, "input_proj"):
            x = self.input_proj(x)

        # 如果存在条件输入，就把条件也投影到隐藏维度。
        if c is not None and hasattr(self, "cond_proj"):
            c = self.cond_proj(c)

        # 逐层执行 Block；标准 Block 只接收 x，条件 Block 还会额外接收 c。
        for block in self.layers:
            x = block(x) if isinstance(block, Block) else block(x, c)
        # 在所有层之后做一次归一化。
        x = self.norm(x)

        # 最后把隐藏特征映射到目标输出维度。
        if hasattr(self, "output_proj"):
            x = self.output_proj(x)
        # 返回最终序列输出。
        return x


class Embedder(nn.Module):
    # 作用：初始化一个把时序向量特征映射到嵌入空间的小型编码器。
    def __init__(
        self,
        input_dim=10,
        smoothed_dim=10,
        emb_dim=10,
        mlp_scale=4,
    ):
        # 调用父类构造函数初始化 Module。
        super().__init__()
        # 使用 1x1 Conv1d 在通道维上做线性混合，起到平滑和通道重组的作用。
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        # 使用两层 MLP 把平滑后的特征映射到目标嵌入维度。
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    # 作用：把形状为 (B, T, D) 的时序输入编码成嵌入序列。
    def forward(self, x):
        """
        x: (B, T, D)
        """
        # 先转成 float，避免后续线性层和卷积层因输入类型不一致报错。
        x = x.float()
        # 把输入从 (B, T, D) 重排成 Conv1d 需要的 (B, D, T)。
        x = x.permute(0, 2, 1)
        # 通过 1x1 卷积在特征维上混合信息。
        x = self.patch_embed(x)
        # 再把张量转回 (B, T, D') 形式，供 MLP 逐时间步处理。
        x = x.permute(0, 2, 1)
        # 使用 MLP 生成最终嵌入。
        x = self.embed(x)
        # 返回嵌入后的时序特征。
        return x


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    # 作用：初始化一个可选带归一化层的两层感知机。
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        # 调用父类构造函数初始化 Module。
        super().__init__()
        # 如果提供了归一化层类型，就先实例化到 hidden_dim 上；否则使用恒等映射。
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        # 构造线性层、归一化、激活和输出层的顺序网络。
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    # 作用：执行 MLP 的前向传播。
    def forward(self, x):
        """
        x: (B*T, D)
        """
        # 直接返回顺序网络的输出。
        return self.net(x)


class ARPredictor(nn.Module):
    """Autoregressive predictor for next-step embedding prediction."""

    # 作用：初始化基于条件 Transformer 的自回归表征预测器。
    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        # 调用父类构造函数初始化 Module。
        super().__init__()
        # 为历史窗口位置创建可学习的位置编码。
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        # 在输入进入 Transformer 前做可选 dropout。
        self.dropout = nn.Dropout(emb_dropout)
        # 使用 ConditionalBlock 作为基本单元构造 Transformer 主体。
        self.transformer = Transformer(
            input_dim,
            hidden_dim,
            output_dim or input_dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            block_class=ConditionalBlock,
        )

    # 作用：根据历史表征和动作条件预测下一时刻的表征序列。
    def forward(self, x, c):
        """
        x: (B, T, d)
        c: (B, T, act_dim)
        """
        # 取出当前序列长度，避免位置编码超出有效上下文窗口。
        T = x.size(1)
        # 把对应长度的位置编码加到输入表征上。
        x = x + self.pos_embedding[:, :T]
        # 对加入位置编码后的特征做 dropout。
        x = self.dropout(x)
        # 把特征和动作条件一起送入条件 Transformer。
        x = self.transformer(x, c)
        # 返回预测后的序列表征。
        return x
