"""Transformer 语言模型的各个组件, 从零实现(最简写法版本)。

只使用 nn.Parameter / nn.Module / nn.ModuleList / nn.init,
不使用 torch.nn 里现成的 Linear、Embedding、LayerNorm、MultiheadAttention。

刻意只用最基础的张量操作: @ 矩阵乘法、transpose、reshape、切片,
不使用 einsum / einops, 方便逐行对照公式理解。

整体结构:
    token_ids (batch, seq)
      -> Embedding                     (batch, seq, d_model)
      -> TransformerBlock × num_layers (batch, seq, d_model)
      -> RMSNorm
      -> Linear(lm_head)               (batch, seq, vocab_size)

模块命名严格对齐测试里的 state dict key:
    token_embeddings.weight
    layers.{i}.attn.{q,k,v,output}_proj.weight
    layers.{i}.ln1.weight
    layers.{i}.ffn.{w1,w2,w3}.weight
    layers.{i}.ln2.weight
    ln_final.weight
    lm_head.weight
"""

import math

import torch
import torch.nn as nn


class Linear(nn.Module):

    def __init__(self, d_in, d_out, device=None, dtype=None):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.weight = nn.Parameter(torch.empty(d_out, d_in, device=device, dtype=dtype))

        # 初始化: 均值 0, 标准差 sqrt(2/(d_in+d_out)), 截断在 ±3σ。
        std = math.sqrt(2.0 / (d_in + d_out))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x):

        return x @ self.weight.transpose(0, 1)


class Embedding(nn.Module):
    """词嵌入: 用 token id 去权重矩阵里查对应的那一行。"""

    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids):
        # token_ids: (...) 里每个值是一个 id -> 取出对应的行 -> (..., embedding_dim)
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """RMSNorm: x / sqrt(mean(x^2) + eps) * weight

    和 LayerNorm 的区别: 不减均值, 只按均方根缩放, 也没有 bias。
    """

    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x):
        # 用 float32 计算, 避免低精度下平方求和溢出, 算完再转回原来的 dtype。
        in_dtype = x.dtype
        x = x.to(torch.float32)

        # 在最后一维(特征维)上求平方的平均值
        mean_square = (x * x).mean(dim=-1, keepdim=True)

        # rsqrt(v) 就是 1/sqrt(v)
        normalized = x * torch.rsqrt(mean_square + self.eps)

        return (normalized * self.weight).to(in_dtype)


def silu(x):
    """SiLU (也叫 Swish): x * sigmoid(x)"""
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    """前馈网络: FFN(x) = W2( SiLU(W1 x) * (W3 x) )

    比传统 FFN(两个矩阵 + ReLU)多了一路 W3 做"门控", 两路逐元素相乘。
    """

    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x):
        gate = silu(self.w1(x))  # 主路, 过激活函数
        value = self.w3(x)  # 门控路, 不过激活函数
        return self.w2(gate * value)


def softmax(x, dim):
    """数值稳定的 softmax: 先减去最大值再取 exp, 防止 exp 溢出。

    减最大值不改变结果(分子分母同时除以同一个数), 但能让 exp 的输入都 <= 0。
    """
    max_value = x.max(dim=dim, keepdim=True).values
    exp_values = torch.exp(x - max_value)
    return exp_values / exp_values.sum(dim=dim, keepdim=True)


class RotaryPositionalEmbedding(nn.Module):
    """RoPE: 旋转位置编码。

    把向量最后一维相邻的两个数看成平面上的一个点 (a, b),
    在位置 i 处把它旋转一个角度, 旋转后 Q 和 K 的内积只跟"位置差"有关。

    第 k 对(k = 0, 1, ..., d_k/2 - 1)在位置 i 的旋转角是:
        angle = i / theta^(2k/d_k)

    没有可学习参数, cos/sin 提前算好存成 buffer。
    """

    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        half = d_k // 2

        # 每一对维度对应的频率: theta^(-2k/d_k)
        k = torch.arange(half, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (2.0 * k / d_k))  # (half,)

        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)  # (max_seq_len,)

        # 外积: 每个位置 × 每个频率 -> 角度表 (max_seq_len, half)
        # positions 变成列向量 (max_seq_len, 1), inv_freq 变成行向量 (1, half), 相乘自动广播。
        angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)

        # persistent=False: 这些是算出来的常量, 不需要存进 checkpoint。
        self.register_buffer("cos_cached", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cached", torch.sin(angles), persistent=False)

    def forward(self, x, token_positions):
        # x: (..., seq_len, d_k), token_positions: (..., seq_len)
        # 用位置去查表, 得到 (..., seq_len, d_k/2)
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]

        # 把最后一维按"偶数下标 / 奇数下标"拆成两半, 各是一对里的第一个和第二个数。
        x_even = x[..., 0::2]  # 下标 0, 2, 4, ...
        x_odd = x[..., 1::2]  # 下标 1, 3, 5, ...

        # 二维旋转公式
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos

        # 交错拼回去: 先堆成 (..., d_k/2, 2), 再把最后两维合并成 d_k。
        stacked = torch.stack([out_even, out_odd], dim=-1)
        return stacked.flatten(start_dim=-2)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """缩放点积注意力: softmax(Q K^T / sqrt(d_k)) V

    Q: (..., queries, d_k)
    K: (..., keys,    d_k)
    V: (..., keys,    d_v)
    mask: (..., queries, keys), True 表示"允许注意", False 表示屏蔽。
    """
    d_k = Q.shape[-1]

    # K 的最后两维转置: (..., keys, d_k) -> (..., d_k, keys)
    # 相乘得到 (..., queries, keys), 即每个 query 对每个 key 的相似度分数。
    scores = Q @ K.transpose(-2, -1)

    # 除以 sqrt(d_k): 维度越大内积越大, 不缩放会让 softmax 过饱和、梯度消失。
    scores = scores / math.sqrt(d_k)

    if mask is not None:
        # 被屏蔽的位置填 -inf, exp(-inf) = 0, softmax 后权重严格为 0。
        scores = scores.masked_fill(~mask, float("-inf"))

    weights = softmax(scores, dim=-1)

    # (..., queries, keys) @ (..., keys, d_v) -> (..., queries, d_v)
    return weights @ V


class MultiHeadSelfAttention(nn.Module):
    """因果多头自注意力。

    Q/K/V 各用一次完整的矩阵乘法算出所有 head 的投影, 再切分成多个 head
    (数学上等价于每个 head 各做一次小投影, 但一次大矩阵乘在 GPU 上快得多)。

    rope 可选; 传入时只作用在 Q 和 K 上, 不作用于 V。
    """

    def __init__(self, d_model, num_heads, rope=None, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.rope = rope

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def _split_heads(self, x):
        """(..., seq, d_model) -> (..., head, seq, d_head)"""
        # 先把最后一维 d_model 拆成 (head, d_head)
        new_shape = x.shape[:-1] + (self.num_heads, self.d_head)
        x = x.reshape(new_shape)  # (..., seq, head, d_head)

        # 再把 head 维换到 seq 前面, 这样每个 head 各自是一个独立的 (seq, d_head) 矩阵
        return x.transpose(-3, -2)  # (..., head, seq, d_head)

    def _merge_heads(self, x):
        """(..., head, seq, d_head) -> (..., seq, d_model)"""
        x = x.transpose(-3, -2)  # (..., seq, head, d_head)
        new_shape = x.shape[:-2] + (self.d_model,)
        return x.contiguous().reshape(new_shape)

    def forward(self, x, token_positions=None):
        # x: (..., seq_len, d_model)
        seq_len = x.shape[-2]

        Q = self._split_heads(self.q_proj(x))
        K = self._split_heads(self.k_proj(x))
        V = self._split_heads(self.v_proj(x))

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        # 因果 mask: 下三角为 True, 表示位置 i 只能看到 j <= i, 看不到未来。
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))

        attn = scaled_dot_product_attention(Q, K, V, mask=causal_mask)

        return self.output_proj(self._merge_heads(attn))


class TransformerBlock(nn.Module):
    """pre-norm 结构的 Transformer 层:

        x = x + attn(ln1(x))     <- 唯一让不同位置交换信息的地方
        x = x + ffn(ln2(x))      <- 只在每个位置内部做变换

    归一化放在子层之前(pre-norm), 残差连接是一条干净的通路, 深层也能稳定训练。
    """

    def __init__(self, d_model, num_heads, d_ff, rope=None, device=None, dtype=None):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope=rope, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x, token_positions=None):
        x = x + self.attn(self.ln1(x), token_positions)
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    """完整的 Transformer 语言模型(decoder-only)。

    输出是每个位置上"下一个 token 是谁"的未归一化分数(logits)。
    """

    def __init__(
        self,
        vocab_size,
        context_length,
        d_model,
        num_layers,
        num_heads,
        d_ff,
        rope_theta,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length

        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)

        # 所有层共享同一个 RoPE 模块(里面只有预计算的常量, 没有可学习参数)。
        d_head = d_model // num_heads
        rope = RotaryPositionalEmbedding(rope_theta, d_head, context_length, device=device)

        blocks = []
        for _ in range(num_layers):
            blocks.append(TransformerBlock(d_model, num_heads, d_ff, rope=rope, device=device, dtype=dtype))
        self.layers = nn.ModuleList(blocks)

        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids):
        # token_ids: (batch, seq_len) -> logits: (batch, seq_len, vocab_size)
        seq_len = token_ids.shape[-1]
        token_positions = torch.arange(seq_len, device=token_ids.device)

        x = self.token_embeddings(token_ids)

        for layer in self.layers:
            x = layer(x, token_positions)

        x = self.ln_final(x)
        return self.lm_head(x)
