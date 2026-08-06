"""Baseline attention implementations for benchmarking (handout §4.1.1, §4.2).

这里的 attention 故意写成"最朴素"的样子：显式物化 (n_queries × n_keys) 的分数矩阵。
它是 FlashAttention 的对照组，也是 pytorch_attention / torch_compile 两题的被测对象。

和 cs336_basics.model.scaled_dot_product_attention 的区别：
- 讲义要求去掉 head 维，只保留 (batch, seq, d)，方便扫参数；
- causal mask 直接按下标比较生成，不从外面传 mask 进来。
"""

from __future__ import annotations

import math

import torch

# 和 flash_attention 保持一致：mask 用有限负数而不是 -inf。
from cs336_systems.flash_attention import NEG_MASK_VALUE


def causal_mask_bias(n_queries: int, n_keys: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """(n_queries, n_keys) 的加性 mask。注意它本身就是 O(seq^2) 的显存开销。

    两个标量先建成目标 dtype，这样 torch.where 直接产出目标 dtype，
    避免先物化一个 fp32 的 seq×seq 中间张量再 cast。
    """
    q_idx = torch.arange(n_queries, device=device)[:, None]
    k_idx = torch.arange(n_keys, device=device)[None, :]
    visible = torch.zeros((), device=device, dtype=dtype)
    masked = torch.full((), NEG_MASK_VALUE, device=device, dtype=dtype)
    return torch.where(q_idx >= k_idx, visible, masked)


def attention_pytorch(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    is_causal: bool = False,
) -> torch.Tensor:
    """S = QK^T/sqrt(d) → softmax → PV。Q: (B, Nq, D)，K/V: (B, Nk, D)。

    峰值显存的大头是 S 和 softmax 的输出 P，两者都是 O(seq^2)，而且 P 还要被
    autograd 存下来给反向用 —— 这正是 FlashAttention 要消掉的部分。
    """
    d = Q.shape[-1]
    S = (Q @ K.transpose(-1, -2)) / math.sqrt(d)
    if is_causal:
        S = S + causal_mask_bias(Q.shape[-2], K.shape[-2], Q.device, S.dtype)
    P = torch.softmax(S, dim=-1)
    return P @ V
