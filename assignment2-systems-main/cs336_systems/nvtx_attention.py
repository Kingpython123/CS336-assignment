"""NVTX-annotated attention, for the nsys_profile problem (handout §2.1.4).

原始的 scaled_dot_product_attention 在 profile 里会被打散成一堆匿名 kernel。
这里把 QK^T / softmax / PV 三段各套一个 NVTX range，就能在 Nsight 的
"CUDA GPU Kernel Summary" 里按 range 过滤，回答"softmax 和 matmul 各占多少"。
"""

from __future__ import annotations

import math

import torch
import torch.cuda.nvtx as nvtx
from einops import einsum
from jaxtyping import Bool, Float
from torch import Tensor

from cs336_basics.nn_utils import softmax


@nvtx.range("scaled dot product attention")
def annotated_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    d_k = K.shape[-1]

    with nvtx.range("computing attention scores"):
        attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)
        if mask is not None:
            attention_scores = torch.where(mask, attention_scores, float("-inf"))

    with nvtx.range("computing softmax"):
        attention_weights = softmax(attention_scores, dim=-1)

    with nvtx.range("final matmul"):
        return einsum(attention_weights, V, "... query key, ... key d_v -> ... query d_v")


def patch_attention_with_nvtx() -> None:
    """把 cs336_basics 里的 attention 换成带标注的版本。

    注意必须替换 *模块属性*：CausalMultiHeadSelfAttention.forward 是按
    `scaled_dot_product_attention(...)` 这个全局名字查找的，所以改模块属性生效。
    """
    import cs336_basics.model

    cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention
