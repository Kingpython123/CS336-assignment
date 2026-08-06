"""FlashAttention-2 (handout §4.2.2, problems flash_forward / flash_backward).

这个模块里有三层东西，从易到难：

1. `_flash_forward_pytorch`  —— 纯 PyTorch 的分块前向，照抄讲义 Algorithm 1。
   它比普通 attention 慢得多（Python 层双重循环），存在的意义是当 Triton kernel
   算错时，可以逐个 tile 对比中间量来定位问题。

2. `_flash_backward_math`    —— 反向的数学部分。FA2 的关键是：有了前向存下来的
   logsumexp L，反向可以从 Q/K/V/L 重算出 P，完全不需要 softmax，也不需要在前向
   把 (seq_len × seq_len) 的 P 写回 HBM。所以反向可以写成一个"平凡"的 kernel，
   讲义允许直接用 PyTorch + torch.compile。

3. `flash_fwd_kernel`        —— 真正的 Triton 融合 kernel，一个 program 负责一个
   (query tile, batch) 组合，内部只有一层循环扫 key tile。

核心记忆点：online softmax。softmax 需要整行求和，而分块计算时只能看到一段 key。
FA2 的做法是维护逐行的 running max m 和 running sum l，每来一个新的 key tile 就把
之前累积的 O 和 l 按 exp(m_old - m_new) 缩放一次，从而在数值稳定的前提下增量完成
softmax 归约。最后一次性除以 l 得到真正的输出。
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

# 讲义 §4.2.2(c)：被 mask 掉的位置不是减 inf，而是"加上 -1e6"。
# 用有限大的负数而不是 -inf，是为了让整块被 mask 的 tile 里 rowmax 仍然是有限值，
# 否则 exp(-inf - (-inf)) = exp(nan) 会污染结果。反向重算 P 时必须用同一个常数。
NEG_MASK_VALUE = -1e6
# @triton.jit 的函数体里不能引用普通 Python 全局变量，必须显式包成 constexpr。
_NEG_MASK = tl.constexpr(NEG_MASK_VALUE)

# 默认 tile 大小。讲义要求至少 16×16；32 在 6GB 的 sm_86 上比较保险
# （Q/K/V/S/acc 加起来的 shared memory 占用不会爆）。后面 benchmark 时可以调。
DEFAULT_Q_TILE_SIZE = 32
DEFAULT_K_TILE_SIZE = 32


def _causal_bias(
    q_start: int,
    q_len: int,
    k_start: int,
    k_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """构造一个 (q_len, k_len) 的加性 mask：可见位置 0，不可见位置 NEG_MASK_VALUE。

    注意索引要用 *全局* 位置（q_start / k_start 偏移），因为因果关系是按整条序列
    的绝对位置定义的，而不是按 tile 内的相对位置。
    """
    q_idx = torch.arange(q_start, q_start + q_len, device=device)[:, None]
    k_idx = torch.arange(k_start, k_start + k_len, device=device)[None, :]
    return torch.where(q_idx >= k_idx, 0.0, NEG_MASK_VALUE).to(dtype)


def _flash_forward_pytorch(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    is_causal: bool = False,
    q_tile_size: int = DEFAULT_Q_TILE_SIZE,
    k_tile_size: int = DEFAULT_K_TILE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Algorithm 1 的直译版。Q: (B, Nq, D)，K/V: (B, Nk, D)。

    返回 (O, L)，其中 L 是 logsumexp，形状 (B, Nq)，dtype 固定 float32
    —— 它是给反向用的"活化检查点"，精度不能省。
    """
    B, n_queries, d = Q.shape
    n_keys = K.shape[1]
    scale = 1.0 / math.sqrt(d)

    O = torch.empty_like(Q)
    L = torch.empty((B, n_queries), device=Q.device, dtype=torch.float32)

    for q_start in range(0, n_queries, q_tile_size):
        q_end = min(q_start + q_tile_size, n_queries)
        Qi = Q[:, q_start:q_end].to(torch.float32)  # (B, Bq, D)
        bq = q_end - q_start

        # 三个 running 状态：输出累加器 O、softmax 分母代理 l、逐行最大值 m。
        # 全部用 fp32，理由同上（讲义在 Triton 部分也明确要求 on-chip buffer 用 fp32）。
        acc = torch.zeros((B, bq, d), device=Q.device, dtype=torch.float32)
        li = torch.zeros((B, bq), device=Q.device, dtype=torch.float32)
        mi = torch.full((B, bq), -float("inf"), device=Q.device, dtype=torch.float32)

        for k_start in range(0, n_keys, k_tile_size):
            k_end = min(k_start + k_tile_size, n_keys)
            Kj = K[:, k_start:k_end].to(torch.float32)
            Vj = V[:, k_start:k_end].to(torch.float32)

            # 第 9 行：S_i^(j) = Q_i (K^(j))^T / sqrt(d)
            S = (Qi @ Kj.transpose(-1, -2)) * scale
            if is_causal:
                S = S + _causal_bias(q_start, bq, k_start, k_end - k_start, Q.device, S.dtype)

            # 第 10-13 行：online softmax 的四步更新
            m_new = torch.maximum(mi, S.amax(dim=-1))  # 新的 running max
            P = torch.exp(S - m_new[..., None])  # 未归一化的 softmax 分子
            alpha = torch.exp(mi - m_new)  # 旧状态需要乘的修正因子
            li = alpha * li + P.sum(dim=-1)
            acc = alpha[..., None] * acc + P @ Vj
            mi = m_new
            # 第一轮 mi = -inf，alpha = exp(-inf) = 0，正好把空的 acc/li 清掉，
            # 不需要给 j=0 写特例分支。

        # 第 15-16 行：扫完所有 key tile 才做最终归一化，并把 (m, l) 合成 logsumexp
        O[:, q_start:q_end] = (acc / li[..., None]).to(Q.dtype)
        L[:, q_start:q_end] = mi + torch.log(li)

    return O, L


def _flash_backward_math(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    O: torch.Tensor,
    L: torch.Tensor,
    dO: torch.Tensor,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """讲义式 (13)-(19)。前向只存了 Q/K/V/O/L，这里把 P 重算出来。

    两个关键点：
    - P = exp(S - L)：L 就是 logsumexp，所以这一步同时完成了"减最大值"和"除分母",
      不再需要 softmax kernel。
    - D = rowsum(O ∘ dO) 等于 rowsum(P ∘ dP)，于是 dS = P ∘ (dP - D) 不需要
      物化 (seq, seq) 的中间 Jacobian。
    """
    d = Q.shape[-1]
    scale = 1.0 / math.sqrt(d)

    S = (Q @ K.transpose(-1, -2)) * scale  # 式 (13)
    if is_causal:
        S = S + _causal_bias(0, Q.shape[-2], 0, K.shape[-2], Q.device, S.dtype)

    P = torch.exp(S - L.to(S.dtype)[..., None])  # 式 (14)

    dV = P.transpose(-1, -2) @ dO  # 式 (15)
    dP = dO @ V.transpose(-1, -2)  # 式 (16)
    D = (O * dO).sum(dim=-1, keepdim=True)  # rowsum(O ∘ dO)
    dS = P * (dP - D)  # 式 (17)
    dQ = (dS @ K) * scale  # 式 (18)
    dK = (dS.transpose(-1, -2) @ Q) * scale  # 式 (19)
    return dQ, dK, dV


# 讲义要求反向用 torch.compile 融合。但本机 Windows 没有 MSVC，CPU inductor 会因为
# 找不到 cl.exe 直接报错，而 test_flash_backward_pytorch 恰好跑在 CPU 上。
# 所以按设备分流：CUDA 用编译版（走 Triton codegen），CPU 用 eager。
_compiled_flash_backward = torch.compile(_flash_backward_math)


def _flash_backward(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    O: torch.Tensor,
    L: torch.Tensor,
    dO: torch.Tensor,
    is_causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    impl = _compiled_flash_backward if Q.is_cuda else _flash_backward_math
    return impl(Q, K, V, O, L, dO.contiguous(), is_causal)


class _FlashAttentionBase(torch.autograd.Function):
    """两个实现共用的反向。前向由子类提供 `_forward_impl`。"""

    @staticmethod
    def _forward_impl(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal: bool) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @classmethod
    def forward(cls, ctx, Q, K, V, is_causal=False):  # type: ignore[override]
        if Q.ndim != 3 or K.ndim != 3 or V.ndim != 3:
            raise ValueError(f"expected 3D (batch, seq, d) tensors, got {Q.shape=}, {K.shape=}, {V.shape=}")
        Q, K, V = Q.contiguous(), K.contiguous(), V.contiguous()

        O, L = cls._forward_impl(Q, K, V, is_causal)

        # 前向只把这 5 个张量存进 HBM。注意 *没有* 存 (seq, seq) 的 P —— 这正是
        # FlashAttention 省内存的地方。测试也依赖这一点：saved_tensors 里必须恰好
        # 有一个形状为 (batch, n_queries) 的张量，也就是 L。
        ctx.save_for_backward(Q, K, V, O, L)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, dO):  # type: ignore[override]
        Q, K, V, O, L = ctx.saved_tensors
        dQ, dK, dV = _flash_backward(Q, K, V, O, L, dO, ctx.is_causal)
        return dQ, dK, dV, None  # 第 4 个 None 对应 is_causal，它不需要梯度


class FlashAttentionPyTorch(_FlashAttentionBase):
    """flash_forward (a)：纯 PyTorch 的分块实现，用来给 Triton 版本当对照。"""

    @staticmethod
    def _forward_impl(Q, K, V, is_causal):
        return _flash_forward_pytorch(Q, K, V, is_causal)


# --------------------------------------------------------------------------------------
# Triton 实现（flash_forward (b) 和 (c)）
# --------------------------------------------------------------------------------------


@triton.jit
def flash_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    L_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_QUERIES,
    N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
    PAD_KEYS: tl.constexpr,
):
    """一个 program 负责 (一个 query tile, 一个 batch 元素)。launch grid = (Tq, B)。

    整个 Algorithm 1 的外层 for i 循环被 launch grid 展开成并行的 program，
    kernel 内部只剩下扫 key tile 的那一层循环 —— 这就是"融合"：Q 只从 HBM 读一次，
    S 和 P 全程只存在于 on-chip 寄存器/SRAM 里，永远不写回 HBM。
    """
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # 每个张量的指针先按 batch 偏移，之后的 block pointer 就只需要处理 2D 的
    # (序列, 特征) 平面。block pointer 需要知道：起始指针、整体 shape（用于越界检查）、
    # 各维 stride、起始块偏移、块形状、以及内存中从主序到次序的维度顺序。
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    # Q tile 整个循环期间不变，循环外读一次就行（Algorithm 1 第 5 行）。
    Qi = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")

    # 第 6 行：三个 on-chip running 状态，讲义明确要求 fp32。
    acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m = tl.full((Q_TILE_SIZE,), -float("inf"), dtype=tl.float32)

    q_idx = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)

    # causal 时，本 query tile 里最大的 query 下标是 (i+1)*Bq - 1，比它更靠后的
    # key tile 整块都被 mask（exp(-1e6) 在 fp32 下精确下溢为 0），直接不循环。
    # 这不是近似，而是等价变换，并且能让因果注意力少算近一半的 tile。
    k_tiles = tl.cdiv(N_KEYS, K_TILE_SIZE)
    if is_causal:
        k_tiles = min(k_tiles, tl.cdiv((query_tile_index + 1) * Q_TILE_SIZE, K_TILE_SIZE))

    for j in range(k_tiles):
        Kj = tl.load(K_block_ptr, boundary_check=(0,), padding_option="zero")
        Vj = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")

        # 第 9 行。tl.dot 是 tensor core 矩阵乘。
        # input_precision="ieee" 很关键：对 fp32 输入，tl.dot 默认用 tf32（尾数只有
        # 10 位），实测会让输出误差达到 1e-3~1e-2，而 PyTorch 的 fp32 matmul 默认
        # 不开 tf32。不指定 ieee 的话，既有测试偶发失败的风险，也是在拿 tf32 的速度
        # 跟 ieee 的基线比。这个参数对 bf16/fp16 输入无影响。
        S = tl.dot(Qi, tl.trans(Kj), input_precision="ieee") * scale

        k_idx = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
        if PAD_KEYS:
            # N_KEYS 不是 K_TILE_SIZE 整数倍时，尾块被 zero-pad。补零的 key 会算出
            # S=0 这种"看起来合法"的分数，必须显式屏蔽，否则会污染 softmax 分母。
            S = S + tl.where(k_idx < N_KEYS, 0.0, _NEG_MASK)
        if is_causal:
            S = S + tl.where(q_idx[:, None] >= k_idx[None, :], 0.0, _NEG_MASK)

        # 第 10-13 行：online softmax。
        m_new = tl.maximum(m, tl.max(S, axis=1))
        P = tl.exp(S - m_new[:, None])
        alpha = tl.exp(m - m_new)  # 旧状态的缩放因子
        l = alpha * l + tl.sum(P, axis=1)
        # 先把已累加的输出按 alpha 缩放，再用 acc= 参数把这一块的 P@V 累加进去，
        # 这样乘加全程留在 fp32 累加器里，不会来回降精度。
        acc = acc * alpha[:, None]
        acc = tl.dot(P.to(Vj.dtype), Vj, acc=acc, input_precision="ieee")
        m = m_new

        # 第 8 行的"载入下一块"：块指针在循环末尾沿 key 维前进。
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    # 第 15-16 行：循环结束才做归一化，并把 (m, l) 合成 logsumexp。
    acc = acc / l[:, None]
    L_out = m + tl.log(l)

    tl.store(O_block_ptr, acc.to(O_block_ptr.type.element_ty), boundary_check=(0,))
    tl.store(L_block_ptr, L_out, boundary_check=(0,))


def _flash_forward_triton(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    is_causal: bool = False,
    q_tile_size: int = DEFAULT_Q_TILE_SIZE,
    k_tile_size: int = DEFAULT_K_TILE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """启动 flash_fwd_kernel。Q: (B, Nq, D)，K/V: (B, Nk, D)。"""
    if not (Q.is_cuda and K.is_cuda and V.is_cuda):
        raise ValueError("the Triton FlashAttention kernel requires CUDA tensors")

    B, n_queries, d = Q.shape
    n_keys = K.shape[1]
    if d & (d - 1):
        raise ValueError(f"head dim must be a power of two for the block-pointer tiling, got {d}")

    # tl.dot 要求参与运算的块至少 16×16；同时 tile 不必大于序列本身。
    q_tile = max(16, min(q_tile_size, triton.next_power_of_2(n_queries)))
    k_tile = max(16, min(k_tile_size, triton.next_power_of_2(n_keys)))

    O = torch.empty_like(Q)
    L = torch.empty((B, n_queries), device=Q.device, dtype=torch.float32)

    grid = (triton.cdiv(n_queries, q_tile), B)
    flash_fwd_kernel[grid](
        Q,
        K,
        V,
        O,
        L,
        Q.stride(0),
        Q.stride(1),
        Q.stride(2),
        K.stride(0),
        K.stride(1),
        K.stride(2),
        V.stride(0),
        V.stride(1),
        V.stride(2),
        O.stride(0),
        O.stride(1),
        O.stride(2),
        L.stride(0),
        L.stride(1),
        N_QUERIES=n_queries,
        N_KEYS=n_keys,
        scale=1.0 / math.sqrt(d),
        D=d,
        Q_TILE_SIZE=q_tile,
        K_TILE_SIZE=k_tile,
        is_causal=is_causal,
        PAD_KEYS=(n_keys % k_tile != 0),
    )
    return O, L


class FlashAttentionTriton(_FlashAttentionBase):
    """flash_forward (b)/(c)：前向走融合的 Triton kernel，反向仍用 torch.compile。"""

    @staticmethod
    def _forward_impl(Q, K, V, is_causal):
        return _flash_forward_triton(Q, K, V, is_causal)
