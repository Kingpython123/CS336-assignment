"""教学脚本：验证 handout §3.2.1 强调的真相——checkpoint 并没有把显存"变没"，
只是把它拆成了两笔账：
  1. 检查点本身的存储（多少个 checkpoint 入口，每个入口存多大的输入）
  2. 反向时重算一个 checkpointed 块，瞬间产生的中间量（这笔账不会体现在
     saved_tensors_hooks 的统计里，因为它是"用完立刻释放"的，但会实实在在
     地推高 torch.cuda.max_memory_allocated()）

用同样的 4 层 TransformerBlock，对比三种切法：
  A. 完全不 checkpoint
  B. 每 2 层包一个 checkpoint（粗粒度，2 个检查点）
  C. 每 1 层包一个 checkpoint（细粒度，4 个检查点，即上一步测的方案）

跑法: uv run python scripts/checkpoint_peak_memory_demo.py
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from cs336_basics.model import RotaryEmbedding, TransformerBlock

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "这个演示要看真实显存峰值，必须在 GPU 上跑"

d_model, d_ff, num_heads, context_length, batch_size = 512, 2048, 8, 512, 4
num_blocks = 4

torch.manual_seed(0)


def make_blocks() -> list[torch.nn.Module]:
    torch.manual_seed(0)  # 每次都用同样的初始化，三种方案的计算量完全一致，只有切法不同
    return [
        TransformerBlock(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            positional_encoder=RotaryEmbedding(dim=d_model // num_heads, context_length=context_length, theta=10000.0),
        ).to(device)
        for _ in range(num_blocks)
    ]


def peak_mem_MiB(run_fn) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn((batch_size, context_length, d_model), device=device, requires_grad=True)
    y = run_fn(x)
    y.sum().backward()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1024**2


# ---- A: 完全不 checkpoint ----
blocks_a = make_blocks()


def run_a(x):
    for block in blocks_a:
        x = block(x)
    return x


# ---- B: 每 2 层包一个 checkpoint（2 个检查点，每个检查点内部有 2 层的计算量） ----
blocks_b = make_blocks()


def two_blocks_b(x):
    x = blocks_b[0](x)
    x = blocks_b[1](x)
    return x


def two_blocks_b2(x):
    x = blocks_b[2](x)
    x = blocks_b[3](x)
    return x


def run_b(x):
    x = checkpoint(two_blocks_b, x, use_reentrant=False)
    x = checkpoint(two_blocks_b2, x, use_reentrant=False)
    return x


# ---- C: 每 1 层包一个 checkpoint（4 个检查点，粒度最细） ----
blocks_c = make_blocks()


def run_c(x):
    for block in blocks_c:
        x = checkpoint(block, x, use_reentrant=False)
    return x


print(f"A. 不 checkpoint          峰值显存: {peak_mem_MiB(run_a):8.2f} MiB")
print(f"B. 每 2 层一个 checkpoint  峰值显存: {peak_mem_MiB(run_b):8.2f} MiB")
print(f"C. 每 1 层一个 checkpoint  峰值显存: {peak_mem_MiB(run_c):8.2f} MiB")
