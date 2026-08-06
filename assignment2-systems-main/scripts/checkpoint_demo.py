"""教学脚本：验证 handout §3.2 的说法——4 个 TransformerBlock 堆叠时，
不用 checkpoint 会存下 4 层全部的 residual，用 checkpoint 之后只存
每层的"入口"输入，层内部的中间量在反向时临时重算、用完即扔。

尺寸比讲义里的 xl 配置小很多（本机只有 6GB 显存），但机制和结论完全一样：
用 --sizes 相同的相对比例，能看到同样的"检查点 vs 不检查点"内存差异规律。

跑法: uv run python scripts/checkpoint_demo.py
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from cs336_basics.model import RotaryEmbedding, TransformerBlock

device = "cuda" if torch.cuda.is_available() else "cpu"

# 缩小版配置：结构和 xl 一样是 TransformerBlock 堆叠，只是把 d_model/d_ff
# 缩小到能在 6GB 显存上跑演示。批大小、序列长度也缩小，但相对比例不变。
d_model, d_ff, num_heads, context_length, batch_size = 512, 2048, 8, 512, 4
num_blocks = 4

torch.manual_seed(0)


def make_block() -> torch.nn.Module:
    block = TransformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        positional_encoder=RotaryEmbedding(dim=d_model // num_heads, context_length=context_length, theta=10000.0),
    ).to(device)
    return block


# ---- 统计当前 saved_tensors_hooks 作用域内，总共 pack 了多少字节 ----
total_size_bytes = 0


def pack_hook(t: torch.Tensor) -> torch.Tensor:
    global total_size_bytes
    if isinstance(t, torch.nn.Parameter):
        # 模型参数本身不算“为反向额外保存的激活”，跳过避免重复计数。
        return t
    total_size_bytes += t.numel() * t.element_size()
    return t


def unpack_hook(t: torch.Tensor) -> torch.Tensor:
    return t


def report(label: str, total_bytes: int) -> None:
    print(f"{label}: {total_bytes / 1024**2:.2f} MiB")


# ==================== 情况一：不用 checkpoint ====================
blocks = [make_block() for _ in range(num_blocks)]
x = torch.randn((batch_size, context_length, d_model), device=device, requires_grad=True)


def run_plain(x: torch.Tensor) -> torch.Tensor:
    for block in blocks:
        x = block(x)
    return x


total_size_bytes = 0
with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y = run_plain(x)
    y.sum().backward()
report(f"不用 checkpoint，{num_blocks} 层 TransformerBlock 保存的激活总量", total_size_bytes)


# ==================== 情况二：每个 block 各自包一层 checkpoint ====================
x2 = torch.randn((batch_size, context_length, d_model), device=device, requires_grad=True)


def run_checkpointed(x: torch.Tensor) -> torch.Tensor:
    for block in blocks:
        # checkpoint 只会记住传进来的 x，block 内部的中间量在前向阶段就地丢弃，
        # 到反向阶段才重新跑一次 block(x) 拿回中间量、算完梯度立刻释放。
        x = checkpoint(block, x, use_reentrant=False)
    return x


total_size_bytes = 0
with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y2 = run_checkpointed(x2)
    y2.sum().backward()
report(f"每层各自 checkpoint，{num_blocks} 层 TransformerBlock 保存的激活总量", total_size_bytes)

# 单层的激活大小，方便和上面两个总量对照：
# 理论上 "不 checkpoint" 应该约等于 num_blocks 倍单层大小，
# "checkpoint" 应该约等于 num_blocks 倍"仅输入 x"的大小（远小于单层全部中间量）。
single_input_bytes = x.numel() * x.element_size()
print(f"(对照：一份输入 x 的大小 = {single_input_bytes / 1024**2:.2f} MiB，共 {num_blocks} 层)")
