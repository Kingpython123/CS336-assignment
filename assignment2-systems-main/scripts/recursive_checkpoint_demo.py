"""教学脚本：验证 handout §3.2.1 提到的"递归 checkpoint"能把峰值显存压到
O(log N)（代价是计算量涨到 O(N log N)）。这是作业题 gradient_checkpointing (a)
问的"忽略计算成本，怎么切让峰值显存最小"的理论答案。

策略：把 N 个 block 递归地一分为二，每一半各包一层 checkpoint，递归到只剩
1 个 block 为止（叶子节点正常执行，产生题目假设的"单层 residual"这一份
不可避免的开销）。

跑法: uv run python scripts/recursive_checkpoint_demo.py
"""

from __future__ import annotations

import math

import torch
from torch.utils.checkpoint import checkpoint

from cs336_basics.model import RotaryEmbedding, TransformerBlock

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "要看真实显存峰值，必须在 GPU 上跑"


def run_plain(x: torch.Tensor, blocks: list[torch.nn.Module]) -> torch.Tensor:
    for block in blocks:
        x = block(x)
    return x


def run_recursive_checkpoint(x: torch.Tensor, blocks: list[torch.nn.Module]) -> torch.Tensor:
    """递归对半切分。n==1 是递归基（不再切，直接跑单层）。"""
    n = len(blocks)
    if n == 1:
        return blocks[0](x)
    mid = n // 2
    left, right = blocks[:mid], blocks[mid:]
    x_mid = checkpoint(lambda x: run_recursive_checkpoint(x, left), x, use_reentrant=False)
    return checkpoint(lambda x: run_recursive_checkpoint(x, right), x_mid, use_reentrant=False)


def peak_mem_MiB(run_fn, x0: torch.Tensor) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = x0.clone().detach().requires_grad_(True)
    y = run_fn(x)
    y.sum().backward()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1024**2, x.grad.clone()


# ---- 尺寸缩得很小：目的是把 N 推到几十上百，看清 log N 的形状，
# 而不是测某个具体大模型的绝对显存数字。----
d_model, d_ff, num_heads, context_length, batch_size = 128, 512, 4, 256, 2


def make_block() -> torch.nn.Module:
    torch.manual_seed(0)
    return TransformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        positional_encoder=RotaryEmbedding(dim=d_model // num_heads, context_length=context_length, theta=10000.0),
    ).to(device)


# ==================== 第一步：先验证正确性 ====================
# 用小 N，比较"不 checkpoint"和"递归 checkpoint"算出的梯度是否一致。
# 这是我自己组合的递归结构，之前只验证过"每层切一次"，这次必须先确认对不对，
# 不能只看显存数字就下结论。
print("==== 正确性检查（N=4） ====")
block = make_block()
blocks_check = [block] * 4  # 复用同一个 block 实例 4 次：只是为了让 N 能开得更大时
# 参数显存不随 N 增长，不影响我们要看的"激活显存"结论。
x0 = torch.randn((batch_size, context_length, d_model), device=device)

_, grad_plain = peak_mem_MiB(lambda x: run_plain(x, blocks_check), x0)
_, grad_ckpt = peak_mem_MiB(lambda x: run_recursive_checkpoint(x, blocks_check), x0)

max_diff = (grad_plain - grad_ckpt).abs().max().item()
print(f"不 checkpoint 与递归 checkpoint 的梯度最大差异: {max_diff:.2e}")
assert torch.allclose(grad_plain, grad_ckpt, rtol=1e-4, atol=1e-5), "递归 checkpoint 算出的梯度不对！"
print("正确性验证通过：两种方式算出的梯度一致。\n")


# ==================== 第二步：显存随 N 的增长曲线 ====================
print("==== 显存增长曲线 ====")
print(f"{'N':>5} {'不checkpoint(MiB)':>18} {'递归checkpoint(MiB)':>20} {'log2(N)参考':>12}")
for n in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    blocks = [block] * n  # 同一个 block 复用 n 次，隔离出"激活显存"的增长规律
    x0 = torch.randn((batch_size, context_length, d_model), device=device)

    try:
        mem_plain, _ = peak_mem_MiB(lambda x: run_plain(x, blocks), x0)
        plain_str = f"{mem_plain:.1f}"
    except torch.OutOfMemoryError:
        plain_str = "OOM"
        torch.cuda.empty_cache()

    mem_ckpt, _ = peak_mem_MiB(lambda x: run_recursive_checkpoint(x, blocks), x0)
    print(f"{n:>5} {plain_str:>18} {mem_ckpt:>20.1f} {math.log2(n):>12.2f}")
