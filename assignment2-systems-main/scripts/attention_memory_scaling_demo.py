"""教学脚本：验证 naive attention 的显存开销确实是 O(seq_len^2)，而 checkpoint
这类"层间"技巧对这个问题无效——因为这是单层内部一个矩阵本身的大小问题。

固定 batch=1, d=64（去掉 head 维，参照 handout §4.1.1 的设定），只改变序列长度，
测 forward 时的峰值显存，并和理论值 batch * seq_len^2 * 4 bytes（S 矩阵，fp32）对比。

跑法: uv run python scripts/attention_memory_scaling_demo.py
"""

from __future__ import annotations

import torch

from cs336_systems.attention import attention_pytorch

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "要看真实显存峰值，必须在 GPU 上跑"

batch, d = 1, 64

print(f"{'seq_len':>8} {'实测峰值(MiB)':>14} {'理论S矩阵大小(MiB)':>20} {'seq翻倍时显存倍数':>18}")
prev_mem = None
for seq_len in (512, 1024, 2048, 4096, 8192, 16384):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    Q = torch.randn(batch, seq_len, d, device=device)
    K = torch.randn(batch, seq_len, d, device=device)
    V = torch.randn(batch, seq_len, d, device=device)

    O = attention_pytorch(Q, K, V, is_causal=False)
    torch.cuda.synchronize()

    mem_mib = torch.cuda.max_memory_allocated() / 1024**2
    # S 矩阵形状 (batch, seq_len, seq_len)，fp32 每个元素 4 字节。
    theory_mib = batch * seq_len**2 * 4 / 1024**2
    ratio = f"{mem_mib / prev_mem:.2f}x" if prev_mem else "-"
    print(f"{seq_len:>8} {mem_mib:>14.1f} {theory_mib:>20.1f} {ratio:>18}")
    prev_mem = mem_mib

    del Q, K, V, O
