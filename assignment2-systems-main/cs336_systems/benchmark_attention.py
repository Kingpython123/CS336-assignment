"""Attention benchmarking CLI (problems pytorch_attention / torch_compile(a) / flash_benchmarking).

两套 sweep，用 --suite 选：

  plain  讲义 §4.1.1 + §4.2(a)：batch=8、无 head 维、非 causal，
         d ∈ {16,32,64,128} × seq ∈ {256,1024,4096,8192,16384}，
         测 100 次前向 / 100 次反向，并报告"反向开始前"的显存占用。
  flash  讲义 flash_benchmarking：batch=1、causal，
         seq ∈ 128..65536 × d ∈ {16,32,64,128} × dtype ∈ {bf16, fp32}，
         对比 Triton FlashAttention-2 与普通 PyTorch attention 的
         forward / backward / 端到端延迟。

计时统一用 triton.testing.do_bench：它自带 warmup、多次重复取中位数/均值，
并且会在每次 rep 之间清 L2 cache，比手写 timeit 循环更适合测单个 kernel。
反向计时必须传 grad_to_none，否则梯度会在 rep 之间累加，越跑越慢且数值溢出。

用法示例:
  uv run python -m cs336_systems.benchmark_attention --suite plain
  uv run python -m cs336_systems.benchmark_attention --suite flash --seq-lens 128 512 2048 --dtypes bf16
  uv run python -m cs336_systems.benchmark_attention --suite flash --out results/flash_bench.csv
"""

from __future__ import annotations

import argparse
import gc
import itertools
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
import triton.testing

from cs336_systems.attention import attention_pytorch
from cs336_systems.flash_attention import FlashAttentionTriton

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}

PLAIN_SEQ_LENS = [256, 1024, 4096, 8192, 16384]
PLAIN_HEAD_DIMS = [16, 32, 64, 128]
FLASH_SEQ_LENS = [128, 512, 2048, 8192, 32768, 65536]
FLASH_HEAD_DIMS = [16, 32, 64, 128]

# torch.compile 只是返回一个包装器，真正的 codegen 发生在第一次调用（且每种输入
# 形状各编一次）。do_bench 自带 warmup，所以编译开销不会算进计时结果。
_compiled_attention_pytorch = torch.compile(attention_pytorch)

IMPLS: dict[str, Callable[..., torch.Tensor]] = {
    "pytorch": attention_pytorch,
    "pytorch_compiled": _compiled_attention_pytorch,
    "flash_triton": FlashAttentionTriton.apply,
}


def _make_inputs(batch: int, seq_len: int, d: int, device: str, dtype: torch.dtype):
    torch.manual_seed(0)
    make = lambda: torch.randn(batch, seq_len, d, device=device, dtype=dtype, requires_grad=True)  # noqa: E731
    Q, K, V = make(), make(), make()
    dO = torch.randn(batch, seq_len, d, device=device, dtype=dtype)
    return Q, K, V, dO


def _bench_ms(fn: Callable[[], object], grad_to_none: list[torch.Tensor] | None = None) -> float:
    return float(triton.testing.do_bench(fn, grad_to_none=grad_to_none, return_mode="median"))


def _measure_inner(
    impl: Callable[..., torch.Tensor],
    batch: int,
    seq_len: int,
    d: int,
    dtype: torch.dtype,
    is_causal: bool,
    device: str,
) -> dict:
    """一个配置的完整测量。张量全是局部变量，函数返回时自然被回收。"""
    row: dict = {}
    Q, K, V, dO = _make_inputs(batch, seq_len, d, device, dtype)

    # ---- 阶段 1：显存。必须在任何 do_bench 之前做。
    # do_bench 会分配一块 256 MiB 的缓冲用于在两次 rep 之间冲掉 L2 cache，
    # 那块缓冲会把 max_memory_allocated 顶到 272 MiB 左右，让峰值统计失去意义。
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    O = impl(Q, K, V, is_causal)
    torch.cuda.synchronize()
    # 此刻 allocated = 输入 + 输出 + autograd 为反向存下来的所有中间张量。
    # 普通 attention 在这里会存下 O(seq^2) 的 P，FlashAttention 只存 Q/K/V/O/L。
    row["mem_before_bwd_MiB"] = round(torch.cuda.memory_allocated() / 1024**2, 1)
    O.backward(dO)
    torch.cuda.synchronize()
    row["peak_mem_MiB"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    for t in (Q, K, V):
        t.grad = None

    # ---- 阶段 2：计时。
    row["fwd_ms"] = _bench_ms(lambda: impl(Q, K, V, is_causal))
    O = impl(Q, K, V, is_causal)
    # retain_graph 让同一张图可以被 do_bench 反复反向。
    row["bwd_ms"] = _bench_ms(lambda: O.backward(dO, retain_graph=True), grad_to_none=[Q, K, V])
    row["fwd_bwd_ms"] = _bench_ms(lambda: impl(Q, K, V, is_causal).backward(dO), grad_to_none=[Q, K, V])
    row["status"] = "ok"
    return row


def measure(
    impl: Callable[..., torch.Tensor],
    batch: int,
    seq_len: int,
    d: int,
    dtype: torch.dtype,
    is_causal: bool,
    device: str,
) -> dict:
    """跑一个配置，把 OOM / 编译失败降级成表格里的一行状态而不是终止整个 sweep。"""
    try:
        return _measure_inner(impl, batch, seq_len, d, dtype, is_causal, device)
    except torch.OutOfMemoryError:
        return {"status": "OOM"}
    except RuntimeError as e:  # Triton 在极端 tile/shape 组合下也可能编译失败
        return {"status": f"error: {type(e).__name__}"}
    finally:
        # 不清缓存的话，上一个配置留在分配器里的块会让下一个更大的配置提前 OOM。
        gc.collect()
        torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", choices=["plain", "flash"], default="flash")
    p.add_argument("--impls", nargs="+", default=None, choices=list(IMPLS))
    p.add_argument("--seq-lens", nargs="+", type=int, default=None)
    p.add_argument("--head-dims", nargs="+", type=int, default=None)
    p.add_argument("--dtypes", nargs="+", default=None, choices=list(DTYPES))
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--causal", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=None, help="write results to this CSV path")
    args = p.parse_args()

    # 每个 suite 的默认值按讲义设定，命令行可逐项覆盖。
    defaults = {
        "plain": dict(impls=["pytorch", "pytorch_compiled"], seq_lens=PLAIN_SEQ_LENS, head_dims=PLAIN_HEAD_DIMS, dtypes=["fp32"], batch_size=8, causal=False),
        "flash": dict(impls=["pytorch", "flash_triton"], seq_lens=FLASH_SEQ_LENS, head_dims=FLASH_HEAD_DIMS, dtypes=["bf16", "fp32"], batch_size=1, causal=True),
    }[args.suite]
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("这个基准需要 CUDA GPU")
    print(f"device: {torch.cuda.get_device_name()}  suite: {args.suite}  causal: {args.causal}  batch: {args.batch_size}")

    rows = []
    for dtype_name, seq_len, d, impl_name in itertools.product(args.dtypes, args.seq_lens, args.head_dims, args.impls):
        row = dict(impl=impl_name, dtype=dtype_name, seq_len=seq_len, d=d, batch=args.batch_size)
        row.update(measure(IMPLS[impl_name], args.batch_size, seq_len, d, DTYPES[dtype_name], args.causal, args.device))
        print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
        rows.append(row)

    df = pd.DataFrame(rows)
    print()
    print(df.to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
