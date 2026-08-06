"""Reusable pieces for end-to-end benchmarking (handout §2.1.3).

这个模块只放"怎么正确地计时"这件事，CLI 在 benchmark_model.py 里。

正确计时 GPU 代码的三个要点：
1. CUDA 调用是异步的 —— Python 端 return 不代表 kernel 跑完了，所以每步之后要
   torch.cuda.synchronize()。
2. 前几步有一次性开销（cuBLAS/cuDNN handle 初始化、autotune、内存池预热、
   torch.compile 编译），必须先跑 warmup 再计时。
3. 用 timeit.default_timer() 而不是 time.time()，前者是系统最高精度时钟。
"""

from __future__ import annotations

import contextlib
import timeit
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.cuda.nvtx as nvtx

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.model_configs import MODEL_CONFIGS, ROPE_THETA, VOCAB_SIZE


def synchronize(device: str | torch.device) -> None:
    """等 GPU 上排队的 kernel 全部执行完；CPU 上是 no-op。"""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


@contextlib.contextmanager
def nvtx_range(name: str, enabled: bool = True) -> Iterator[None]:
    """可开关的 NVTX range，方便在 profile 里按名字过滤（比如剔掉 warmup）。"""
    if not enabled:
        yield
        return
    with nvtx.range(name):
        yield


def build_model(
    size: str,
    context_length: int,
    device: str | torch.device,
    vocab_size: int = VOCAB_SIZE,
    compile_model: bool = False,
) -> torch.nn.Module:
    cfg = MODEL_CONFIGS[size]
    model = BasicsTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=cfg.d_model,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
        rope_theta=ROPE_THETA,
    ).to(device)
    if compile_model:
        model = torch.compile(model)
    return model


def random_batch(
    batch_size: int,
    context_length: int,
    device: str | torch.device,
    vocab_size: int = VOCAB_SIZE,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """随机 token 序列。只测速度，所以内容无所谓，但要保证形状和真实训练一致。

    采样 context_length+1 个 token，x 是前 n 个，y 是后移一位的 next-token 目标。
    """
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, vocab_size, (batch_size, context_length + 1), generator=generator)
    return tokens[:, :-1].to(device), tokens[:, 1:].to(device)


def autocast_context(device: str | torch.device, dtype: torch.dtype | None):
    """dtype 为 None 时返回 no-op context（等价 FP32 全精度）。"""
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=dtype)


def make_step_fn(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    mode: str,
    optimizer: torch.optim.Optimizer | None = None,
    autocast_dtype: torch.dtype | None = None,
    nvtx_enabled: bool = False,
    forward_no_grad: bool = True,
) -> Callable[[], None]:
    """构造一次"训练步"。

    mode:
      forward           只前向（默认 no_grad，等价推理）
      forward_backward  前向 + 反向
      full              前向 + 反向 + optimizer.step()
    """
    if mode not in ("forward", "forward_backward", "full"):
        raise ValueError(f"unknown mode: {mode}")
    if mode == "full" and optimizer is None:
        raise ValueError("mode='full' requires an optimizer")

    device = x.device

    def step() -> None:
        with nvtx_range("step", nvtx_enabled):
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            grad_ctx = torch.no_grad() if (mode == "forward" and forward_no_grad) else contextlib.nullcontext()
            with nvtx_range("forward", nvtx_enabled), grad_ctx, autocast_context(device, autocast_dtype):
                logits = model(x)
                loss = None if mode == "forward" else cross_entropy(logits, y)

            if loss is not None:
                with nvtx_range("backward", nvtx_enabled):
                    loss.backward()

            if mode == "full":
                with nvtx_range("optimizer", nvtx_enabled):
                    optimizer.step()

    return step


@dataclass
class TimingResult:
    times: np.ndarray = field(repr=False)

    @property
    def mean_ms(self) -> float:
        return float(self.times.mean() * 1e3)

    @property
    def std_ms(self) -> float:
        return float(self.times.std() * 1e3)

    @property
    def min_ms(self) -> float:
        return float(self.times.min() * 1e3)


def time_steps(
    step_fn: Callable[[], None],
    device: str | torch.device,
    warmup_steps: int = 5,
    measure_steps: int = 10,
    nvtx_enabled: bool = False,
) -> TimingResult:
    with nvtx_range("warmup", nvtx_enabled):
        for _ in range(warmup_steps):
            step_fn()
        # warmup 结束后同步一次，避免 warmup 的尾巴被算进第一次测量
        synchronize(device)

    times = np.empty(measure_steps, dtype=np.float64)
    with nvtx_range("measure", nvtx_enabled):
        for i in range(measure_steps):
            start = timeit.default_timer()
            step_fn()
            synchronize(device)
            times[i] = timeit.default_timer() - start
    return TimingResult(times)


def make_optimizer(model: torch.nn.Module, lr: float = 1e-4) -> torch.optim.Optimizer:
    return AdamW(model.parameters(), lr=lr)
