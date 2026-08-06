"""教学脚本：验证 handout §3.1 的说法——RMSNorm 这么简单一行代码，autograd
到底存了几个 residual。用 saved_tensors_hooks 把"存/取"这两件事打印出来。

跑法: uv run python scripts/autograd_residuals_demo.py
"""

from __future__ import annotations

import torch
from torch import nn

# torch.compile 需要 codegen 一个 C++/Triton kernel 再编译，这台机器的 CPU 后端
# 缺 MSVC（cl.exe），CPU 编译会直接报错。CUDA 后端走 Triton，本机可用。
device = "cuda" if torch.cuda.is_available() else "cpu"

x = torch.randn((4, 512, 2560), requires_grad=True, device=device)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device))
        self.eps = eps

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = x * rms
        return self.weight * x


def pack_hook(t: torch.Tensor) -> torch.Tensor:
    print(f"Saving residual: shape={tuple(t.shape)}, dtype={t.dtype}, grad_fn={t.grad_fn}")
    return t


def unpack_hook(t: torch.Tensor) -> torch.Tensor:
    print(f"Loading residual: shape={tuple(t.shape)}, dtype={t.dtype}, grad_fn={t.grad_fn}")
    return t


print("==== 未融合的 RMSNorm ====")
ln = RMSNorm(x.shape[-1], device=device)
with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y = ln(x)
    y.sum().backward()


print()
print("==== torch.compile 融合后的 RMSNorm ====")
x2 = torch.randn((4, 512, 2560), requires_grad=True, device=device)
ln_compiled = torch.compile(RMSNorm(x.shape[-1], device=device))
with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y2 = ln_compiled(x2)
    y2.sum().backward()
