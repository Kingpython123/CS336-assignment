"""CLI for end-to-end Transformer benchmarking / profiling.

覆盖讲义里这几个 problem:
  benchmarking_script          --sizes ... --modes ...
  benchmarking_mixed_precision --dtype bf16
  memory_profiling             --memory-profile
  torch_compile (b)            --compile
  nsys_profile                 --nvtx  (配合 nsys profile 使用)

用法示例:
  uv run python -m cs336_systems.benchmark_model --sizes small medium --modes forward forward_backward full
  uv run python -m cs336_systems.benchmark_model --sizes small --dtype bf16 --context-lengths 128 256 512
  uv run python -m cs336_systems.benchmark_model --sizes xl --modes full --memory-profile --context-lengths 128 2048
  uv run nsys profile --trace=cuda,nvtx --python-backtrace=cuda -o prof -- python -m cs336_systems.benchmark_model --sizes small --nvtx
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path

import pandas as pd
import torch

from cs336_systems.benchmarking import (
    build_model,
    make_optimizer,
    make_step_fn,
    random_batch,
    synchronize,
    time_steps,
)
from cs336_systems.model_configs import BATCH_SIZE, DEFAULT_CONTEXT_LENGTH, MODEL_CONFIGS

DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
MODES = ("forward", "forward_backward", "full")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", nargs="+", default=["small"], choices=list(MODEL_CONFIGS))
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--context-lengths", nargs="+", type=int, default=[DEFAULT_CONTEXT_LENGTH])
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--dtype", default="fp32", choices=list(DTYPES), help="autocast dtype (fp32 = no autocast)")
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--measure-steps", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compile", action="store_true", help="wrap the model in torch.compile")
    p.add_argument("--nvtx", action="store_true", help="emit NVTX ranges for nsys")
    p.add_argument("--annotate-attention", action="store_true", help="monkey-patch an NVTX-annotated attention")
    p.add_argument("--memory-profile", action="store_true", help="dump a torch.cuda memory snapshot")
    p.add_argument("--memory-out-dir", type=Path, default=Path("results/memory_snapshots"))
    p.add_argument(
        "--forward-with-grad",
        action="store_true",
        help="in mode=forward, keep the autograd graph (default is no_grad, i.e. inference)",
    )
    p.add_argument("--out", type=Path, default=None, help="write results to this CSV path")
    return p.parse_args()


def run_one(args: argparse.Namespace, size: str, context_length: int, mode: str) -> dict:
    torch.manual_seed(0)
    row: dict = {
        "size": size,
        "context_length": context_length,
        "mode": mode,
        "dtype": args.dtype,
        "compiled": args.compile,
        "batch_size": args.batch_size,
        "params_M": round(MODEL_CONFIGS[size].num_params() / 1e6, 1),
    }
    model = x = y = optimizer = step = None
    try:
        model = build_model(size, context_length, args.device, compile_model=args.compile)
        x, y = random_batch(args.batch_size, context_length, args.device)
        optimizer = make_optimizer(model) if mode == "full" else None
        step = make_step_fn(
            model,
            x,
            y,
            mode=mode,
            optimizer=optimizer,
            autocast_dtype=DTYPES[args.dtype],
            nvtx_enabled=args.nvtx,
            forward_no_grad=not args.forward_with_grad,
        )

        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        if args.memory_profile:
            # warmup 先跑完再开录，否则一次性的内存池预热会污染时间线
            for _ in range(args.warmup_steps):
                step()
            synchronize(args.device)
            torch.cuda.memory._record_memory_history(max_entries=1_000_000)

        result = time_steps(
            step,
            args.device,
            warmup_steps=0 if args.memory_profile else args.warmup_steps,
            measure_steps=args.measure_steps,
            nvtx_enabled=args.nvtx,
        )

        if args.memory_profile:
            args.memory_out_dir.mkdir(parents=True, exist_ok=True)
            snapshot = args.memory_out_dir / f"{size}_ctx{context_length}_{mode}_{args.dtype}.pickle"
            torch.cuda.memory._dump_snapshot(str(snapshot))
            torch.cuda.memory._record_memory_history(enabled=None)
            row["snapshot"] = str(snapshot)

        row.update(
            mean_ms=round(result.mean_ms, 2),
            std_ms=round(result.std_ms, 2),
            min_ms=round(result.min_ms, 2),
            peak_mem_MiB=(round(torch.cuda.max_memory_allocated() / 1024**2, 1) if args.device.startswith("cuda") else None),
            status="ok",
        )
    except torch.OutOfMemoryError:
        row.update(mean_ms=None, std_ms=None, min_ms=None, peak_mem_MiB=None, status="OOM")
    finally:
        # 显式丢掉引用，否则下一个配置建模型时上一个还占着显存
        del model, x, y, optimizer, step
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    return row


def main() -> None:
    args = parse_args()
    if args.annotate_attention:
        from cs336_systems.nvtx_attention import patch_attention_with_nvtx

        patch_attention_with_nvtx()

    print(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    rows = [
        run_one(args, size, context_length, mode)
        for size, context_length, mode in itertools.product(args.sizes, args.context_lengths, args.modes)
    ]

    df = pd.DataFrame(rows)
    print()
    print(df.to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
