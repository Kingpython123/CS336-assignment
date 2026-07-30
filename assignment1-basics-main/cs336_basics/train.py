"""训练脚本: 把前面所有模块串成一个完整的训练循环。

用到的自己写的组件:
    data.get_batch                  随机采样一批 (输入, 目标)
    model.TransformerLM             模型本体
    nn_utils.cross_entropy          损失函数
    nn_utils.gradient_clipping      梯度裁剪
    optimizer.AdamW                 优化器
    optimizer.get_lr_cosine_schedule 学习率调度
    data.save_checkpoint/load_checkpoint  存档/读档

一步训练的固定顺序(顺序不能乱):
    1. 算这一步的学习率, 写进 optimizer.param_groups
    2. get_batch 采样 x, y
    3. logits = model(x)                前向
    4. loss = cross_entropy(...)        算损失
    5. optimizer.zero_grad()            清空上一步的梯度
    6. loss.backward()                  反向, 算出梯度
    7. gradient_clipping(...)           裁剪梯度
    8. optimizer.step()                 更新参数

用法示例(默认参数就是 TinyStories 上的常用小配置, 约 17M 参数):
    uv run python -m cs336_basics.train --train_data data/train.npy --valid_data data/valid.npy
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from cs336_basics.data import get_batch, load_checkpoint, save_checkpoint
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import cross_entropy, gradient_clipping
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule


def pick_device(name):
    """把 --device auto 翻译成实际设备名。"""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def count_parameters(model):
    """统计模型里所有可训练参数的总个数。"""
    total = 0
    for p in model.parameters():
        # numel() 返回这个张量里元素的总数(number of elements)。
        total = total + p.numel()
    return total


def compute_loss(model, x, y):
    """前向一次并算出交叉熵损失。

    x, y: (batch, seq)
    模型输出 logits: (batch, seq, vocab_size)

    我们的 cross_entropy 要的是二维 logits 和一维 targets, 所以要摊平。
    摊平是合法的: 交叉熵对每个位置独立计算再求平均, 把 batch 和 seq
    合并成一个"样本维"不改变结果。
    """
    logits = model(x)

    # reshape 里的 -1 表示"这一维的大小由其他维推算出来"。
    flat_logits = logits.reshape(-1, logits.shape[-1])  # (batch*seq, vocab_size)
    flat_targets = y.reshape(-1)  # (batch*seq,)

    return cross_entropy(flat_logits, flat_targets)


def evaluate(model, dataset, batch_size, context_length, device, num_batches):
    """在数据集上采样若干批, 返回平均损失。

    两个关键点:
    - model.eval() / model.train(): 切换模型的训练/推理模式。我们的模型里没有
      dropout 和 BatchNorm, 两种模式行为相同, 但保持这个习惯以后不容易踩坑。
    - torch.no_grad(): 不构建计算图, 省显存也省时间。评估只需要前向结果。
    """
    model.eval()

    total_loss = 0.0
    with torch.no_grad():
        i = 0
        while i < num_batches:
            x, y = get_batch(dataset, batch_size, context_length, device)
            loss = compute_loss(model, x, y)

            # .item() 把只含一个元素的张量取成 Python float。
            total_loss = total_loss + loss.item()
            i = i + 1

    model.train()
    return total_loss / num_batches


def build_arg_parser():
    parser = argparse.ArgumentParser(description="训练 Transformer 语言模型")

    # ---- 数据 ----
    parser.add_argument("--train_data", default="data/train.npy", help="训练集 token id 数组")
    parser.add_argument("--valid_data", default="data/valid.npy", help="验证集 token id 数组")

    # ---- 模型结构 ----
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--d_ff", type=int, default=1344)
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    # ---- 优化 ----
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--total_steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率峰值")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1, help="最小学习率 = lr * 这个比例")
    parser.add_argument("--warmup_ratio", type=float, default=0.05, help="预热步数 = total_steps * 这个比例")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    # ---- 日志与存档 ----
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--eval_batches", type=int, default=20)
    parser.add_argument("--checkpoint_every", type=int, default=1000)
    parser.add_argument("--out_dir", default="runs/tinystories")
    parser.add_argument("--resume", default="", help="要恢复的 checkpoint 路径, 留空表示从头训")

    # ---- 环境 ----
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")
    parser.add_argument("--seed", type=int, default=42)

    return parser


def main():
    args = build_arg_parser().parse_args()

    # ---- 第 1 阶段: 设备与随机种子 ----
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"设备: {device}")

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "log.csv")

    # 把这次运行的全部超参数存成 json。
    # 一是便于事后复查"这条曲线是什么配置跑出来的";
    # 二是生成文本时要按同样的结构重建模型, 才能把权重装回去。
    # vars(args) 把 argparse 的结果转成普通字典。
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    # ---- 第 2 阶段: 加载数据 ----
    # mmap_mode="r" 是只读内存映射: 不把整个文件读进内存, 访问到哪一段
    # 操作系统才从磁盘调进来。数据几十 GB 时这是唯一可行的方式。
    train_data = np.load(args.train_data, mmap_mode="r")
    valid_data = np.load(args.valid_data, mmap_mode="r")
    print(f"训练集 {len(train_data)} 个 token, 验证集 {len(valid_data)} 个 token")

    # ---- 第 3 阶段: 建模型 ----
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        device=device,
    )
    model.to(device)
    print(f"参数量: {count_parameters(model) / 1e6:.2f} M")

    # ---- 第 4 阶段: 建优化器 ----
    # model.parameters() 会递归遍历所有子模块, 收集全部 nn.Parameter。
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    # ---- 第 5 阶段: 可选地恢复训练进度 ----
    start_step = 0
    if args.resume != "":
        start_step = load_checkpoint(args.resume, model, optimizer)
        print(f"已从 {args.resume} 恢复, 将从第 {start_step} 步继续")
    else:
        # 新建日志文件, 写入表头。
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("step,wall_clock_seconds,lr,train_loss,valid_loss\n")

    # 学习率调度的几个参数
    min_lr = args.lr * args.min_lr_ratio
    warmup_steps = int(args.total_steps * args.warmup_ratio)

    # ---- 第 6 阶段: 训练循环 ----
    model.train()
    tokens_per_step = args.batch_size * args.context_length
    start_time = time.time()

    step = start_step
    while step < args.total_steps:
        # ① 算这一步的学习率, 写进优化器。
        # AdamW.step() 每次都重新从 group["lr"] 读值, 所以外面改了立刻生效。
        lr = get_lr_cosine_schedule(step, args.lr, min_lr, warmup_steps, args.total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # ② 采样一批数据
        x, y = get_batch(train_data, args.batch_size, args.context_length, device)

        # ③④ 前向 + 算损失
        loss = compute_loss(model, x, y)

        # ⑤ 清空上一步的梯度。必须做: backward() 是累加梯度而不是覆盖。
        # set_to_none=True 把 .grad 置为 None 而不是填 0, 更省时间。
        optimizer.zero_grad(set_to_none=True)

        # ⑥ 反向传播: 从 loss 出发, 用链式法则把梯度算到每个参数的 .grad 上
        loss.backward()

        # ⑦ 梯度裁剪。必须夹在 backward 和 step 之间。
        gradient_clipping(model.parameters(), args.max_grad_norm)

        # ⑧ 更新参数
        optimizer.step()

        step = step + 1

        # ---- 周期性打印日志 ----
        if step % args.log_every == 0:
            elapsed = time.time() - start_time
            speed = tokens_per_step * (step - start_step) / max(elapsed, 1e-9)
            print(
                f"step {step:6d}/{args.total_steps}  loss {loss.item():.4f}  "
                f"lr {lr:.2e}  {elapsed:6.1f}s  {speed:8.0f} tok/s"
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step},{elapsed:.2f},{lr:.6e},{loss.item():.6f},\n")

        # ---- 周期性评估验证损失 ----
        if step % args.eval_every == 0 or step == args.total_steps:
            valid_loss = evaluate(
                model, valid_data, args.batch_size, args.context_length, device, args.eval_batches
            )
            elapsed = time.time() - start_time
            print(f"  [eval] step {step}  valid_loss {valid_loss:.4f}  perplexity {np.exp(valid_loss):.2f}")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step},{elapsed:.2f},{lr:.6e},,{valid_loss:.6f}\n")

        # ---- 周期性存档 ----
        if step % args.checkpoint_every == 0:
            ckpt_path = os.path.join(args.out_dir, f"step_{step}.pt")
            save_checkpoint(model, optimizer, step, ckpt_path)
            print(f"  已保存 checkpoint: {ckpt_path}")

    # ---- 第 7 阶段: 收尾 ----
    final_path = os.path.join(args.out_dir, "final.pt")
    save_checkpoint(model, optimizer, step, final_path)
    print(f"训练结束, 共 {time.time() - start_time:.1f}s, 最终 checkpoint: {final_path}")


if __name__ == "__main__":
    main()
