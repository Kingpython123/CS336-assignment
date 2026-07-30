"""从训练好的模型生成文本。

生成的基本循环(自回归解码):
    1. 把 prompt 编码成 token id
    2. 喂给模型, 取"最后一个位置"的 logits —— 它就是对下一个 token 的预测
    3. 按某种策略从这个分布里采样一个 token
    4. 把采到的 token 追加到序列末尾, 回到第 2 步
    5. 直到生成 <|endoftext|> 或者达到用户设定的上限

两个采样技巧(assignment 里的 decoding 那道题):
- 温度缩放: 采样前先把 logits 除以温度 τ。
    τ < 1 分布变尖锐(更保守, 更常见的词更容易被选中)
    τ > 1 分布变平坦(更随机, 更容易出现罕见词)
    τ -> 0 退化成"总是选概率最大的那个"(贪心解码)
- top-p (核采样): 只在"概率从大到小累加刚好达到 p"的那一小撮候选里采样,
    其余的概率全部置 0 再重新归一化。
    作用是砍掉长尾: 词表有 10000 个词, 每个词哪怕只有万分之一的概率,
    加起来也很可观, 偶尔采到一个就会让句子突然跑偏。

用法示例:
    uv run python -m cs336_basics.decoding --run_dir runs/tinystories --prompt "Once upon a time"
"""

import argparse
import json
import os
import pickle

import torch

from cs336_basics.model import TransformerLM, softmax
from cs336_basics.tokenizer import Tokenizer

END_OF_TEXT = "<|endoftext|>"


def top_p_filter(probs, top_p):
    """核采样: 只保留累计概率刚达到 top_p 的那一小撮候选, 其余置 0 后重新归一化。

    probs: (vocab_size,) 一维概率分布, 已经归一化过
    """
    # 按概率从大到小排序。sort 返回两样东西: 排好序的值, 以及它们在原数组里的下标。
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)

    # cumsum 是累计求和: cumulative[i] = sorted_probs[0] + ... + sorted_probs[i]
    cumulative = torch.cumsum(sorted_probs, dim=-1)

    # before[i] 是"排在 i 之前的那些候选的概率之和"(不含 i 自己)。
    before = cumulative - sorted_probs

    # 保留条件: 排在它前面的候选还没凑够 top_p, 那它就还有资格入选。
    # 这样写能保证概率最大的那个一定被保留(它的 before 是 0), 不会出现全被砍掉的情况。
    keep = before < top_p

    # bool 张量转成 0.0/1.0 再相乘, 相当于把不保留的位置清零。
    kept_sorted = sorted_probs * keep.to(sorted_probs.dtype)

    # 把结果按原来的下标放回去。
    filtered = torch.zeros_like(probs)
    filtered[sorted_indices] = kept_sorted

    # 重新归一化, 让保留下来的概率重新加起来等于 1。
    return filtered / filtered.sum()


def sample_next_token(logits, temperature, top_p):
    """从一个位置的 logits 里采样出下一个 token id。

    logits: (vocab_size,) 一维
    """
    # 温度为 0(或负数)时按贪心处理: 直接取分数最高的。
    # 数学上 τ -> 0 就是这个极限, 但真去除以 0 会得到 inf。
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    probs = softmax(logits / temperature, dim=-1)

    if top_p < 1.0:
        probs = top_p_filter(probs, top_p)

    # multinomial 按给定的概率分布抽样, 返回被抽中的下标。
    next_id = torch.multinomial(probs, num_samples=1)
    return int(next_id.item())


def generate(model, tokenizer, prompt, max_new_tokens, temperature, top_p, context_length, device, eos_id):
    """给定 prompt, 自回归地生成后续文本, 返回新生成的那部分字符串。"""
    model.eval()

    ids = tokenizer.encode(prompt)
    generated = []

    with torch.no_grad():
        i = 0
        while i < max_new_tokens:
            # 模型的 RoPE 缓存只算到 context_length 个位置, 超长会越界,
            # 所以只把最近的 context_length 个 token 作为条件喂进去。
            context = ids[-context_length:]

            # 模型要的是 (batch, seq), 这里 batch=1, 所以外面套一层列表。
            x = torch.tensor([context], dtype=torch.long, device=device)

            logits = model(x)  # (1, seq, vocab_size)

            # 只要最后一个位置的预测: 它是"看完当前全部内容后, 下一个 token 是谁"。
            # 前面那些位置预测的是序列里已经有的 token, 生成时用不上。
            last_logits = logits[0, -1]  # (vocab_size,)

            next_id = sample_next_token(last_logits, temperature, top_p)

            # 生成到文档结束符就停。
            if next_id == eos_id:
                break

            ids.append(next_id)
            generated.append(next_id)
            i = i + 1

    return tokenizer.decode(generated)


def load_model_and_tokenizer(run_dir, checkpoint, tokenizer_path, device):
    """按训练时的配置重建模型, 装入权重, 并加载配套的 tokenizer。"""
    # config.json 是 train.py 存下来的这次运行的全部超参数。
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)

    model = TransformerLM(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        rope_theta=config["rope_theta"],
        device=device,
    )
    model.to(device)

    # 生成时不需要优化器状态, 所以直接 torch.load 取出模型权重那一份,
    # 不走 data.load_checkpoint(它要求同时传入优化器)。
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"已加载 checkpoint: {checkpoint} (训练到第 {ckpt['iteration']} 步)")

    with open(tokenizer_path, "rb") as f:
        saved = pickle.load(f)
    tokenizer = Tokenizer(saved["vocab"], saved["merges"], special_tokens=[END_OF_TEXT])

    return model, tokenizer, config


def main():
    parser = argparse.ArgumentParser(description="用训练好的模型生成文本")
    parser.add_argument("--run_dir", default="runs/tinystories", help="训练输出目录(含 config.json)")
    parser.add_argument("--checkpoint", default="", help="checkpoint 路径, 留空则用 run_dir/final.pt")
    parser.add_argument("--tokenizer", default="data/tokenizer.pkl")
    parser.add_argument("--prompt", default="Once upon a time", help="生成的开头")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--num_samples", type=int, default=3, help="生成几段")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.device != "auto":
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    checkpoint = args.checkpoint
    if checkpoint == "":
        checkpoint = os.path.join(args.run_dir, "final.pt")

    torch.manual_seed(args.seed)

    model, tokenizer, config = load_model_and_tokenizer(args.run_dir, checkpoint, args.tokenizer, device)
    eos_id = tokenizer.byte_to_id[END_OF_TEXT.encode("utf-8")]

    print(f"设备: {device}  温度: {args.temperature}  top_p: {args.top_p}")

    i = 0
    while i < args.num_samples:
        text = generate(
            model,
            tokenizer,
            args.prompt,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
            config["context_length"],
            device,
            eos_id,
        )
        print(f"\n===== 样本 {i + 1} =====")
        print(args.prompt + text)
        i = i + 1


if __name__ == "__main__":
    main()
