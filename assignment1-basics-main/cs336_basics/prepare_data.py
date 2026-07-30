"""数据准备: 纯文本语料 -> token id 数组(.npy), 供训练脚本使用。

为什么需要这一步:
    训练时每一步都要随机采样一批 token id。如果每次都现场做 BPE 编码,
    速度会慢到无法接受。所以先一次性把整个语料编码成一个大整数数组存盘,
    训练时直接按下标切片即可。

两个关键的工程权衡:
1. 训 tokenizer 只用语料的一个小片段(默认前 200 MB)。
   BPE 训练的成本随语料线性增长, 但学出来的合并规则很快就饱和了 ——
   前 200 MB 里出现的常见词组合, 和全量 2 GB 里的基本一致。
2. 编码全量语料时分块进行, 不把 2 GB 文本一次性读进内存。
   切块的位置选在 <|endoftext|> 之后, 保证每块都是完整的文档, 编码结果
   和"整体编码"完全一致。

产出文件(默认在 data/ 目录下):
    tokenizer.pkl         训练好的 vocab 和 merges, 后面生成文本 decode 时还要用
    tokenizer_sample.txt  训 tokenizer 用的语料片段(保留下来便于复现)
    train.npy             训练集的 token id, dtype 是 uint16
    valid.npy             验证集的 token id, dtype 是 uint16

为什么用 uint16:
    uint16 能表示 0 ~ 65535。只要词表大小不超过 65536, 每个 token id 用
    2 个字节就够了。相比 int64(8 字节)能省 4 倍磁盘和内存。

用法示例:
    uv run python -m cs336_basics.prepare_data ^
        --train_path D:/zlf/cs336/data/TinyStoriesV2-GPT4-train.txt ^
        --valid_path D:/zlf/cs336/data/TinyStoriesV2-GPT4-valid.txt ^
        --output_dir data ^
        --vocab_size 10000 ^
        --tokenizer_sample_mb 200

先跑通流程时建议加 --limit_mb 50, 只编码前 50 MB, 几分钟就能拿到数据。
"""

import argparse
import os
import pickle
import time

import numpy as np

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train_bpe import train_bpe

END_OF_TEXT = "<|endoftext|>"

MB = 1024 * 1024


def make_tokenizer_sample(input_path, sample_bytes, out_path):
    """从语料开头截出一段, 写成单独的文件, 供 BPE 训练使用。

    用二进制模式读, 因为我们想控制的是"字节数"。读完再 decode 成文本:
    errors="ignore" 会丢掉结尾那个可能被截断的多字节字符。
    然后在最后一个 <|endoftext|> 处截断, 保证样本以完整文档结尾。
    """
    with open(input_path, "rb") as f:
        raw = f.read(sample_bytes)

    text = raw.decode("utf-8", errors="ignore")

    # rfind 从后往前找, 返回最后一次出现的下标; 找不到返回 -1。
    cut = text.rfind(END_OF_TEXT)
    if cut != -1:
        text = text[: cut + len(END_OF_TEXT)]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)

    return len(text.encode("utf-8"))


def iter_document_chunks(f, chunk_chars, limit_bytes):
    """分块读取文本文件, 每次产出一大块以完整文档结尾的文本。

    f:           已打开的文本文件对象
    chunk_chars: 每次从文件里读多少字符
    limit_bytes: 最多处理多少字节(0 表示不限制)

    这是一个生成器函数(函数体里有 yield): 调用它不会立刻执行,
    而是每次 for 循环取一个值时才继续往下跑到下一个 yield。
    好处是内存里始终只有一块文本, 而不是整个 2 GB 文件。
    """
    buffer = ""
    produced_bytes = 0

    while True:
        # 已经达到额度就停。这个判断放在读取之前, 避免多读一整块。
        if limit_bytes > 0 and produced_bytes >= limit_bytes:
            return

        # 还剩多少额度, 就最多读那么多(英文语料里字符数和字节数很接近,
        # 这里只是个上限, 不需要精确)。
        read_chars = chunk_chars
        if limit_bytes > 0:
            remaining = limit_bytes - produced_bytes
            if remaining < read_chars:
                read_chars = remaining

        piece = f.read(read_chars)

        # read 返回空字符串表示读到文件末尾了。
        if piece == "":
            break

        buffer = buffer + piece

        # 在缓冲区里最后一个文档分隔符之后切开:
        # 前半段是若干完整文档, 可以交出去; 后半段留着和下一次读到的内容拼接。
        cut = buffer.rfind(END_OF_TEXT)
        if cut == -1:
            continue

        cut = cut + len(END_OF_TEXT)
        chunk = buffer[:cut]
        buffer = buffer[cut:]

        produced_bytes = produced_bytes + len(chunk.encode("utf-8"))
        yield chunk

    # 文件读完后, 缓冲区里剩下的最后一段也要处理。
    if buffer != "":
        yield buffer


def encode_file(tokenizer, input_path, out_path, limit_bytes):
    """分块编码整个文件, 拼成一个 uint16 数组存盘。"""
    total_bytes = os.path.getsize(input_path)
    if limit_bytes > 0 and limit_bytes < total_bytes:
        total_bytes = limit_bytes

    print(f"编码 {input_path} -> {out_path}  (约 {total_bytes / MB:.1f} MB)")

    # 每块编码出来的 id 立刻转成 uint16 数组存进列表。
    # 不用 Python list 累积单个整数: 5 亿个 int 对象会吃掉几十 GB 内存,
    # 而 numpy 数组里每个 id 只占 2 个字节。
    parts = []
    done_bytes = 0
    num_tokens = 0
    start_time = time.time()

    with open(input_path, encoding="utf-8") as f:
        for chunk in iter_document_chunks(f, 4 * MB, limit_bytes):
            ids = tokenizer.encode(chunk)
            parts.append(np.array(ids, dtype=np.uint16))

            done_bytes = done_bytes + len(chunk.encode("utf-8"))
            num_tokens = num_tokens + len(ids)

            elapsed = time.time() - start_time
            speed = done_bytes / MB / max(elapsed, 1e-9)
            percent = 100.0 * done_bytes / max(total_bytes, 1)
            print(f"  {percent:5.1f}%  {done_bytes / MB:7.1f} MB  {num_tokens} tokens  {speed:.2f} MB/s")

    # concatenate 把多个小数组首尾接成一个大数组。
    array = np.concatenate(parts)
    np.save(out_path, array)

    print(f"  完成: {len(array)} 个 token, 用时 {time.time() - start_time:.1f}s")
    if len(array) > 0:
        print(f"  压缩率 {done_bytes / len(array):.2f} 字节/token, 最大 id {int(array.max())}")


def main():
    # argparse 负责解析命令行参数。每个 add_argument 定义一个选项,
    # 之后用 args.xxx 取值, 名字来自 "--xxx"。
    parser = argparse.ArgumentParser(description="把文本语料编码成训练用的 token id 数组")
    parser.add_argument("--train_path", required=True, help="训练集纯文本路径")
    parser.add_argument("--valid_path", required=True, help="验证集纯文本路径")
    parser.add_argument("--output_dir", default="data", help="输出目录")
    parser.add_argument("--vocab_size", type=int, default=10000, help="BPE 词表大小")
    parser.add_argument("--tokenizer_sample_mb", type=int, default=200, help="用语料开头多少 MB 来训 tokenizer")
    parser.add_argument("--limit_mb", type=int, default=0, help="每个数据集最多编码多少 MB, 0 表示全部")
    args = parser.parse_args()

    # exist_ok=True: 目录已经存在时不报错。
    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer_path = os.path.join(args.output_dir, "tokenizer.pkl")
    sample_path = os.path.join(args.output_dir, "tokenizer_sample.txt")

    # ---- 第一步: 训练 tokenizer(已经训练过就直接复用) ----
    if os.path.exists(tokenizer_path):
        print(f"发现已有 tokenizer, 直接加载: {tokenizer_path}")
        with open(tokenizer_path, "rb") as f:
            saved = pickle.load(f)
        vocab = saved["vocab"]
        merges = saved["merges"]
    else:
        print(f"截取语料前 {args.tokenizer_sample_mb} MB 作为 tokenizer 训练样本 ...")
        sample_bytes = make_tokenizer_sample(args.train_path, args.tokenizer_sample_mb * MB, sample_path)
        print(f"  样本实际大小 {sample_bytes / MB:.1f} MB -> {sample_path}")

        print(f"训练 BPE tokenizer (vocab_size={args.vocab_size}) ...")
        start_time = time.time()
        vocab, merges = train_bpe(sample_path, args.vocab_size, [END_OF_TEXT])
        print(f"  完成, 用时 {time.time() - start_time:.1f}s, 词表 {len(vocab)}, 合并规则 {len(merges)} 条")

        # pickle 能把任意 Python 对象(这里是 bytes 和 tuple)原样存进文件。
        # "wb" 是二进制写入模式。
        with open(tokenizer_path, "wb") as f:
            pickle.dump({"vocab": vocab, "merges": merges}, f)
        print(f"  已保存到 {tokenizer_path}")

    if len(vocab) > 65536:
        raise ValueError(f"词表大小 {len(vocab)} 超过 65536, uint16 装不下, 请调小 --vocab_size")

    tokenizer = Tokenizer(vocab, merges, special_tokens=[END_OF_TEXT])

    # ---- 第二步: 分别编码训练集和验证集 ----
    limit_bytes = args.limit_mb * MB
    encode_file(tokenizer, args.valid_path, os.path.join(args.output_dir, "valid.npy"), limit_bytes)
    encode_file(tokenizer, args.train_path, os.path.join(args.output_dir, "train.npy"), limit_bytes)

    print("数据准备完成。")


# 只有直接运行这个文件时才执行 main(), 被 import 时不会执行。
if __name__ == "__main__":
    main()
