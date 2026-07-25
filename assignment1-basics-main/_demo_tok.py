"""演示: Tokenizer 怎么用, 输出什么。"""
from pathlib import Path

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train_bpe import train_bpe

FIXTURES = Path("tests/fixtures")

# ---- 第一步: 训练, 得到 vocab 和 merges ----
vocab, merges = train_bpe(
    input_path=FIXTURES / "tinystories_sample.txt",
    vocab_size=500,
    special_tokens=["<|endoftext|>"],
)
print("vocab 大小:", len(vocab))
print("merges 条数:", len(merges))
print("前 5 条 merge 规则:", merges[:5])
print()

# ---- 第二步: 用它构造一个 Tokenizer 实例 ----
tok = Tokenizer(vocab, merges, ["<|endoftext|>"])

# ---- 第三步: encode ----
text = "Once upon a time, there was a little girl."
ids = tok.encode(text)

print("原文:", text)
print("原文字符数:", len(text))
print()
print("encode 输出 (token id 列表):")
print(ids)
print("token 数量:", len(ids))
print()

# 看看每个 id 对应什么文本片段
print("每个 token 长什么样:")
pieces = []
for i in ids:
    pieces.append(repr(tok.decode([i])))
print(" | ".join(pieces))
print()

# ---- 第四步: decode 还原 ----
back = tok.decode(ids)
print("decode 还原:", back)
print("和原文一致吗:", back == text)
print()

# ---- 特殊 token 会被完整保留 ----
text2 = "Hello<|endoftext|>World"
ids2 = tok.encode(text2)
print("带特殊 token 的文本:", text2)
print("ids:", ids2)
print("逐个还原:", [tok.decode([i]) for i in ids2])
print()

# ---- 压缩率: 平均每个 token 顶几个字节 ----
raw_bytes = len(text.encode("utf-8"))
print(f"压缩比: {raw_bytes} 字节 -> {len(ids)} 个 token, 平均 {raw_bytes / len(ids):.2f} 字节/token")
