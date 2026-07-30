# CS336 Assignment 1: 从零实现 BPE Tokenizer 与 Transformer 语言模型

斯坦福 [CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/) 第一次作业的完整实现。
所有组件都从零手写,不使用 `torch.nn` 里现成的 `Linear`、`Embedding`、`LayerNorm`、
`MultiheadAttention`、`CrossEntropyLoss`、`AdamW`,也不使用 `einops` / `einsum`。

作业原始说明见 [cs336_assignment1_basics.pdf](./cs336_assignment1_basics.pdf)。

## 训练成果

在 TinyStories 数据集上训练了一个 22.7 M 参数的模型,单张 RTX 3060 Laptop (6 GB) 上 28 分钟:

| 指标 | 数值 |
|---|---|
| 参数量 | 22.70 M |
| 训练步数 | 5000 (4096 万 token) |
| 训练吞吐 | 24,400 tok/s |
| 墙上时钟时间 | 1689 秒 |
| 最终训练损失 | 1.620 |
| 最终验证损失 | **1.728** (困惑度 5.63) |

验证损失全程单调下降,训练/验证差距仅 0.108,没有出现过拟合。
完整曲线数据见 [results/tinystories/log.csv](./results/tinystories/log.csv),
生成样例和采样参数对比见 [results/tinystories/samples.md](./results/tinystories/samples.md)。

模型生成的故事片段:

> Once upon a time, there was a little girl named Lily. She loved to play in her garden.
> One sunny day, she went to the garden to pick flowers. She saw a big, red apple.
>
> Lily picked the apple and took a bite. It was so sweet and juicy. She shared it with
> her friends. They all loved it and said it was yummy.

## 已实现的模块

### BPE Tokenizer

| 文件 | 内容 |
|---|---|
| `cs336_basics/train_bpe.py` | 字节级 BPE 训练。GPT-2 预分词正则、特殊 token 切分、增量维护 pair 频率索引(`pair_counts` + `pair_to_words`),每次合并只更新受影响的 word 而不重新扫描全部语料 |
| `cs336_basics/tokenizer.py` | `encode` / `decode` / `encode_iterable`。pre-token 级缓存、按 rank 顺序应用合并规则、流式编码时只在空白边界切断以保证与整体编码结果一致 |

### Transformer 架构

`cs336_basics/model.py` 里从零实现:

- `Linear`、`Embedding` —— 手写参数与截断正态初始化
- `RMSNorm` —— 含 float32 上采以避免平方求和溢出
- `SiLU`、`SwiGLU` —— 门控前馈网络
- `softmax` —— 减最大值的数值稳定实现
- `RotaryPositionalEmbedding` (RoPE) —— 预计算 cos/sin 表存为 buffer
- `scaled_dot_product_attention` —— 带因果 mask
- `MultiHeadSelfAttention` —— 单次大矩阵乘后切分多头
- `TransformerBlock` —— pre-norm 结构
- `TransformerLM` —— 完整的 decoder-only 模型

### 训练组件

| 文件 | 内容 |
|---|---|
| `cs336_basics/nn_utils.py` | `cross_entropy`(数值稳定)、`gradient_clipping`(全局 L2 范数裁剪) |
| `cs336_basics/optimizer.py` | `AdamW`(含偏差修正与解耦权重衰减)、`get_lr_cosine_schedule`(线性预热 + 余弦退火) |
| `cs336_basics/data.py` | `get_batch`(随机窗口采样)、`save_checkpoint` / `load_checkpoint` |

### 端到端脚本

| 文件 | 内容 |
|---|---|
| `cs336_basics/prepare_data.py` | 训练 tokenizer + 把语料流式编码成 `uint16` 的 `.npy`。分块切在 `<|endoftext|>` 边界,保证编码结果与整体编码逐 token 一致 |
| `cs336_basics/train.py` | 完整训练循环。超参数全走命令行、`np.memmap` 加载数据、周期性评估验证损失、CSV 记录(同时记步数和墙上时钟时间)、断点续训 |
| `cs336_basics/decoding.py` | 自回归生成。温度缩放 + top-p 核采样、上下文窗口截断、遇到 `<|endoftext|>` 停止 |

## 复现步骤

### 1. 环境

用 [uv](https://github.com/astral-sh/uv#installation) 管理依赖:

```sh
uv sync
```

**关于 GPU:** `pyproject.toml` 里已把 `torch` 指向 PyTorch 官方的 cu128 仓库
(PyPI 上 Windows/macOS 平台的 torch 轮子是 CPU-only 的)。需要 NVIDIA 驱动 527.41 以上。
只想用 CPU 的话,把 `pyproject.toml` 里 `[[tool.uv.index]]` 和 `[tool.uv.sources]` 两段删掉即可。

验证 GPU 可用:

```sh
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 2. 下载数据

```powershell
curl.exe -L -o data_raw/TinyStoriesV2-GPT4-train.txt "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"
curl.exe -L -o data_raw/TinyStoriesV2-GPT4-valid.txt "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
```

### 3. 训练 tokenizer 并编码数据

```sh
uv run python -m cs336_basics.prepare_data \
    --train_path data_raw/TinyStoriesV2-GPT4-train.txt \
    --valid_path data_raw/TinyStoriesV2-GPT4-valid.txt \
    --output_dir data \
    --vocab_size 10000 \
    --tokenizer_sample_mb 20 \
    --limit_mb 100
```

`--tokenizer_sample_mb` 只用语料开头的一小段训 BPE(合并规则很快饱和),
`--limit_mb` 限制编码量。上面这组参数产出 2548 万训练 token,压缩率 4.11 字节/token。

### 4. 训练模型

```sh
uv run python -m cs336_basics.train --out_dir runs/tinystories
```

默认就是上面成果表里那套配置。断点续训加 `--resume runs/tinystories/step_3000.pt`。

### 5. 生成文本

```sh
uv run python -m cs336_basics.decoding \
    --run_dir runs/tinystories \
    --prompt "Once upon a time" \
    --temperature 0.8 --top_p 0.95
```

### 6. 跑单元测试

```sh
uv run pytest
```

## 实现上的一些选择

**刻意只用最基础的张量操作。** 全部用 `@`、`transpose`、`reshape`、切片实现,不用 `einsum` 或
`einops`。代码会长一些,但每一步的形状变化都能直接对照公式读出来。

**避开 Python 的高阶写法。** 不用列表推导式、`lambda`、`zip`、`enumerate`,统一用显式的
`for` / `while` 加索引。目的是让每一行都只做一件事,便于逐行推演。

**注释解释"为什么"而不只是"做什么"。** 例如为什么 RMSNorm 要上采到 float32、为什么注意力
分数要除以 `sqrt(d_k)`、为什么梯度裁剪必须夹在 `backward()` 和 `step()` 之间。

## 目录结构

```
cs336_basics/
├── train_bpe.py      BPE tokenizer 训练
├── tokenizer.py      encode / decode / encode_iterable
├── model.py          Transformer 全部组件
├── nn_utils.py       交叉熵、梯度裁剪
├── optimizer.py      AdamW、余弦学习率调度
├── data.py           批采样、checkpoint
├── prepare_data.py   数据准备脚本
├── train.py          训练脚本
└── decoding.py       文本生成脚本

results/tinystories/  实验记录(损失曲线、配置、生成样例)
tests/                作业提供的单元测试 + adapters.py 胶水层
```

`data/` 和 `runs/` 已在 `.gitignore` 中排除(编码后的数据 79 MB,checkpoint 每个 260 MB),
都可以用上面的脚本重新生成。
