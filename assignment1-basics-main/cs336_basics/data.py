"""训练数据采样, 以及 checkpoint 的保存/加载。"""

import numpy as np
import torch


def get_batch(dataset, batch_size, context_length, device):
    """从一整条 token id 序列里随机采样一批训练样本。

    dataset:        一维 numpy 数组, 整个语料编码后的 token id(可能有上亿个)
    batch_size:     一批取几条样本
    context_length: 每条样本多长
    device:         放到哪个设备上("cpu" 或 "cuda:0")

    返回 (x, y) 两个形状都是 (batch_size, context_length) 的张量:
        x 是输入, y 是"把 x 整体往后挪一位"的结果, 也就是每个位置的正确答案。

    为什么 y 是 x 往后挪一位:
        语言模型的任务是"预测下一个 token"。如果
            x = [The, cat, sat]
            y = [cat, sat, on]
        那么看到 "The" 要预测 "cat", 看到 "The cat" 要预测 "sat", 以此类推。
        一条长度为 context_length 的样本, 同时提供了 context_length 个训练信号。
    """
    # 起始位置最多能取到哪: 要保证从 start 开始还能取出 context_length+1 个 token
    # (x 用 context_length 个, y 需要再往后多一个)
    max_start = len(dataset) - context_length

    # 随机挑 batch_size 个起始位置, 范围是 [0, max_start), 即 0 到 max_start-1
    starts = np.random.randint(0, max_start, size=batch_size)

    # 逐条截取
    x_list = []
    y_list = []
    for start in starts:
        x_list.append(dataset[start : start + context_length])
        y_list.append(dataset[start + 1 : start + context_length + 1])

    # 先用 np.array 堆成二维数组, 再转成 PyTorch 张量。
    # dtype=torch.long: token id 必须是整数类型, 后面 Embedding 查表要用它当下标。
    x = torch.tensor(np.array(x_list), dtype=torch.long, device=device)
    y = torch.tensor(np.array(y_list), dtype=torch.long, device=device)

    return x, y


def save_checkpoint(model, optimizer, iteration, out):
    """把训练进度存到磁盘。

    model:     要保存的模型
    optimizer: 要保存的优化器
    iteration: 已经训练了多少步
    out:       文件路径, 或者一个已打开的文件对象

    为什么要存优化器状态而不只是模型权重:
        AdamW 为每个参数维护了 m、v 两个滑动平均。如果只存模型权重,
        恢复训练时这些统计量重新从 0 开始, 相当于优化器"失忆",
        前几步的更新会不准, 训练曲线会出现一个明显的抖动。
    """
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(checkpoint, out)


def load_checkpoint(src, model, optimizer):
    """从磁盘恢复训练进度, 返回之前保存的迭代步数。

    src:       文件路径, 或者一个已打开的文件对象
    model:     要把权重恢复进去的模型(会被原地修改)
    optimizer: 要把状态恢复进去的优化器(会被原地修改)
    """
    checkpoint = torch.load(src, weights_only=False)

    # load_state_dict 是原地恢复: 把存下来的数值填回这个模型/优化器里
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    return checkpoint["iteration"]
