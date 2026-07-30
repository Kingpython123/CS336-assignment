"""训练用到的辅助函数: 交叉熵损失、梯度裁剪。

刻意只用最基础的张量操作和普通 for 循环, 方便逐行理解。
"""

import torch


def cross_entropy(logits, targets):
    """交叉熵损失。

    logits:  (batch, vocab_size)  模型输出的未归一化分数
    targets: (batch,)             每个样本正确答案的下标

    返回一个标量: 整个 batch 的平均损失。

    公式推导:
        标准交叉熵 = -log( softmax(logits)[正确答案] )
                  = -log( exp(l_target) / Σ exp(l_j) )
                  = -l_target + log( Σ exp(l_j) )

    直接算 exp 会溢出(和 softmax 一样的问题), 所以同样先减去每行的最大值。
    """
    # ---- 数值稳定: 每行减去该行的最大值 ----
    # 减最大值不改变交叉熵的结果, 但能保证 exp 的输入都 <= 0, 不会溢出。
    max_logits = logits.max(dim=-1, keepdim=True).values
    shifted = logits - max_logits

    # ---- log( Σ exp(l_j) ) 这一项 ----
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1))

    # ---- 取出每一行"正确答案"那个位置的分数 ----
    # batch_indices 是 [0, 1, 2, ..., batch-1], targets 是每行正确答案的列下标。
    # 两个一维张量一起当索引, 表示"第0行取targets[0]列, 第1行取targets[1]列, ..."
    batch_size = logits.shape[0]
    batch_indices = torch.arange(batch_size, device=logits.device)
    target_logits = shifted[batch_indices, targets]

    # ---- 每个样本的损失, 再求平均 ----
    losses = log_sum_exp - target_logits
    return losses.mean()


def gradient_clipping(parameters, max_l2_norm):
    """梯度裁剪: 如果所有梯度合起来的 L2 范数超过上限, 就按比例缩小。

    parameters:  一批参数(可迭代对象)
    max_l2_norm: 允许的最大范数

    直接原地修改 parameters 里每个参数的 .grad, 不返回值。

    为什么需要: 训练中偶尔会出现某个 batch 让梯度突然变得极大(梯度爆炸),
    一步就把权重更新到很离谱的地方, 训练崩掉。裁剪相当于给每步更新设一个
    "速度上限": 方向保持不变, 只把长度压回到上限以内。
    """
    # ---- 收集所有真正有梯度的参数 ----
    # 有些参数被冻结了(requires_grad=False), 它们的 .grad 是 None, 要跳过。
    grads = []
    for p in parameters:
        if p.grad is not None:
            grads.append(p.grad)

    if len(grads) == 0:
        return

    # ---- 计算所有梯度合在一起的 L2 范数 ----
    # L2 范数 = sqrt(所有元素的平方和), 这里把全部参数的梯度当成一个大向量看。
    total_squared = 0.0
    for g in grads:
        total_squared = total_squared + (g * g).sum()
    total_norm = torch.sqrt(total_squared)

    # ---- 超过上限才缩放 ----
    if total_norm > max_l2_norm:
        # 加一个很小的数防止除以 0
        scale = max_l2_norm / (total_norm + 1e-6)
        for g in grads:
            # mul_ 末尾有下划线, 表示原地修改(直接改 .grad 本身)
            g.mul_(scale)
