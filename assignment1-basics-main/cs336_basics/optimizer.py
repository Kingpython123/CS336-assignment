"""AdamW 优化器和余弦学习率调度。

AdamW 按 assignment 里的伪代码实现(注意各步的顺序):
    α_t ← α · sqrt(1 - β2^t) / (1 - β1^t)     计算这一步的有效学习率
    θ   ← θ - α·λ·θ                            应用 weight decay
    m   ← β1·m + (1 - β1)·g                    更新一阶矩(梯度的滑动平均)
    v   ← β2·v + (1 - β2)·g²                   更新二阶矩(梯度平方的滑动平均)
    θ   ← θ - α_t · m / (sqrt(v) + ε)          真正更新参数
"""

import math

import torch


class AdamW(torch.optim.Optimizer):
    """AdamW 优化器。

    直观理解 Adam 做的事:
    - m 是"梯度的滑动平均", 相当于给更新方向加了惯性(动量), 抵消单个 batch 的噪声。
    - v 是"梯度平方的滑动平均", 用来衡量每个参数梯度的大小。
      更新时除以 sqrt(v), 效果是: 梯度一直很大的参数, 步子迈小一点;
      梯度一直很小的参数, 步子迈大一点。也就是"每个参数自适应学习率"。
    - weight decay 是每步都把参数往 0 拉一点, 起正则化作用, 防止过拟合。
      AdamW 的 "W" 就指它把 weight decay 和梯度更新解耦(不混进 m/v 的统计里)。
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        # defaults 是一个字典, 存这些超参数的默认值。
        # 父类 Optimizer 会把它们塞进 self.param_groups, 供 step() 里读取。
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    def step(self, closure=None):
        """执行一步参数更新。训练循环里每次 loss.backward() 之后调用它。"""
        loss = None
        if closure is not None:
            loss = closure()

        # param_groups 是"参数组"的列表。通常只有一组, 但也可以给不同层设不同学习率。
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                # 没有梯度的参数(比如被冻结的)直接跳过
                if p.grad is None:
                    continue

                grad = p.grad

                # self.state 是父类提供的字典: 参数对象 -> 该参数的状态字典。
                # AdamW 需要为每个参数单独记住 m、v 和步数 t。
                state = self.state[p]

                # 第一次遇到这个参数时初始化它的状态
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                state["t"] = state["t"] + 1
                t = state["t"]
                m = state["m"]
                v = state["v"]

                # ---- 计算这一步的有效学习率 ----
                # 因为 m、v 从 0 开始, 前几步会偏小(偏向0), 这个系数是在做"偏差修正"。
                # t 越大, 这个系数越接近 1, 修正效果逐渐消失。
                alpha_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)

                # 下面直接改参数的数值, 不需要 PyTorch 记录计算图, 所以用 no_grad。
                with torch.no_grad():
                    # ---- 应用 weight decay: 把参数往 0 拉一点 ----
                    p.add_(p, alpha=-lr * weight_decay)  # 等价于 p = p - lr*weight_decay*p

                    # ---- 更新一阶矩 m 和二阶矩 v ----
                    # mul_ 和 add_ 末尾有下划线, 都是原地修改, 避免额外分配内存。
                    m.mul_(beta1).add_(grad, alpha=1 - beta1)  # m = beta1*m + (1-beta1)*grad
                    v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)  # v = beta2*v + (1-beta2)*grad²

                    # ---- 真正更新参数 ----
                    update = m / (torch.sqrt(v) + eps)
                    p.add_(update, alpha=-alpha_t)  # p = p - alpha_t * update

        return loss


def get_lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters):
    """带线性预热的余弦学习率调度, 返回第 it 步该用的学习率。

    分三个阶段:
    1. 预热(it < warmup_iters): 学习率从 0 线性增长到 max_learning_rate。
       为什么需要预热: 训练刚开始时权重是随机的, 梯度方向不可靠,
       一上来就用大学习率容易把模型带偏, 所以先小步慢走。
    2. 余弦退火(warmup_iters <= it <= cosine_cycle_iters):
       学习率按余弦曲线从 max 平滑下降到 min。
       为什么要衰减: 训练后期接近最优点, 步子太大会在最优点附近反复越过,
       减小学习率才能稳定收敛。余弦形状比直线下降更平滑, 效果通常更好。
    3. 收尾(it > cosine_cycle_iters): 保持在 min_learning_rate 不变。
    """
    # ---- 阶段1: 线性预热 ----
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters

    # ---- 阶段2: 余弦退火 ----
    if it <= cosine_cycle_iters:
        # progress 从 0 逐渐涨到 1
        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)

        # cos 从 cos(0)=1 降到 cos(pi)=-1, 所以 (1+cos)/2 从 1 平滑降到 0
        cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))

        return min_learning_rate + cosine_factor * (max_learning_rate - min_learning_rate)

    # ---- 阶段3: 保持最小学习率 ----
    return min_learning_rate
