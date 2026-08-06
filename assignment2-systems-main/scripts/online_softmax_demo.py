"""教学脚本：验证 online softmax——分块处理 + 每块都用 (m, l) 做修正，
最终算出的结果和"一次性看到整行"完全一样。

还是用文字里那个例子：一行完整分数是 [2, 1, 0, 3]，分成两块 [2, 1] 和 [0, 3]。

跑法: uv run python scripts/online_softmax_demo.py
"""

from __future__ import annotations

import torch

row = torch.tensor([2.0, 1.0, 0.0, 3.0])
block1 = row[:2]  # [2, 1]
block2 = row[2:]  # [0, 3]

print("完整这一行:", row.tolist())
print(f"分成两块: {block1.tolist()} 和 {block2.tolist()}")
print()

# ==================== 正确答案：一次性看到整行 ====================
correct = torch.softmax(row, dim=-1)
print("A. 正确 softmax（一次性看到整行）:", [f"{v:.4f}" for v in correct.tolist()])
print()

# ==================== online softmax：一块一块处理，边走边修正 ====================
print("B. online softmax（分块处理 + 修正）:")

# 初始状态：还没见过任何块，最大值设为负无穷（后面第一次比较时必然被覆盖），
# 总和设为 0。
m = torch.tensor(float("-inf"))
l = torch.tensor(0.0)

for i, block in enumerate([block1, block2], start=1):
    local_max = block.max()
    m_new = torch.maximum(m, local_max)

    # 修正旧总和到新基准点，再加上这一块的贡献。
    l_new = torch.exp(m - m_new) * l + torch.exp(block - m_new).sum()

    print(f"  处理第 {i} 块 {block.tolist()}：local_max={local_max.item():.2f}, "
          f"m: {m.item():.2f} -> {m_new.item():.2f}, l: {l.item():.4f} -> {l_new.item():.4f}")

    m, l = m_new, l_new

print(f"\n  扫完所有块后，最终 m={m.item():.4f}, l={l.item():.4f}")

# 最终，用扫完全部块之后的 (m, l) 去算每个数字的 softmax 占比：
# exp(x_i - m) / l
online_result = torch.exp(row - m) / l
print("  online softmax 算出的结果:              ", [f"{v:.4f}" for v in online_result.tolist()])
print()

max_diff = (online_result - correct).abs().max().item()
print(f"和正确答案的最大差异: {max_diff:.2e}")
assert torch.allclose(online_result, correct, atol=1e-6), "online softmax 算错了！"
print("验证通过：分块 + 修正机制算出的结果，和一次性算完全一致。")
