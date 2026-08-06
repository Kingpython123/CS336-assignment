"""教学脚本：亲眼验证"天真地分块做 softmax"算出来的结果是错的。

用文字里那个具体例子：一行完整分数是 [2, 1, 0, 3]。
对比：
  A. 正确做法：看到全部 4 个数字再做 softmax
  B. 错误做法：只看前 2 个数字就直接做 softmax（分块时如果不做任何特殊处理，
     会天真地掉进这个坑）

跑法: uv run python scripts/naive_blocking_wrong_demo.py
"""

from __future__ import annotations

import torch

row = torch.tensor([2.0, 1.0, 0.0, 3.0])

print("完整这一行的打分:", row.tolist())
print()

# ---- A. 正确做法：一次性看到整行 ----
correct = torch.softmax(row, dim=-1)
print("A. 正确 softmax（看到全部 4 个数字）:", [f"{v:.3f}" for v in correct.tolist()])

# ---- B. 错误做法：只看前一半，天真地直接做 softmax ----
first_half = row[:2]
wrong = torch.softmax(first_half, dim=-1)
print("B. 错误 softmax（只看前 2 个数字）   :", [f"{v:.3f}" for v in wrong.tolist()])

print()
print(f"正确答案里第一个数字的占比: {correct[0].item():.3f}")
print(f"天真分块算出的第一个数字占比: {wrong[0].item():.3f}")
print(f"差了 {wrong[0].item() / correct[0].item():.2f} 倍 —— 说明直接分块做 softmax 是错的")
