"""第 1 步动手实验：观察 r1_zero_reward_fn 的实际打分行为。

不需要 GPU，也不需要加载模型，纯粹喂字符串看打分。
"""

import json

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn


def show(title: str, response: str, ground_truth: str, fn=r1_zero_reward_fn) -> None:
    result = fn(response, ground_truth)
    printable = response.replace("\n", "\\n")
    if len(printable) > 62:
        printable = printable[:59] + "..."
    print(
        f"  format={result['format_reward']:.0f} "
        f"answer={result['answer_reward']:.0f} "
        f"reward={result['reward']:.0f}   {title}"
    )
    print(f"                                 response: {printable}")


GT = "72"

print("=" * 78)
print("A. 一条真实的 GSM8K 训练样本长什么样")
print("=" * 78)
with open("data/gsm8k/train.jsonl", encoding="utf-8") as f:
    example = json.loads(f.readline())
print("question:", example["question"])
print("answer  :", example["answer"].replace("\n", "\\n"))
# ground truth 形如 "{推理过程} #### {答案}"，取 #### 之后并去空白
parsed_gt = example["answer"].split("####")[-1].strip()
print(f'=> split("####")[-1].strip() = {parsed_gt!r}   ← 这才是喂给 reward_fn 的 ground_truth')

print()
print("=" * 78)
print("B. r1_zero_reward_fn 的打分行为（ground_truth = '72'）")
print("=" * 78)

show(
    "格式正确 + 答案正确",
    " reasoning here </think> <answer> 72 </answer>",
    GT,
)
show(
    "格式正确 + 答案错误 → reward 仍为 0（不给格式分，防 reward hacking）",
    " reasoning here </think> <answer> 71 </answer>",
    GT,
)
show(
    "答案等价写法：带 \\boxed 也能解析",
    " reasoning here </think> <answer> \\boxed{72} </answer>",
    GT,
)
show(
    "答案等价写法：72.0",
    " reasoning here </think> <answer> 72.0 </answer>",
    GT,
)
show(
    "答案等价写法：带千分位逗号",
    " reasoning here </think> <answer> 1,000 </answer>",
    "1000",
)

print()
print("  ---- 以下是格式不合规的情况，reward 直接为 0 ----")
show(
    "完全没有标签（模型只输出了一个数）",
    "The answer is 72.",
    GT,
)
show(
    "少了 </think>，只有 answer 标签",
    " reasoning here <answer> 72 </answer>",
    GT,
)
show(
    "陷阱：'</think><answer>' 之间少一个空格 → 格式判定失败！",
    " reasoning here </think><answer> 72 </answer>",
    GT,
)
show(
    "陷阱：只闭合了 think，忘了写 answer 闭合标签",
    " reasoning here </think> <answer> 72",
    GT,
)

print()
print("=" * 78)
print("C. 对照：question_only_reward_fn 找的是 \\boxed{}，不看 think/answer 标签")
print("=" * 78)
show(
    "boxed 存在 → 可解析",
    "Natalia sold 48+24 = 72 clips. The answer is \\boxed{72}.",
    GT,
    fn=question_only_reward_fn,
)
show(
    "没有 boxed → 解析失败，format=0",
    "Natalia sold 48+24 = 72 clips altogether.",
    GT,
    fn=question_only_reward_fn,
)

print()
print("结论：reward == answer_reward，format_reward 仅用于日志监控。")
print("      格式判定是严格的字符串匹配，'</think> <answer>' 中间的空格不能少。")
