"""独立参考实现 vs adapters 实现的数值一致性验证。

目的：tests/test_grpo.py 里依赖 `tiny_train_model` 的 8 个用例，使用的是「现场随机
初始化」的 GPT2。该初始化受 transformers 版本影响（c_proj 的 scaled init 会额外消耗
随机数），导致本地初始权重与仓库快照不一致，因此那些快照无法在当前环境复现。

本脚本改用「从磁盘加载的确定性权重」(tests/fixtures/tiny-gpt2)，并手写一份完全独立、
直接按公式展开的朴素参考实现，与 adapters 里的实现比对 loss 与逐参数梯度，
以此验证 GRPO 实现的数值正确性。
"""

from __future__ import annotations

import copy

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from tests.adapters import run_grpo_train_step
from tests.common import FIXTURES_PATH


def build_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "<pad>": 0, "<eos>": 1, "<unk>": 2, "Hello": 3, "world": 4,
        "This": 5, "is": 6, "a": 7, "test": 8, "another": 9,
        "Question": 10, "Answer": 11, "Instruction": 12, "Response": 13, "###": 14,
    }
    word_tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    word_tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=word_tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )


def reward_fn(response: str, ground_truth: str) -> dict[str, float]:
    del ground_truth
    reward = {"world": 1.0, "test": 0.0, "a test": 0.5, "another test": 0.0}[response]
    return {"reward": reward, "format_reward": float(reward > 0), "answer_reward": reward}


def naive_reference_loss(
    model,
    tokenizer,
    prompts: list[str],
    responses: list[str],
    group_size: int,
    baseline: str,
    advantage_normalizer: str,
    loss_normalization: str,
    normalization_constant: int | None,
    importance_reweighting_method: str,
    old_log_probs: torch.Tensor | None,
    cliprange: float | None,
    advantage_eps: float = 1e-6,
) -> torch.Tensor:
    """完全独立的朴素实现：逐条序列、逐 token 用 Python 循环按公式累加。

    刻意不复用 adapters 里的任何函数，也不做向量化，以便作为交叉验证的基准。
    """
    # --- 手工 tokenize ---
    prompt_ids = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    output_ids = [tokenizer.encode(o, add_special_tokens=False) for o in responses]
    full_ids = [p + o for p, o in zip(prompt_ids, output_ids)]
    max_len = max(len(f) for f in full_ids)
    pad_id = tokenizer.pad_token_id

    batch_size = len(prompts)
    padded = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    for i, ids in enumerate(full_ids):
        padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    input_ids = padded[:, :-1]
    labels = padded[:, 1:]
    seq_len = max_len - 1

    # response_mask：labels[j] 对应 full[j+1]，属于 response 需满足
    # prompt_len <= j+1 < full_len
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    for i in range(batch_size):
        for j in range(seq_len):
            pos = j + 1
            mask[i, j] = (pos >= len(prompt_ids[i])) and (pos < len(full_ids[i]))

    # --- 手工算 reward 与 advantage ---
    raw = [reward_fn(r, "42")["reward"] for r in responses]
    n_groups = batch_size // group_size
    advantages: list[float] = [0.0] * batch_size
    for g in range(n_groups):
        idxs = list(range(g * group_size, (g + 1) * group_size))
        vals = [raw[i] for i in idxs]
        mu = sum(vals) / len(vals)
        centered = [v - mu for v in vals] if baseline == "mean" else list(vals)

        if advantage_normalizer == "std":
            # 无偏样本标准差（与 torch.std 默认一致）
            var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
            denom = var**0.5 + advantage_eps
            normed = [c / denom for c in centered]
        elif advantage_normalizer == "mean":
            normed = [c / (mu + advantage_eps) for c in centered]
        else:
            normed = centered
        for local, i in enumerate(idxs):
            advantages[i] = normed[local]

    # --- 手工前向，逐 token 取 log prob ---
    logits = model(input_ids).logits
    log_probs_all = torch.log_softmax(logits, dim=-1)

    per_token: list[list[torch.Tensor]] = []
    for i in range(batch_size):
        row: list[torch.Tensor] = []
        for j in range(seq_len):
            lp = log_probs_all[i, j, labels[i, j]]
            adv = advantages[i]

            if importance_reweighting_method == "none":
                row.append(-adv * lp)
            elif importance_reweighting_method == "noclip":
                w = torch.exp(lp - old_log_probs[i, j])
                row.append(-adv * w)
            elif importance_reweighting_method == "grpo":
                w = torch.exp(lp - old_log_probs[i, j])
                w_clipped = torch.clamp(w, 1.0 - cliprange, 1.0 + cliprange)
                row.append(-torch.minimum(adv * w, adv * w_clipped))
            elif importance_reweighting_method == "gspo":
                # 序列级几何平均权重，只在 response token 上取平均
                total = 0.0
                count = 0
                for t in range(seq_len):
                    if mask[i, t]:
                        total = total + (log_probs_all[i, t, labels[i, t]] - old_log_probs[i, t])
                        count += 1
                s = torch.exp(total / max(count, 1))
                s_clipped = torch.clamp(s, 1.0 - cliprange, 1.0 + cliprange)
                row.append(-torch.minimum(adv * s, adv * s_clipped))
            else:
                raise ValueError(importance_reweighting_method)
        per_token.append(row)

    # --- 手工聚合 + 梯度累积缩放 ---
    grad_accum_steps = 2
    microbatch_size = batch_size // grad_accum_steps
    total = torch.zeros(())

    for start in range(0, batch_size, microbatch_size):
        idxs = list(range(start, start + microbatch_size))
        if loss_normalization == "sequence":
            seq_losses = []
            for i in idxs:
                s = torch.zeros(())
                cnt = 0
                for j in range(seq_len):
                    if mask[i, j]:
                        s = s + per_token[i][j]
                        cnt += 1
                seq_losses.append(s / max(cnt, 1))
            mb_loss = sum(seq_losses) / len(seq_losses)
            mb_loss = mb_loss * (len(idxs) / batch_size)
        else:
            s = torch.zeros(())
            for i in idxs:
                for j in range(seq_len):
                    if mask[i, j]:
                        s = s + per_token[i][j]
            mb_loss = s / normalization_constant
        total = total + mb_loss

    return total


CONFIGS = [
    ("standard_on_policy", dict(baseline="mean", advantage_normalizer="std",
                                loss_normalization="sequence", normalization_constant=None,
                                importance_reweighting_method="none", cliprange=None)),
    ("grpo_constant", dict(baseline="mean", advantage_normalizer="std",
                           loss_normalization="constant", normalization_constant=32,
                           importance_reweighting_method="none", cliprange=None)),
    ("dr_grpo", dict(baseline="mean", advantage_normalizer="none",
                     loss_normalization="constant", normalization_constant=32,
                     importance_reweighting_method="none", cliprange=None)),
    ("rft", dict(baseline="none", advantage_normalizer="none",
                 loss_normalization="constant", normalization_constant=32,
                 importance_reweighting_method="none", cliprange=None)),
    ("maxrl", dict(baseline="mean", advantage_normalizer="mean",
                   loss_normalization="constant", normalization_constant=32,
                   importance_reweighting_method="none", cliprange=None)),
    ("offpolicy_noclip", dict(baseline="mean", advantage_normalizer="std",
                              loss_normalization="sequence", normalization_constant=None,
                              importance_reweighting_method="noclip", cliprange=0.1)),
    ("offpolicy_grpo_clip", dict(baseline="mean", advantage_normalizer="std",
                                 loss_normalization="sequence", normalization_constant=None,
                                 importance_reweighting_method="grpo", cliprange=0.1)),
    ("offpolicy_gspo", dict(baseline="mean", advantage_normalizer="std",
                            loss_normalization="sequence", normalization_constant=None,
                            importance_reweighting_method="gspo", cliprange=0.1)),
]


def main() -> None:
    tokenizer = build_tokenizer()
    prompts = ["Hello", "Hello", "This is", "This is"]
    responses = ["world", "test", "a test", "another test"]
    ground_truths = ["42"] * 4
    seq_len = max(
        len(tokenizer.encode(p, add_special_tokens=False))
        + len(tokenizer.encode(r, add_special_tokens=False))
        for p, r in zip(prompts, responses)
    ) - 1

    print(f"{'config':22s} {'loss_adapter':>14s} {'loss_reference':>15s} "
          f"{'loss_diff':>11s} {'max_grad_diff':>14s}  verdict")
    print("-" * 100)

    all_ok = True
    for name, cfg in CONFIGS:
        old_log_probs = None
        if cfg["importance_reweighting_method"] != "none":
            old_log_probs = torch.linspace(-1.5, 0.5, steps=4 * seq_len).reshape(4, seq_len)

        # ---- adapters 实现（不裁剪梯度，便于直接比较原始梯度）----
        # 注意：tiny-gpt2 的 config 里 dropout=0.1，必须关掉，否则两次 forward
        # 的 dropout mask 不同，无法做数值比对。
        model_a = AutoModelForCausalLM.from_pretrained(
            FIXTURES_PATH / "tiny-gpt2",
            attn_pdrop=0.0,
            embd_pdrop=0.0,
            resid_pdrop=0.0,
        )
        model_a.train()
        optimizer_a = torch.optim.SGD(model_a.parameters(), lr=0.0)  # lr=0，保证参数不变
        grads_a: dict[str, torch.Tensor] = {}
        original_step = optimizer_a.step

        def capture_step():
            for n, p in model_a.named_parameters():
                grads_a[n] = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            original_step()

        optimizer_a.step = capture_step

        loss_a, _ = run_grpo_train_step(
            model=model_a,
            tokenizer=tokenizer,
            optimizer=optimizer_a,
            gradient_accumulation_steps=2,
            max_grad_norm=None,
            reward_fn=reward_fn,
            repeated_prompts=prompts,
            rollout_responses=responses,
            repeated_ground_truths=ground_truths,
            group_size=2,
            old_log_probs=old_log_probs,
            **cfg,
        )

        # ---- 独立参考实现 ----
        model_b = AutoModelForCausalLM.from_pretrained(
            FIXTURES_PATH / "tiny-gpt2",
            attn_pdrop=0.0,
            embd_pdrop=0.0,
            resid_pdrop=0.0,
        )
        model_b.train()
        model_b.zero_grad(set_to_none=True)
        loss_b = naive_reference_loss(
            model=model_b,
            tokenizer=tokenizer,
            prompts=prompts,
            responses=responses,
            group_size=2,
            old_log_probs=old_log_probs,
            **cfg,
        )
        loss_b.backward()
        grads_b = {
            n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in model_b.named_parameters()
        }

        loss_diff = abs(float(loss_a.detach()) - float(loss_b.detach()))
        max_grad_diff = max(
            float((grads_a[n] - grads_b[n]).abs().max()) for n in grads_b
        )
        ok = loss_diff < 1e-6 and max_grad_diff < 1e-6
        all_ok = all_ok and ok
        print(f"{name:22s} {float(loss_a.detach()):14.8f} {float(loss_b.detach()):15.8f} "
              f"{loss_diff:11.2e} {max_grad_diff:14.2e}  {'OK' if ok else 'MISMATCH'}")

    print("-" * 100)
    print("ALL MATCH" if all_ok else "SOME MISMATCH")


if __name__ == "__main__":
    main()
