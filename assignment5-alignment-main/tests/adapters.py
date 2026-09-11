from __future__ import annotations

import os
from typing import Any, Callable, Literal

import torch
from torch import Tensor
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase



def run_tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """Tokenize the prompt and output strings, and construct a mask aligned with
    labels that is 1 for response tokens and 0 for other tokens (prompt or padding).

    Args:
        prompt_strs: list[str]
            List of prompt strings.
        output_strs: list[str]
            List of output strings.
        tokenizer: PreTrainedTokenizer
            Tokenizer to use for tokenization.

    Returns:
        dict[str, torch.Tensor].
            Let prompt_and_output_lens be a list containing the lengths of the
            concatenated tokenized prompt and output strings. Then the returned
            dictionary should have the following keys:

            input_ids
                torch.Tensor of shape
                (batch_size, max(prompt_and_output_lens) - 1): the tokenized
                prompt and output strings, with the final token sliced off.
            labels
                torch.Tensor of shape
                (batch_size, max(prompt_and_output_lens) - 1): shifted input
                ids, i.e., the input ids without the first token.
            response_mask
                torch.Tensor of shape
                (batch_size, max(prompt_and_output_lens) - 1): a mask aligned
                with labels, with value 1 where the corresponding label token
                is part of the response and 0 otherwise.
    """
    # 分别对 prompt 和 output 做 tokenize（不加特殊token），再拼接成完整序列。
    prompt_ids_list = [tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs]
    output_ids_list = [tokenizer.encode(o, add_special_tokens=False) for o in output_strs]
    full_ids_list = [p + o for p, o in zip(prompt_ids_list, output_ids_list)]

    prompt_lens = [len(p) for p in prompt_ids_list]
    full_lens = [len(f) for f in full_ids_list]
    max_len = max(full_lens)
    batch_size = len(prompt_strs)

    pad_id = tokenizer.pad_token_id

    # 先把每个 (prompt+output) 序列 pad 到统一的 max_len，再统一切片得到
    # input_ids（去掉最后一个token）和 labels（去掉第一个token）。
    padded = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    for i, full_ids in enumerate(full_ids_list):
        padded[i, : full_lens[i]] = torch.tensor(full_ids, dtype=torch.long)

    input_ids = padded[:, :-1]
    labels = padded[:, 1:]

    # labels 的第 j 列对应原始拼接序列里下标 j+1 的 token。
    # 该 token 属于 response，当且仅当 prompt_len <= j+1 < full_len（真实 token，且不在 prompt 内）。
    seq_len = max_len - 1
    label_positions = torch.arange(1, seq_len + 1).unsqueeze(0)  # (1, seq_len)
    prompt_lens_t = torch.tensor(prompt_lens, dtype=torch.long).unsqueeze(1)  # (batch_size, 1)
    full_lens_t = torch.tensor(full_lens, dtype=torch.long).unsqueeze(1)  # (batch_size, 1)
    response_mask = (label_positions >= prompt_lens_t) & (label_positions < full_lens_t)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }


def run_get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    """Get per-token conditional log-probabilities (given the previous tokens)
    from a causal language model, and optionally the entropy of the model's
    next-token distribution.

    Args:
        model: PreTrainedModel
            HuggingFace model used for scoring (placed on the correct device
            and in inference mode if gradients should not be computed).
        input_ids: torch.Tensor
            shape (batch_size, sequence_length), concatenated prompt + response
            tokens as produced by your tokenization method.
        labels: torch.Tensor
            shape (batch_size, sequence_length), labels as produced by your
            tokenization method.
        return_token_entropy: bool
            If True, also return per-token entropy.

    Returns:
        dict[str, torch.Tensor].
            "log_probs"
                shape (batch_size, sequence_length), conditional
                log-probabilities log p_(theta)(x_t | x_(<t)).
            "token_entropy"
                optional, shape (batch_size, sequence_length), per-token
                entropy for each position (present only if
                return_token_entropy=True).
    """
    logits = model(input_ids).logits  # (batch_size, seq_len, vocab_size)
    log_probs_all = torch.log_softmax(logits, dim=-1)  # (batch_size, seq_len, vocab_size)

    # 取出 labels 对应真实 token 的 log-prob： log p_theta(x_t | x_<t)
    log_probs = torch.gather(log_probs_all, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    result = {"log_probs": log_probs}

    if return_token_entropy:
        # H_t = -sum_v p_v * log(p_v)，用 log_softmax 的输出直接算，数值稳定。
        probs_all = torch.exp(log_probs_all)
        token_entropy = -(probs_all * log_probs_all).sum(dim=-1)
        result["token_entropy"] = token_entropy

    return result


def run_compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute rewards for a list of rollout responses, along with metadata for
    the reward components.

    Args:
        reward_fn: Callable[[str, str], dict[str, float]]
            Scores the rollout responses against the ground truths, producing
            a dict with keys "reward", "format_reward", and "answer_reward".
        rollout_responses: list[str]
            Rollouts from the policy. The length of this list is
            rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str]
            The ground truths for the examples. The length of this list is
            rollout_batch_size, because the ground truth for each example is
            repeated group_size times.

    Returns:
        tuple[torch.Tensor, dict[str, float]].
            raw_rewards
                shape (rollout_batch_size,). Unnormalized rewards for each
                rollout response.
            metadata
                Reward statistics to log. At minimum, include the mean total
                and format rewards over the rollout batch.
    """
    rewards = []
    format_rewards = []
    answer_rewards = []
    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        result = reward_fn(response, ground_truth)
        rewards.append(result["reward"])
        format_rewards.append(result["format_reward"])
        answer_rewards.append(result["answer_reward"])

    raw_rewards = torch.tensor(rewards, dtype=torch.float32)

    metadata = {
        "mean_reward": float(sum(rewards) / len(rewards)),
        "mean_format_reward": float(sum(format_rewards) / len(format_rewards)),
        "mean_answer_reward": float(sum(answer_rewards) / len(answer_rewards)),
    }

    return raw_rewards, metadata


def run_compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute advantages by applying the requested baseline and normalization
    within each group.

    Args:
        raw_rewards: torch.Tensor
            shape (rollout_batch_size,). Unnormalized rewards for each rollout
            response, where rollout_batch_size = n_prompts_per_rollout_batch *
            group_size.
        group_size: int
            Number of responses per question (group).
        baseline: Literal["mean", "none"]
            For this problem, support mean, which subtracts the per-group mean
            reward. Later, none will mean no baseline subtraction.
        advantage_eps: float
            Small constant to avoid division by zero in normalization.
        advantage_normalizer: Literal["std", "none", "mean"]
            For this problem, support std, which divides by the per-group
            standard deviation. Later, none will mean no normalization and
            mean will mean divide by the per-group mean reward.

    Returns:
        tuple[torch.Tensor, dict[str, float]].
            advantages
                shape (rollout_batch_size,). Group-normalized rewards for each
                rollout response.
            metadata
                your choice of other statistics to log (e.g. mean, std, max/min
                of rewards).
    """
    rollout_batch_size = raw_rewards.shape[0]
    if rollout_batch_size % group_size != 0:
        raise ValueError(
            f"rollout_batch_size ({rollout_batch_size}) must be divisible by group_size ({group_size})."
        )

    # reshape 成 (n_prompts, group_size)，在 group 维度上做统计。
    grouped = raw_rewards.view(-1, group_size)
    group_means = grouped.mean(dim=1, keepdim=True)  # μ_i

    if baseline == "mean":
        centered = grouped - group_means
    elif baseline == "none":
        centered = grouped
    else:
        raise NotImplementedError(f"Unsupported baseline: {baseline}")

    if advantage_normalizer == "std":
        # torch.std 默认使用无偏估计（除以 group_size - 1），作业要求保持该默认行为。
        group_stds = grouped.std(dim=1, keepdim=True)
        advantages = centered / (group_stds + advantage_eps)
    elif advantage_normalizer == "mean":
        # MaxRL：除以组均值，难题（μ_i 小）会被放大权重。
        advantages = centered / (group_means + advantage_eps)
    elif advantage_normalizer == "none":
        advantages = centered
    else:
        raise NotImplementedError(f"Unsupported advantage_normalizer: {advantage_normalizer}")

    advantages = advantages.reshape(-1)

    metadata = {
        "reward_mean": float(raw_rewards.mean()),
        "reward_std": float(raw_rewards.std()),
        "reward_max": float(raw_rewards.max()),
        "reward_min": float(raw_rewards.min()),
        "group_mean_reward_mean": float(group_means.mean()),
        "advantage_mean": float(advantages.mean()),
        "advantage_std": float(advantages.std()),
    }

    return advantages, metadata


def run_compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the policy-gradient loss at every token, where
    raw_rewards_or_advantages is either the raw reward or an
    already-normalized advantage.

    Args:
        raw_rewards_or_advantages: torch.Tensor
            Shape (batch_size,) or (batch_size, 1), scalar reward/advantage for
            each rollout response.
        policy_log_probs: torch.Tensor
            Shape (batch_size, sequence_length), logprobs for each token.
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style
            token-level reweighting and clipping; "gspo": do GSPO-style
            sequence-level reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        response_mask: torch.Tensor | None = None
            Optional shape (batch_size, sequence_length) mask over response
            tokens. Required for GSPO implementations that average the
            sequence-level log-ratio over response tokens only.

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]].
            per_token_policy_gradient_loss
                Shape (batch_size, sequence_length), the per-token
                policy-gradient loss (to be aggregated across the batch and
                sequence dimensions in the training loop).
            metadata
                Statistics from the underlying loss call, such as
                clip-fraction components.
    """
    # 统一 advantage 形状为 (batch_size, 1)，便于广播到 (batch_size, seq_len)。
    advantages = raw_rewards_or_advantages
    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(-1)

    metadata: dict[str, torch.Tensor] = {}

    if importance_reweighting_method == "none":
        # on-policy: loss = -A * log π_θ，求导即得 REINFORCE/GRPO 策略梯度。
        per_token_loss = -advantages * policy_log_probs
        return per_token_loss, metadata

    if old_log_probs is None:
        raise ValueError(
            f"old_log_probs is required when importance_reweighting_method="
            f"{importance_reweighting_method!r}."
        )

    if importance_reweighting_method == "noclip":
        # token 级重要性权重，不做 clip：loss = -A * w_t
        # ∇w_t = w_t * ∇log π_θ，因此求导后得到 token 级重要性加权的策略梯度。
        ratio = torch.exp(policy_log_probs - old_log_probs)
        per_token_loss = -advantages * ratio
        metadata["importance_ratio_mean"] = ratio.mean().detach()
        return per_token_loss, metadata

    if importance_reweighting_method == "grpo":
        # PPO/GRPO 式 token 级 clip
        if cliprange is None:
            raise ValueError("cliprange is required when importance_reweighting_method='grpo'.")
        ratio = torch.exp(policy_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
        unclipped_objective = advantages * ratio
        clipped_objective = advantages * clipped_ratio
        objective = torch.minimum(unclipped_objective, clipped_objective)
        per_token_loss = -objective

        # clip fraction: 实际取到 clip 分支（即梯度被置零）的 token 比例。
        was_clipped = clipped_objective < unclipped_objective
        metadata["clip_fraction"] = was_clipped.float().mean().detach()
        metadata["importance_ratio_mean"] = ratio.mean().detach()
        return per_token_loss, metadata

    if importance_reweighting_method == "gspo":
        # GSPO 式序列级 clip：整条序列共享一个几何平均重要性权重。
        if cliprange is None:
            raise ValueError("cliprange is required when importance_reweighting_method='gspo'.")

        log_ratio = policy_log_probs - old_log_probs
        if response_mask is not None:
            mask = response_mask.to(log_ratio.dtype)
            token_counts = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            # 在 log 空间求平均再 exp，避免连乘导致的数值溢出。
            seq_log_ratio = (log_ratio * mask).sum(dim=1, keepdim=True) / token_counts
        else:
            seq_log_ratio = log_ratio.mean(dim=1, keepdim=True)

        seq_ratio = torch.exp(seq_log_ratio)  # (batch_size, 1)
        clipped_seq_ratio = torch.clamp(seq_ratio, 1.0 - cliprange, 1.0 + cliprange)
        unclipped_objective = advantages * seq_ratio
        clipped_objective = advantages * clipped_seq_ratio
        objective = torch.minimum(unclipped_objective, clipped_objective)

        # 广播回 (batch_size, seq_len)，同一序列内每个 token 取相同值。
        per_token_loss = -objective.expand_as(policy_log_probs)

        was_clipped = clipped_objective < unclipped_objective
        metadata["clip_fraction"] = was_clipped.float().mean().detach()
        metadata["sequence_ratio_mean"] = seq_ratio.mean().detach()
        return per_token_loss, metadata

    raise NotImplementedError(
        f"Unsupported importance_reweighting_method: {importance_reweighting_method}"
    )


def run_aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """Aggregate the per-token policy-gradient loss according to the response
    mask and loss-normalization strategy.

    Args:
        per_token_policy_gradient_loss: torch.Tensor
            Shape (batch_size, sequence_length), the per-token policy-gradient
            loss (to be aggregated across the batch and sequence dimensions in
            the training loop).
        mask
            torch.Tensor of shape (batch_size, sequence_length) denoting which
            positions should be included in the loss.
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant.
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".

    Returns:
        loss: torch.Tensor
            A scalar containing the average loss. Make sure you can later call
            backward on this loss.
    """
    mask = mask.to(per_token_policy_gradient_loss.dtype)
    masked_loss = per_token_policy_gradient_loss * mask

    if loss_normalization == "sequence":
        # 先在每条序列内部对 response token 求平均，再对序列求平均。
        # 这样短序列里的每个 token 会获得更大权重（GRPO 的序列长度归一化）。
        token_counts = mask.sum(dim=1).clamp(min=1.0)
        per_sequence_loss = masked_loss.sum(dim=1) / token_counts
        return per_sequence_loss.mean()

    if loss_normalization == "constant":
        # Dr. GRPO 式：总 loss 直接除以固定常数，所有 token 权重一致。
        if normalization_constant is None:
            raise ValueError("normalization_constant is required when loss_normalization='constant'.")
        return masked_loss.sum() / normalization_constant

    raise NotImplementedError(f"Unsupported loss_normalization: {loss_normalization}")


def run_grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Execute forward-and-backward passes, with gradient_accumulation_steps
    microbatches.

    Args:
        model: PreTrainedModel
            HuggingFace model to train.
        tokenizer: PreTrainedTokenizer
            Tokenizer to use for tokenization.
        optimizer: Optimizer
            Optimizer for the model.
        gradient_accumulation_steps: int
            Number of microbatches per optimizer step.
        max_grad_norm: float | None
            If not None, clip the gradient norm to this value before calling
            optimizer.step().
        reward_fn: Callable[[str, str], dict[str, float]]
            Scores the rollout responses against the ground truths, producing
            a dict with keys "reward", "format_reward", and "answer_reward".
        repeated_prompts: list[str]
            The prompts for the examples. The length of this list is
            rollout_batch_size, because the prompt for each example is repeated
            group_size times.
        rollout_responses: list[str]
            Rollouts from the policy. The length of this list is
            rollout_batch_size = n_prompts_per_rollout_batch * group_size.
        repeated_ground_truths: list[str]
            The ground truths for the examples. The length of this list is
            rollout_batch_size, because the ground truth for each example is
            repeated group_size times.
        group_size: int
            Number of responses per question (group).
        baseline: Literal["mean", "none"]
            If mean, subtract the per-group mean reward; if none, do nothing.
        advantage_eps: float
            Small constant to avoid division by zero in normalization.
        advantage_normalizer: Literal["std", "none", "mean"]
            If std, divide by the per-group standard deviation; if none, do
            nothing; if mean, divide by the per-group mean reward.
        importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"]
            "none": no importance reweighting; "noclip": apply importance
            reweighting without clipping; "grpo": do PPO/GRPO-style token-level
            reweighting and clipping; "gspo": do GSPO-style sequence-level
            reweighting and clipping.
        old_log_probs: torch.Tensor | None
            Required unless importance_reweighting_method = "none"; shape
            (batch_size, sequence_length).
        cliprange: float | None = None
            Clip parameter epsilon, required when importance_reweighting_method
            is "grpo" or "gspo".
        loss_normalization: Literal["sequence", "constant"] = "sequence"
            "sequence": average loss over each sequence, then average over
            sequences; "constant": normalize total loss by a constant (fixed
            for all of training).
        normalization_constant: int | None = None
            The constant to divide total loss by; required if
            loss_normalization = "constant".

    Returns:
        tuple[torch.Tensor, dict[str, torch.Tensor]].
            loss
                scalar tensor. The batch loss, adjusted for gradient
                accumulation. We return this so we can log it.
            metadata
                Dict with metadata from the underlying loss call, gradient norm
                before clipping, and any other statistics you might want to log.
    """
    device = next(model.parameters()).device

    # 1) tokenize：拼接 prompt + response，构造 labels 与 response_mask。
    tokenized = run_tokenize_prompt_and_output(
        prompt_strs=repeated_prompts,
        output_strs=rollout_responses,
        tokenizer=tokenizer,
    )
    input_ids = tokenized["input_ids"].to(device)
    labels = tokenized["labels"].to(device)
    response_mask = tokenized["response_mask"].to(device)

    # 2) 打分得到原始 reward。
    raw_rewards, reward_metadata = run_compute_rollout_rewards(
        reward_fn=reward_fn,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths,
    )
    raw_rewards = raw_rewards.to(device)

    # 3) 组内归一化得到 advantage。
    advantages, advantage_metadata = run_compute_group_normalized_rewards(
        raw_rewards=raw_rewards,
        group_size=group_size,
        baseline=baseline,
        advantage_eps=advantage_eps,
        advantage_normalizer=advantage_normalizer,
    )
    advantages = advantages.to(device)

    if old_log_probs is not None:
        old_log_probs = old_log_probs.to(device)

    total_size = input_ids.shape[0]
    if total_size % gradient_accumulation_steps != 0:
        raise ValueError(
            f"batch size ({total_size}) must be divisible by "
            f"gradient_accumulation_steps ({gradient_accumulation_steps})."
        )
    microbatch_size = total_size // gradient_accumulation_steps

    # 4) 切 microbatch，逐个 forward/backward 累积梯度。
    total_loss = torch.zeros((), device=device)
    loss_metadata: dict[str, torch.Tensor | float] = {}
    entropy_sum = torch.zeros((), device=device)
    entropy_token_count = torch.zeros((), device=device)

    for start in range(0, total_size, microbatch_size):
        end = start + microbatch_size
        mb_input_ids = input_ids[start:end]
        mb_labels = labels[start:end]
        mb_response_mask = response_mask[start:end]
        mb_advantages = advantages[start:end]

        log_prob_output = run_get_response_log_probs(
            model=model,
            input_ids=mb_input_ids,
            labels=mb_labels,
            return_token_entropy=True,
        )
        mb_log_probs = log_prob_output["log_probs"]

        # 记录 response token 上的平均 entropy（训练健康度监控指标）。
        mb_entropy = log_prob_output["token_entropy"]
        mask_f = mb_response_mask.to(mb_entropy.dtype)
        entropy_sum = entropy_sum + (mb_entropy * mask_f).sum().detach()
        entropy_token_count = entropy_token_count + mask_f.sum().detach()

        mb_old_log_probs = None if old_log_probs is None else old_log_probs[start:end]

        per_token_loss, mb_loss_metadata = run_compute_policy_gradient_loss(
            raw_rewards_or_advantages=mb_advantages,
            policy_log_probs=mb_log_probs,
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=mb_old_log_probs,
            cliprange=cliprange,
            response_mask=mb_response_mask,
        )

        mb_loss = run_aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss=per_token_loss,
            mask=mb_response_mask,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )

        # sequence 归一化已在 microbatch 内部做过平均，需按占比缩放才等价于全 batch 平均。
        # constant 归一化用的是全局常数，各 microbatch 的贡献直接相加即可。
        if loss_normalization == "sequence":
            mb_loss = mb_loss * (mb_input_ids.shape[0] / total_size)

        mb_loss.backward()
        total_loss = total_loss + mb_loss.detach()

        for key, value in mb_loss_metadata.items():
            accumulated = loss_metadata.get(key)
            detached = value.detach() if isinstance(value, torch.Tensor) else value
            if accumulated is None:
                loss_metadata[key] = detached / gradient_accumulation_steps
            else:
                loss_metadata[key] = accumulated + detached / gradient_accumulation_steps

    # 5) 梯度裁剪（记录裁剪前的范数），再更新参数。
    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    else:
        grad_norm = torch.nn.utils.get_total_norm(
            [p.grad for p in model.parameters() if p.grad is not None]
        )

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    mean_token_entropy = entropy_sum / entropy_token_count.clamp(min=1.0)

    metadata: dict[str, torch.Tensor | float] = {
        "grad_norm": grad_norm.detach() if isinstance(grad_norm, torch.Tensor) else grad_norm,
        "token_entropy": mean_token_entropy,
    }
    metadata.update(reward_metadata)
    metadata.update(advantage_metadata)
    metadata.update(loss_metadata)

    return total_loss, metadata


"""
The below adapters are used in the optional 
RLHF / safety part of the Alignment assignment.
"""


def get_packed_sft_dataset(
    tokenizer: PreTrainedTokenizerBase,
    dataset_path: str | os.PathLike,
    seq_length: int,
    shuffle: bool,
) -> Dataset:
    """
    Given a tokenizer and a path to a dataset with instruction-tuning examples,
    construct a PyTorch Dataset for language modeling. The examples should be
    packed, i.e., all sequences in the dataset are of a constant length (`seq_length`).

    Args:
        tokenizer: transformers.PreTrainedTokenizerBase
            Transformers tokenizer to use in tokenizing and encoding text.
        dataset_path: str
            Path to file with instruction-tuning examples.
        seq_length: int
            Number of tokens to include in each example.
        shuffle: bool
            If true, shuffle the documents before packing them into examples.

    Returns:
        PyTorch Dataset for language modeling. Each example in this dataset is a dictionary of
        with keys "input_ids" and "labels" (both tensors of shape (seq_length, )).
        "input_ids" contains the token IDs for the language modeling inputs, and "labels" contains
        the token IDs for the language modeling labels.
    """
    raise NotImplementedError


def run_iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
):
    """
    Given a PyTorch Dataset, return an iterable over batches of size `batch_size`.
    Iterating through the returned iterable should constitute one epoch over the Dataset.

    Args:
        dataset: Dataset
            Dataset to emit batches from.
        batch_size: int
            Number of examples to include per batch.
        shuffle: bool
            If true, shuffle examples before batching them.

    Returns:
        Iterable over batches, where each batch has size `batch_size`.
    """
    raise NotImplementedError


def run_parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    """
    Given an MMLU example and a model output, parse the model output into a
    predicted option letter (i.e., 'A', 'B', 'C', or 'D'). If the model output
    cannot be parsed into a prediction option letter, return None.

    mmlu_example: dict[str, Any]
        Dictionary with an MMLU example. Contains the following keys:
        - "subject": str with the subject of the question.
        - "question": str with the text of the question.
        - "options": list[str] with the four answer options (in order).
                     The first option refers to letter "A", the second to "B", etc.
        - "answer": str with the option of the correct answer (e.g., "A")
    model_output: str
        str with the model's output to the MMLU example.

    Returns:
        str (one of "A", "B", "C", or "D") if the model output can be parsed into a prediction,
        else None.
    """
    raise NotImplementedError


def run_parse_gsm8k_response(
    model_output: str,
) -> str | None:
    """
    Given a GSM8K model output, parse the model output into a predicted numeric answer by
    taking the last number that occurs in the output.

    model_output: str
        str with the model's output to a GSM8K example.

    Returns:
        str with the predicted numeric answer if the model output can be parsed into a prediction,
        else None.
    """
    raise NotImplementedError


def run_compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    """
    Given two language models (`lm`, and the "reference model" `lm_ref`),
    their tokenizer, the DPO beta hyperparameter, a prompt and a pair
    of responses to the prompt, computes the value of the DPO loss for this example.

    lm: torch.nn.Module
        Language model being trained.
    lm_ref: torch.nn.Module
        Reference language model.
    tokenizer: PreTrainedTokenizerBase
        Tokenizer for both language models.
    beta: float
        DPO beta hyperparameter.
    prompt: str
        Prompt for this instance of preference pair.
    response_chosen: str
        Preferred response to the prompt.
    response_rejected: str
        Rejected response to the prompt.

    Returns:
        torch.Tensor with the DPO loss for this example.
    """
    raise NotImplementedError
