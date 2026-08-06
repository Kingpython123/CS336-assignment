"""Model configurations used throughout assignment 2 (handout Table 1).

这些配置基本照搬 GPT-2 系列。整个作业里除 leaderboard 外都用
vocab_size=10000、batch_size=4，context_length 默认 512。
"""

from __future__ import annotations

from dataclasses import dataclass

VOCAB_SIZE = 10_000
BATCH_SIZE = 4
DEFAULT_CONTEXT_LENGTH = 512
ROPE_THETA = 10_000.0


@dataclass(frozen=True)
class ModelConfig:
    d_model: int
    d_ff: int
    num_layers: int
    num_heads: int

    @property
    def d_head(self) -> int:
        return self.d_model // self.num_heads

    def num_params(self, vocab_size: int = VOCAB_SIZE) -> int:
        """Parameter count for cs336_basics.BasicsTransformerLM (no weight tying).

        每层: 4 个注意力投影 (d_model^2 各一个) + SwiGLU 的 w1/w2/w3 (d_model*d_ff 各一个)
        + 2 个 RMSNorm (d_model 各一个)。再加词嵌入、最后的 RMSNorm 和 lm_head。
        """
        per_layer = 4 * self.d_model**2 + 3 * self.d_model * self.d_ff + 2 * self.d_model
        return (
            vocab_size * self.d_model  # token embeddings
            + self.num_layers * per_layer
            + self.d_model  # final RMSNorm
            + self.d_model * vocab_size  # lm_head
        )


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "small": ModelConfig(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "medium": ModelConfig(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
    "large": ModelConfig(d_model=1280, d_ff=5120, num_layers=36, num_heads=20),
    "xl": ModelConfig(d_model=2560, d_ff=10240, num_layers=32, num_heads=32),
    "10b": ModelConfig(d_model=4608, d_ff=12288, num_layers=50, num_heads=36),
}
