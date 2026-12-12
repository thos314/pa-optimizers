"""Resolve RoPE Q/K projection layouts from model configs.

The local LLaMA models use ordinary multi-head attention, while architectures
such as Qwen3 expose an explicit ``head_dim`` and use grouped-query attention.
PA optimizers must therefore resolve Q and K head counts independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RopeProjectionLayout:
    query_heads: int
    key_value_heads: int
    head_dim: int
    hidden_size: int

    @property
    def is_gqa(self) -> bool:
        return self.query_heads != self.key_value_heads

    @property
    def num_frequency_pairs(self) -> int:
        return self.head_dim // 2

    def heads_for(self, kind: str) -> int:
        if kind == "q":
            return self.query_heads
        if kind == "k":
            return self.key_value_heads
        raise ValueError(f"RoPE projection kind must be 'q' or 'k', got {kind!r}.")


def resolve_rope_projection_layout(config: Any) -> RopeProjectionLayout:
    """Return the validated Q/K RoPE layout declared by ``config``."""

    try:
        query_heads = int(config.num_attention_heads)
        hidden_size = int(config.hidden_size)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "RoPE-aware optimization requires integer hidden_size and "
            "num_attention_heads in model.config."
        ) from exc

    raw_kv_heads = getattr(config, "num_key_value_heads", None)
    key_value_heads = query_heads if raw_kv_heads is None else int(raw_kv_heads)
    raw_head_dim = getattr(config, "head_dim", None)
    if raw_head_dim is None:
        if query_heads <= 0 or hidden_size % query_heads != 0:
            raise ValueError(
                "Cannot infer RoPE head_dim: "
                f"hidden_size={hidden_size}, num_attention_heads={query_heads}."
            )
        head_dim = hidden_size // query_heads
    else:
        head_dim = int(raw_head_dim)

    if query_heads <= 0 or key_value_heads <= 0 or hidden_size <= 0 or head_dim <= 0:
        raise ValueError(
            "RoPE layout values must be positive: "
            f"hidden_size={hidden_size}, query_heads={query_heads}, "
            f"key_value_heads={key_value_heads}, head_dim={head_dim}."
        )
    if query_heads % key_value_heads != 0:
        raise ValueError(
            "Grouped-query attention requires num_attention_heads to be divisible "
            f"by num_key_value_heads, got {query_heads} and {key_value_heads}."
        )
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE-aware optimization requires an even head_dim, got {head_dim}.")

    return RopeProjectionLayout(
        query_heads=query_heads,
        key_value_heads=key_value_heads,
        head_dim=head_dim,
        hidden_size=hidden_size,
    )

