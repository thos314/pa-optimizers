# coding=utf-8
"""Small, shared helpers for constructing LLaMA RoPE frequencies.

The model has historically built ``inv_freq`` with float32 PyTorch
operations.  :func:`llama_inv_freq_tensor` deliberately preserves that
expression.  Offline/profile code can use :func:`llama_inv_freq_values`
instead; it has no PyTorch dependency and evaluates the same formula with
Python's binary64 ``float`` arithmetic.
"""

from __future__ import annotations

import math
import operator
from typing import Any


def _validate_rope_arguments(head_dim: int, rope_base: float) -> tuple[int, float]:
    """Validate and canonicalize the two parameters shared by RoPE builders."""

    if isinstance(head_dim, bool):
        raise TypeError("head_dim must be an even positive integer, not bool")
    try:
        canonical_head_dim = operator.index(head_dim)
    except TypeError as exc:
        raise TypeError("head_dim must be an even positive integer") from exc
    if canonical_head_dim <= 0 or canonical_head_dim % 2:
        raise ValueError(
            f"head_dim must be an even positive integer, got {canonical_head_dim}"
        )

    if isinstance(rope_base, bool):
        raise TypeError("rope_base must be a finite positive real number, not bool")
    try:
        canonical_rope_base = float(rope_base)
    except (TypeError, ValueError) as exc:
        raise TypeError("rope_base must be a finite positive real number") from exc
    if not math.isfinite(canonical_rope_base) or canonical_rope_base <= 0.0:
        raise ValueError(
            "rope_base must be a finite positive real number, "
            f"got {rope_base!r}"
        )
    return canonical_head_dim, canonical_rope_base


def llama_inv_freq_values(
    head_dim: int,
    rope_base: float = 10_000.0,
) -> tuple[float, ...]:
    """Return LLaMA inverse frequencies as dependency-free float64 values.

    Pair ``i`` receives ``1 / base**(2*i/head_dim)``.  The returned order is
    the RoPE pair order used by LLaMA's half-split ``rotate_half`` layout:
    pair ``i`` associates coordinates ``(i, i + head_dim / 2)``.
    """

    canonical_head_dim, canonical_rope_base = _validate_rope_arguments(
        head_dim, rope_base
    )
    values = tuple(
        1.0
        / math.pow(
            canonical_rope_base,
            (2.0 * pair_index) / float(canonical_head_dim),
        )
        for pair_index in range(canonical_head_dim // 2)
    )
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError(
            "RoPE inverse-frequency construction underflowed or produced a "
            "non-finite value; choose a less extreme rope_base/head_dim"
        )
    return values


def llama_inv_freq_tensor(
    head_dim: int,
    rope_base: float = 10_000.0,
    *,
    device: Any = None,
):
    """Return the model's historical float32 PyTorch ``inv_freq`` tensor.

    PyTorch is imported lazily so profile generation and its unit tests remain
    usable in a standard-library-only environment.  Keeping ``arange(...).
    float()`` and the reciprocal-power expression intact is intentional: it
    prevents changing the model's established float32 RoPE numerics when this
    helper replaces the formerly inline expression.
    """

    canonical_head_dim, canonical_rope_base = _validate_rope_arguments(
        head_dim, rope_base
    )
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised without PyTorch
        raise RuntimeError(
            "llama_inv_freq_tensor requires PyTorch; use "
            "llama_inv_freq_values for dependency-free float64 construction"
        ) from exc

    return 1.0 / (
        canonical_rope_base
        ** (
            torch.arange(0, canonical_head_dim, 2)
            .float()
            .to(device)
            / canonical_head_dim
        )
    )


# A concise name for model call sites.  It intentionally denotes the tensor
# variant; numerical/profile code should spell out ``*_values``.
build_llama_inv_freq = llama_inv_freq_tensor


__all__ = [
    "build_llama_inv_freq",
    "llama_inv_freq_tensor",
    "llama_inv_freq_values",
]
