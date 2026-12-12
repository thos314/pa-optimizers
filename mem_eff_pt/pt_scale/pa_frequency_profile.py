"""Dependency-free float64 construction of PA RoPE frequency profiles.

This module intentionally contains no PyTorch or NumPy dependency.  Profiles
are built once on the CPU with Python binary64 arithmetic, can be cached as
immutable objects, and are converted to a training device/dtype by the
optimizer at the point of use.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import math
import operator
from pathlib import Path
import runpy
from typing import Any

try:
    from mem_eff_pt.eff_pretraining.rope_utils import llama_inv_freq_values
except ModuleNotFoundError:
    # The legacy top-level ``mem_eff_pt`` package eagerly imports the complete
    # training stack (including torch/loguru).  Loading this file directly for
    # its dependency-free numerical tests must not require those packages.
    # Execute the same shared helper source rather than duplicating its formula.
    _rope_helpers = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "eff_pretraining" / "rope_utils.py")
    )
    llama_inv_freq_values = _rope_helpers["llama_inv_freq_values"]


POSITION_ENERGY_LF_RAW = "position_energy_lf_raw"
POSITION_ENERGY_ADJACENT_RAW = "position_energy_adjacent_raw"
POSITION_ENERGY_MULTISCALE_RAW = "position_energy_multiscale_raw"
POSITION_ENERGY_ADJACENT_LOGCOMP = "position_energy_adjacent_logcomp"
POSITION_ENERGY_MULTISCALE_LOGCOMP = "position_energy_multiscale_logcomp"
CONSTANT_MATCHED = "constant_matched"
CURRENT_LOG_CLIP = "log_clip"
LAMBDA_OFF = "none"

POSITION_ENERGY_MAPS = frozenset(
    {
        POSITION_ENERGY_LF_RAW,
        POSITION_ENERGY_ADJACENT_RAW,
        POSITION_ENERGY_MULTISCALE_RAW,
        POSITION_ENERGY_ADJACENT_LOGCOMP,
        POSITION_ENERGY_MULTISCALE_LOGCOMP,
    }
)
PROFILE_MAPS = POSITION_ENERGY_MAPS | {
    CONSTANT_MATCHED,
    CURRENT_LOG_CLIP,
    LAMBDA_OFF,
}
RAW_POSITION_ENERGY_MAPS = frozenset(
    {
        POSITION_ENERGY_LF_RAW,
        POSITION_ENERGY_ADJACENT_RAW,
        POSITION_ENERGY_MULTISCALE_RAW,
    }
)
LOGCOMP_POSITION_ENERGY_MAPS = frozenset(
    {
        POSITION_ENERGY_ADJACENT_LOGCOMP,
        POSITION_ENERGY_MULTISCALE_LOGCOMP,
    }
)
MULTISCALE_POSITION_ENERGY_MAPS = frozenset(
    {
        POSITION_ENERGY_MULTISCALE_RAW,
        POSITION_ENERGY_MULTISCALE_LOGCOMP,
    }
)

DEFAULT_POSITION_OFFSETS = (1, 2, 4, 8, 16, 32, 64, 128)
DEFAULT_POSITION_KAPPA = 15.0
DEFAULT_MEAN_TOLERANCE = 1e-12
MAX_BISECTION_ITERATIONS = 200


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite real number, not bool")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive_integer(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise TypeError(f"{name} must be a {qualifier} integer, not bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        qualifier = "nonnegative" if allow_zero else "positive"
        raise TypeError(f"{name} must be a {qualifier} integer") from exc
    lower_bound = 0 if allow_zero else 1
    if result < lower_bound:
        comparator = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {comparator}, got {result}")
    return result


def parse_position_offsets(value: str | Sequence[int]) -> tuple[int, ...]:
    """Parse comma-separated or sequence multiscale offsets.

    Range validation depends on the run's maximum sequence length and is done
    by :func:`build_pa_frequency_profile`.
    """

    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
        if not parts or any(not part for part in parts):
            raise ValueError(
                "position_offsets must be a comma-separated list without "
                "empty entries"
            )
        raw_values: Sequence[Any] = parts
    else:
        if isinstance(value, (bytes, bytearray)):
            raise TypeError("position_offsets must be a sequence of integers")
        try:
            raw_values = tuple(value)
        except TypeError as exc:
            raise TypeError(
                "position_offsets must be a comma-separated string or a "
                "sequence of integers"
            ) from exc

    offsets: list[int] = []
    for index, raw_value in enumerate(raw_values):
        if isinstance(raw_value, str):
            try:
                parsed = int(raw_value, 10)
            except ValueError as exc:
                raise ValueError(
                    f"position_offsets[{index}] is not an integer: {raw_value!r}"
                ) from exc
            # Do not silently accept decimal-looking strings through int().
            if str(parsed) != raw_value and str(parsed) != raw_value.lstrip("+"):
                raise ValueError(
                    f"position_offsets[{index}] is not a canonical integer: "
                    f"{raw_value!r}"
                )
            raw_value = parsed
        offsets.append(
            _positive_integer(raw_value, f"position_offsets[{index}]")
        )

    if not offsets:
        raise ValueError("position_offsets must not be empty")
    if len(set(offsets)) != len(offsets):
        raise ValueError(f"position_offsets must not contain duplicates: {offsets}")
    return tuple(offsets)


def parse_position_weights(
    value: str | Sequence[float] | None,
    *,
    expected_length: int,
) -> tuple[float, ...]:
    """Parse, validate, and normalize multiscale weights to sum to one."""

    expected_length = _positive_integer(expected_length, "expected_length")
    if value is None:
        raw_values: Sequence[Any] = (1.0,) * expected_length
    elif isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
        if not parts or any(not part for part in parts):
            raise ValueError(
                "position_weights must be a comma-separated list without "
                "empty entries"
            )
        raw_values = parts
    else:
        if isinstance(value, (bytes, bytearray)):
            raise TypeError("position_weights must be a sequence of numbers")
        try:
            raw_values = tuple(value)
        except TypeError as exc:
            raise TypeError(
                "position_weights must be a comma-separated string or a "
                "sequence of numbers"
            ) from exc

    if len(raw_values) != expected_length:
        raise ValueError(
            "position_weights length must match position_offsets length: "
            f"expected {expected_length}, got {len(raw_values)}"
        )
    weights = tuple(
        _finite_float(raw_value, f"position_weights[{index}]")
        for index, raw_value in enumerate(raw_values)
    )
    if any(weight < 0.0 for weight in weights):
        raise ValueError("position_weights must all be nonnegative")
    total = math.fsum(weights)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("position_weights must have a finite, positive sum")
    normalized = tuple(weight / total for weight in weights)
    if not all(math.isfinite(weight) and weight >= 0.0 for weight in normalized):
        raise ValueError("normalized position_weights are not finite/nonnegative")
    return normalized


def _positive_values(values: Sequence[float], name: str) -> tuple[float, ...]:
    try:
        result = tuple(
            _finite_float(value, f"{name}[{index}]")
            for index, value in enumerate(values)
        )
    except TypeError as exc:
        raise TypeError(f"{name} must be a non-empty sequence") from exc
    if not result:
        raise ValueError(f"{name} must not be empty")
    if any(value <= 0.0 for value in result):
        raise ValueError(f"{name} values must all be strictly positive")
    return result


def _nonnegative_values(values: Sequence[float], name: str) -> tuple[float, ...]:
    """Validate a non-empty finite sequence whose values may include zero."""

    try:
        result = tuple(
            _finite_float(value, f"{name}[{index}]")
            for index, value in enumerate(values)
        )
    except TypeError as exc:
        raise TypeError(f"{name} must be a non-empty sequence") from exc
    if not result:
        raise ValueError(f"{name} must not be empty")
    if any(value < 0.0 for value in result):
        raise ValueError(f"{name} values must all be nonnegative")
    return result


def lf_position_energy(theta: Sequence[float]) -> tuple[float, ...]:
    """Return the low-frequency approximation ``S = theta**2``."""

    frequencies = _positive_values(theta, "theta")
    result = tuple(value * value for value in frequencies)
    if not all(math.isfinite(value) and value > 0.0 for value in result):
        raise ValueError("LF position energy underflowed or became non-finite")
    return result


def adjacent_position_energy(theta: Sequence[float]) -> tuple[float, ...]:
    """Return exact adjacent energy ``S = 4*sin(theta/2)**2``."""

    frequencies = _positive_values(theta, "theta")
    result = tuple(4.0 * math.sin(value / 2.0) ** 2 for value in frequencies)
    if not all(math.isfinite(value) and value > 0.0 for value in result):
        raise ValueError(
            "adjacent position energy is zero/non-finite for at least one pair"
        )
    return result


def multiscale_position_energy(
    theta: Sequence[float],
    offsets: str | Sequence[int] = DEFAULT_POSITION_OFFSETS,
    weights: str | Sequence[float] | None = None,
    *,
    max_length: int | None = None,
) -> tuple[float, ...]:
    """Return exact weighted multiscale position energy in input pair order."""

    frequencies = _positive_values(theta, "theta")
    canonical_offsets = parse_position_offsets(offsets)
    if max_length is not None:
        canonical_max_length = _positive_integer(max_length, "max_length")
        maximum_offset = canonical_max_length - 1
        if any(offset > maximum_offset for offset in canonical_offsets):
            raise ValueError(
                "position_offsets must not exceed max_length - 1 "
                f"({maximum_offset}), got {canonical_offsets}"
            )
    canonical_weights = parse_position_weights(
        weights, expected_length=len(canonical_offsets)
    )
    result = tuple(
        4.0
        * math.fsum(
            weight * math.sin(offset * frequency / 2.0) ** 2 / (offset * offset)
            for offset, weight in zip(canonical_offsets, canonical_weights)
        )
        for frequency in frequencies
    )
    if not all(math.isfinite(value) and value > 0.0 for value in result):
        raise ValueError(
            "multiscale position energy is zero/non-finite for at least one pair"
        )
    return result


def _normalized_logs(values: Sequence[float], name: str) -> tuple[float, ...]:
    positive = _positive_values(values, name)
    logs = tuple(math.log(value) for value in positive)
    minimum = min(logs)
    maximum = max(logs)
    if len(logs) == 1:
        # This mirrors the established one-pair log_clip behavior.
        return (1.0,)
    span = maximum - minimum
    if not math.isfinite(span) or span <= 0.0:
        raise ValueError(
            f"{name} must have a nonzero finite log range for log companding"
        )
    normalized: list[float] = []
    for value in logs:
        if value == minimum:
            normalized.append(0.0)
        elif value == maximum:
            normalized.append(1.0)
        else:
            normalized.append(min(1.0, max(0.0, (value - minimum) / span)))
    return tuple(normalized)


def normalized_log_energy(position_energy: Sequence[float]) -> tuple[float, ...]:
    """Min-max normalize ``log(position_energy)`` without changing pair order."""

    return _normalized_logs(position_energy, "position_energy")


def raw_position_energy_lambda_sq(
    position_energy: Sequence[float],
    kappa: float = DEFAULT_POSITION_KAPPA,
) -> tuple[float, ...]:
    """Map energy directly as ``lambda_sq = 1 + kappa*S``.

    The returned values are already lambda squared.  No normalization,
    squaring, or lambda-range clamp is applied here.
    """

    # Raw energy has a well-defined zero-energy limit: lambda_sq == 1.  Only
    # LogComp requires strict positivity because it takes log(S).
    energy = _nonnegative_values(position_energy, "position_energy")
    canonical_kappa = _finite_float(kappa, "position_kappa")
    if canonical_kappa < 0.0:
        raise ValueError("position_kappa must be nonnegative")
    result = tuple(1.0 + canonical_kappa * value for value in energy)
    if not all(math.isfinite(value) and value > 0.0 for value in result):
        raise ValueError("raw position-energy mapping produced invalid lambda_sq")
    return result


def logcomp_lambda_profile(
    position_energy: Sequence[float],
    *,
    lambda_min: float = 1.0,
    lambda_max: float = 4.0,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Return ``(normalized_log_energy, lambda, lambda_sq)`` for LogComp."""

    canonical_lambda_min = _finite_float(lambda_min, "lambda_min")
    canonical_lambda_max = _finite_float(lambda_max, "lambda_max")
    if canonical_lambda_min <= 0.0 or canonical_lambda_max < canonical_lambda_min:
        raise ValueError("lambda range must satisfy 0 < lambda_min <= lambda_max")
    normalized = normalized_log_energy(position_energy)
    lambda_values = tuple(
        canonical_lambda_min
        + (canonical_lambda_max - canonical_lambda_min) * value
        for value in normalized
    )
    lambda_sq = tuple(value * value for value in lambda_values)
    if not all(math.isfinite(value) and value > 0.0 for value in lambda_sq):
        raise ValueError("log-companded mapping produced invalid lambda_sq")
    return normalized, lambda_values, lambda_sq


def logcomp_lambda_sq(
    position_energy: Sequence[float],
    *,
    lambda_min: float = 1.0,
    lambda_max: float = 4.0,
) -> tuple[float, ...]:
    """Convenience wrapper returning only LogComp ``lambda_sq`` values."""

    return logcomp_lambda_profile(
        position_energy, lambda_min=lambda_min, lambda_max=lambda_max
    )[2]


def current_log_clip_profile(
    theta: Sequence[float],
    *,
    lambda_min: float = 1.0,
    lambda_max: float = 4.0,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Float64 mathematical mirror of the established ``log_clip`` mapping."""

    frequencies = _positive_values(theta, "theta")
    canonical_lambda_min = _finite_float(lambda_min, "lambda_min")
    canonical_lambda_max = _finite_float(lambda_max, "lambda_max")
    if canonical_lambda_min <= 0.0 or canonical_lambda_max < canonical_lambda_min:
        raise ValueError("lambda range must satisfy 0 < lambda_min <= lambda_max")
    normalized = _normalized_logs(frequencies, "theta")
    lambda_values = tuple(
        canonical_lambda_min
        + (canonical_lambda_max - canonical_lambda_min) * value
        for value in normalized
    )
    lambda_sq = tuple(value * value for value in lambda_values)
    return normalized, lambda_values, lambda_sq


def mean_angular_multiplier(lambda_sq: Sequence[float]) -> float:
    """Return the arithmetic mean of ``1 / lambda_sq`` in float64."""

    values = _positive_values(lambda_sq, "lambda_sq")
    return math.fsum(1.0 / value for value in values) / len(values)


def current_mean_angular_multiplier(
    theta: Sequence[float],
    *,
    lambda_min: float = 1.0,
    lambda_max: float = 4.0,
) -> float:
    """Return mean angular multiplier of the float64 Current PA profile."""

    return mean_angular_multiplier(
        current_log_clip_profile(
            theta, lambda_min=lambda_min, lambda_max=lambda_max
        )[2]
    )


def solve_logcomp_lambda_max(
    normalized_energy: Sequence[float],
    target_mean_angular_multiplier: float,
    *,
    lambda_min: float = 1.0,
    initial_lambda_max: float = 4.0,
    tolerance: float = DEFAULT_MEAN_TOLERANCE,
    max_iterations: int = MAX_BISECTION_ITERATIONS,
) -> float:
    """Solve a LogComp upper lambda bound by deterministic bisection.

    The right bracket expands geometrically when necessary.  An unreachable
    target, invalid bracket, or failure to meet the requested absolute error
    raises ``ValueError`` instead of silently falling back.
    """

    try:
        normalized = tuple(
            _finite_float(value, f"normalized_energy[{index}]")
            for index, value in enumerate(normalized_energy)
        )
    except TypeError as exc:
        raise TypeError("normalized_energy must be a non-empty sequence") from exc
    if not normalized:
        raise ValueError("normalized_energy must not be empty")
    if any(value < 0.0 or value > 1.0 for value in normalized):
        raise ValueError("normalized_energy values must all lie in [0, 1]")

    canonical_lambda_min = _finite_float(lambda_min, "lambda_min")
    canonical_initial_max = _finite_float(initial_lambda_max, "initial_lambda_max")
    target = _finite_float(
        target_mean_angular_multiplier, "target_mean_angular_multiplier"
    )
    canonical_tolerance = _finite_float(tolerance, "tolerance")
    canonical_iterations = _positive_integer(max_iterations, "max_iterations")
    if canonical_iterations > MAX_BISECTION_ITERATIONS:
        raise ValueError(
            f"max_iterations must be <= {MAX_BISECTION_ITERATIONS}, "
            f"got {canonical_iterations}"
        )
    if canonical_lambda_min <= 0.0:
        raise ValueError("lambda_min must be strictly positive")
    if canonical_initial_max < canonical_lambda_min:
        raise ValueError("initial_lambda_max must be >= lambda_min")
    if target <= 0.0:
        raise ValueError("target_mean_angular_multiplier must be positive")
    if canonical_tolerance <= 0.0:
        raise ValueError("tolerance must be strictly positive")

    def residual(lambda_max_value: float) -> float:
        angular_mean = math.fsum(
            1.0
            / (
                canonical_lambda_min
                + (lambda_max_value - canonical_lambda_min) * value
            )
            ** 2
            for value in normalized
        ) / len(normalized)
        return angular_mean - target

    left = canonical_lambda_min
    residual_left = residual(left)
    if abs(residual_left) <= canonical_tolerance:
        return left
    if residual_left < 0.0:
        raise ValueError(
            "target mean angular multiplier is above the maximum reachable "
            f"value {target + residual_left:.17g}"
        )

    asymptotic_minimum = (
        sum(value == 0.0 for value in normalized)
        / len(normalized)
        / (canonical_lambda_min * canonical_lambda_min)
    )
    if target <= asymptotic_minimum:
        raise ValueError(
            "target mean angular multiplier is not finitely reachable: target="
            f"{target:.17g}, strict lower limit={asymptotic_minimum:.17g}"
        )

    right = canonical_initial_max
    if right == left:
        right = left + max(1.0, abs(left))
    residual_right = residual(right)
    expansion_count = 0
    while residual_right > 0.0 and expansion_count < MAX_BISECTION_ITERATIONS:
        width = right - left
        right = left + 2.0 * width
        if not math.isfinite(right):
            raise ValueError("failed to find a finite right bisection bracket")
        residual_right = residual(right)
        expansion_count += 1
    if residual_right > 0.0:
        raise ValueError(
            "failed to bracket mean-matched lambda_max after "
            f"{MAX_BISECTION_ITERATIONS} expansions"
        )
    if residual_right == 0.0:
        return right

    if abs(residual_right) < abs(residual_left):
        best_lambda = right
        best_error = abs(residual_right)
    else:
        best_lambda = left
        best_error = abs(residual_left)
    for _ in range(canonical_iterations):
        midpoint = left + (right - left) / 2.0
        if midpoint == left or midpoint == right:
            break
        residual_midpoint = residual(midpoint)
        midpoint_error = abs(residual_midpoint)
        if midpoint_error < best_error:
            best_lambda = midpoint
            best_error = midpoint_error
        # Continue refining after first meeting the requested mean tolerance.
        # This remains bounded by ``max_iterations`` and produces a stable
        # binary64 bracket (important for auditable golden profile files).
        if residual_midpoint > 0.0:
            left = midpoint
        else:
            right = midpoint

    bracket_midpoint = left + (right - left) / 2.0
    bracket_error = abs(residual(bracket_midpoint))
    if bracket_error <= canonical_tolerance:
        return bracket_midpoint
    if best_error <= canonical_tolerance:
        return best_lambda
    raise ValueError(
        "mean-matched lambda_max bisection failed to meet absolute tolerance: "
        f"best_error={best_error:.17g}, tolerance={canonical_tolerance:.17g}, "
        f"iterations={canonical_iterations}"
    )


def permutation_indices(
    length: int,
    permutation: str = "original",
    seed: int = 0,
) -> tuple[int, ...]:
    """Return the version-stable PA lambda reassignment indices."""

    canonical_length = _positive_integer(length, "length")
    if permutation not in {"original", "reverse", "random"}:
        raise ValueError(
            "lambda_permutation must be 'original', 'reverse', or 'random', "
            f"got {permutation!r}"
        )
    canonical_seed = _positive_integer(
        seed, "lambda_permutation_seed", allow_zero=True
    )
    if permutation == "original" or canonical_length <= 1:
        return tuple(range(canonical_length))
    if permutation == "reverse":
        return tuple(range(canonical_length - 1, -1, -1))

    indices = list(range(canonical_length))
    mask = (1 << 64) - 1
    state = canonical_seed & mask
    for position in range(canonical_length - 1, 0, -1):
        state = (state + 0x9E3779B97F4A7C15) & mask
        value = state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        swap_position = value % (position + 1)
        indices[position], indices[swap_position] = (
            indices[swap_position],
            indices[position],
        )
    return tuple(indices)


def _population_statistics(values: Sequence[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot summarize an empty profile")
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
    return {
        "min": min(values),
        "max": max(values),
        "mean": mean,
        "std": math.sqrt(max(0.0, variance)),
    }


def _effective_damped_pair_count(damping_mass: Sequence[float]) -> float:
    denominator = math.fsum(value * value for value in damping_mass)
    if denominator == 0.0:
        return 0.0
    numerator = math.fsum(damping_mass) ** 2
    result = numerator / denominator
    if not math.isfinite(result):
        raise ValueError("effective damped pair count became non-finite")
    return result


@dataclass(frozen=True, slots=True)
class PAFrequencyProfile(Mapping[str, Any]):
    """Immutable, cached CPU profile with JSON-friendly conversion helpers."""

    lambda_map: str
    head_dim: int
    rope_base: float
    max_length: int
    rope_pairing: str
    position_energy_type: str
    position_kappa: float
    position_offsets: tuple[int, ...]
    position_weights: tuple[float, ...]
    position_logcomp_match: str
    lambda_min_requested: float
    lambda_max_requested: float
    mean_reference_map: str
    mean_tolerance: float
    lambda_permutation: str
    lambda_permutation_seed: int
    theta: tuple[float, ...]
    position_energy: tuple[float, ...]
    normalized_log_energy: tuple[float, ...] | None
    lambda_values: tuple[float, ...]
    lambda_sq: tuple[float, ...]
    angular_multiplier: tuple[float, ...]
    damping_mass: tuple[float, ...]
    target_mean_angular_multiplier: float | None

    @property
    def num_pairs(self) -> int:
        return len(self.theta)

    @property
    def configuration(self) -> dict[str, Any]:
        return {
            "pa_lambda_map": self.lambda_map,
            "pa_head_dim": self.head_dim,
            "pa_rope_base": self.rope_base,
            "pa_max_length": self.max_length,
            "pa_rope_pairing": self.rope_pairing,
            "pa_position_energy_type": self.position_energy_type,
            "pa_position_kappa": self.position_kappa,
            "pa_position_offsets": list(self.position_offsets),
            "pa_position_weights": list(self.position_weights),
            "pa_position_logcomp_match": self.position_logcomp_match,
            "pa_lambda_min_requested": self.lambda_min_requested,
            "pa_lambda_max_requested": self.lambda_max_requested,
            "pa_position_mean_reference_map": self.mean_reference_map,
            "pa_position_mean_tolerance": self.mean_tolerance,
            "pa_lambda_permutation": self.lambda_permutation,
            "pa_lambda_permutation_seed": self.lambda_permutation_seed,
            "pa_profile_construction_dtype": "float64",
        }

    @property
    def statistics(self) -> dict[str, Any]:
        energy = _population_statistics(self.position_energy)
        lambda_values = _population_statistics(self.lambda_values)
        lambda_sq = _population_statistics(self.lambda_sq)
        angular = _population_statistics(self.angular_multiplier)
        actual_mean = angular["mean"]
        result = {
            **self.configuration,
            "pa_lambda_max_effective": lambda_values["max"],
            "pa_actual_mean_angular_multiplier": actual_mean,
            "pa_position_energy_min": energy["min"],
            "pa_position_energy_max": energy["max"],
            "pa_position_energy_mean": energy["mean"],
            "pa_position_energy_std": energy["std"],
            "pa_lambda_min_effective": lambda_values["min"],
            "pa_lambda_sq_min": lambda_sq["min"],
            "pa_lambda_sq_max": lambda_sq["max"],
            "pa_lambda_sq_mean": lambda_sq["mean"],
            "pa_lambda_sq_std": lambda_sq["std"],
            "pa_angular_multiplier_min": angular["min"],
            "pa_angular_multiplier_max": angular["max"],
            "pa_angular_multiplier_mean": angular["mean"],
            "pa_angular_multiplier_std": angular["std"],
            "pa_effective_damped_pair_count": _effective_damped_pair_count(
                self.damping_mass
            ),
        }
        if self.target_mean_angular_multiplier is not None:
            result["pa_target_mean_angular_multiplier"] = (
                self.target_mean_angular_multiplier
            )
            result["pa_mean_angular_multiplier_absolute_error"] = abs(
                actual_mean - self.target_mean_angular_multiplier
            )
        return result

    @property
    def metadata(self) -> dict[str, Any]:
        """Alias for the complete configuration/statistics summary."""

        return self.statistics

    def csv_rows(self) -> tuple[dict[str, int | float | None], ...]:
        rows = []
        for pair_index in range(self.num_pairs):
            row = {
                "pair_index": pair_index,
                "theta": self.theta[pair_index],
                "position_energy": self.position_energy[pair_index],
                "lambda": self.lambda_values[pair_index],
                "lambda_sq": self.lambda_sq[pair_index],
                "angular_multiplier": self.angular_multiplier[pair_index],
                "damping_mass": self.damping_mass[pair_index],
            }
            if self.normalized_log_energy is not None:
                row["normalized_log_energy"] = self.normalized_log_energy[pair_index]
            rows.append(row)
        return tuple(rows)

    def to_dict(self, *, include_pairs: bool = True) -> dict[str, Any]:
        """Return a fully JSON-serializable representation."""

        result: dict[str, Any] = {
            "profile_version": 2 if self.normalized_log_energy is None else 1,
            "configuration": self.configuration,
            "statistics": self.statistics,
            "metadata": self.metadata,
            "theta": list(self.theta),
            "position_energy": list(self.position_energy),
            "lambda": list(self.lambda_values),
            "lambda_values": list(self.lambda_values),
            "lambda_sq": list(self.lambda_sq),
            "angular_multiplier": list(self.angular_multiplier),
            "damping_mass": list(self.damping_mass),
        }
        if self.normalized_log_energy is not None:
            result["normalized_log_energy"] = list(self.normalized_log_energy)
        if include_pairs:
            result["pairs"] = list(self.csv_rows())
        return result

    def _mapping(self) -> dict[str, Any]:
        return self.to_dict()

    def __getitem__(self, key: str) -> Any:
        return self._mapping()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._mapping())

    def __len__(self) -> int:
        return len(self._mapping())


def _canonical_configuration(
    lambda_map: str,
    *,
    head_dim: int,
    rope_base: float,
    max_length: int,
    rope_pairing: str,
    position_kappa: float,
    position_offsets: str | Sequence[int],
    position_weights: str | Sequence[float] | None,
    position_logcomp_match: str,
    lambda_min: float,
    lambda_max: float,
    position_mean_reference_map: str,
    position_mean_tolerance: float,
    lambda_permutation: str,
    lambda_permutation_seed: int,
) -> tuple[Any, ...]:
    if not isinstance(lambda_map, str):
        raise TypeError("lambda_map must be a string")
    if lambda_map not in PROFILE_MAPS:
        raise ValueError(
            f"unsupported PA frequency profile map {lambda_map!r}; "
            f"expected one of {sorted(PROFILE_MAPS)}"
        )
    canonical_head_dim = _positive_integer(head_dim, "head_dim")
    if canonical_head_dim % 2:
        raise ValueError(f"head_dim must be even, got {canonical_head_dim}")
    canonical_rope_base = _finite_float(rope_base, "rope_base")
    if canonical_rope_base <= 0.0:
        raise ValueError("rope_base must be strictly positive")
    canonical_max_length = _positive_integer(max_length, "max_length")
    if rope_pairing not in {"llama", "adjacent"}:
        raise ValueError("rope_pairing must be 'llama' or 'adjacent'")
    canonical_kappa = _finite_float(position_kappa, "position_kappa")
    if canonical_kappa < 0.0:
        raise ValueError("position_kappa must be nonnegative")
    canonical_offsets = parse_position_offsets(position_offsets)
    canonical_weights = parse_position_weights(
        position_weights, expected_length=len(canonical_offsets)
    )
    if lambda_map in MULTISCALE_POSITION_ENERGY_MAPS:
        maximum_offset = canonical_max_length - 1
        if any(offset > maximum_offset for offset in canonical_offsets):
            raise ValueError(
                "position_offsets must not exceed max_length - 1 "
                f"({maximum_offset}), got {canonical_offsets}"
            )
    if position_logcomp_match not in {"range", "mean"}:
        raise ValueError("position_logcomp_match must be 'range' or 'mean'")
    if (
        position_logcomp_match == "mean"
        and lambda_map != POSITION_ENERGY_MULTISCALE_LOGCOMP
    ):
        raise ValueError(
            "position_logcomp_match='mean' is only valid for "
            f"{POSITION_ENERGY_MULTISCALE_LOGCOMP}"
        )
    canonical_lambda_min = _finite_float(lambda_min, "lambda_min")
    canonical_lambda_max = _finite_float(lambda_max, "lambda_max")
    if canonical_lambda_min <= 0.0 or canonical_lambda_max < canonical_lambda_min:
        raise ValueError("lambda range must satisfy 0 < lambda_min <= lambda_max")
    if position_mean_reference_map != CURRENT_LOG_CLIP:
        raise ValueError(
            "position_mean_reference_map currently supports only 'log_clip'"
        )
    canonical_tolerance = _finite_float(
        position_mean_tolerance, "position_mean_tolerance"
    )
    if canonical_tolerance <= 0.0:
        raise ValueError("position_mean_tolerance must be strictly positive")
    # Validate and canonicalize permutation through its public implementation.
    canonical_permutation_seed = _positive_integer(
        lambda_permutation_seed, "lambda_permutation_seed", allow_zero=True
    )
    permutation_indices(1, lambda_permutation, canonical_permutation_seed)
    return (
        lambda_map,
        canonical_head_dim,
        canonical_rope_base,
        canonical_max_length,
        rope_pairing,
        canonical_kappa,
        canonical_offsets,
        canonical_weights,
        position_logcomp_match,
        canonical_lambda_min,
        canonical_lambda_max,
        position_mean_reference_map,
        canonical_tolerance,
        lambda_permutation,
        canonical_permutation_seed,
    )


def _build_from_canonical(configuration: tuple[Any, ...]) -> PAFrequencyProfile:
    (
        lambda_map,
        head_dim,
        rope_base,
        max_length,
        rope_pairing,
        position_kappa,
        position_offsets,
        position_weights,
        position_logcomp_match,
        lambda_min,
        lambda_max,
        position_mean_reference_map,
        position_mean_tolerance,
        lambda_permutation,
        lambda_permutation_seed,
    ) = configuration

    theta = llama_inv_freq_values(head_dim, rope_base)
    # Raw position-energy maps require no logarithmic reference.  Keep the
    # reference only for the legacy bounded/mean-matched maps that report it.
    if lambda_map in RAW_POSITION_ENERGY_MAPS:
        current_normalized = None
        target_mean = None
    else:
        current_normalized, _, current_lambda_sq = current_log_clip_profile(
            theta, lambda_min=lambda_min, lambda_max=lambda_max
        )
        target_mean = mean_angular_multiplier(current_lambda_sq)

    if lambda_map in {POSITION_ENERGY_LF_RAW, CURRENT_LOG_CLIP, CONSTANT_MATCHED, LAMBDA_OFF}:
        energy_type = "lf"
        energy = lf_position_energy(theta)
    elif lambda_map in {
        POSITION_ENERGY_ADJACENT_RAW,
        POSITION_ENERGY_ADJACENT_LOGCOMP,
    }:
        energy_type = "adjacent"
        energy = adjacent_position_energy(theta)
    else:
        energy_type = "multiscale"
        energy = multiscale_position_energy(
            theta,
            position_offsets,
            position_weights,
            max_length=max_length,
        )

    if lambda_map in RAW_POSITION_ENERGY_MAPS:
        normalized = None
    elif lambda_map in {CURRENT_LOG_CLIP, CONSTANT_MATCHED, LAMBDA_OFF}:
        normalized = current_normalized
    else:
        normalized = normalized_log_energy(energy)

    if lambda_map in RAW_POSITION_ENERGY_MAPS:
        base_lambda_sq = raw_position_energy_lambda_sq(energy, position_kappa)
        base_lambda_values = tuple(math.sqrt(value) for value in base_lambda_sq)
    elif lambda_map in LOGCOMP_POSITION_ENERGY_MAPS:
        effective_lambda_max = lambda_max
        if position_logcomp_match == "mean":
            effective_lambda_max = solve_logcomp_lambda_max(
                normalized,
                target_mean,
                lambda_min=lambda_min,
                initial_lambda_max=lambda_max,
                tolerance=position_mean_tolerance,
            )
        base_lambda_values = tuple(
            lambda_min + (effective_lambda_max - lambda_min) * value
            for value in normalized
        )
        base_lambda_sq = tuple(value * value for value in base_lambda_values)
    elif lambda_map == CURRENT_LOG_CLIP:
        _, base_lambda_values, base_lambda_sq = current_log_clip_profile(
            theta, lambda_min=lambda_min, lambda_max=lambda_max
        )
    elif lambda_map == CONSTANT_MATCHED:
        constant_lambda_sq = 1.0 / target_mean
        constant_lambda = math.sqrt(constant_lambda_sq)
        base_lambda_values = (constant_lambda,) * len(theta)
        base_lambda_sq = (constant_lambda_sq,) * len(theta)
    else:
        base_lambda_values = (1.0,) * len(theta)
        base_lambda_sq = (1.0,) * len(theta)

    indices = permutation_indices(
        len(theta), lambda_permutation, lambda_permutation_seed
    )
    lambda_values = tuple(base_lambda_values[index] for index in indices)
    lambda_sq = tuple(base_lambda_sq[index] for index in indices)
    angular_multiplier = tuple(1.0 / value for value in lambda_sq)
    damping_mass = tuple(1.0 - value for value in angular_multiplier)
    if not all(
        math.isfinite(value) and value > 0.0
        for values in (lambda_values, lambda_sq, angular_multiplier)
        for value in values
    ):
        raise ValueError("PA frequency profile contains non-finite/non-positive values")

    return PAFrequencyProfile(
        lambda_map=lambda_map,
        head_dim=head_dim,
        rope_base=rope_base,
        max_length=max_length,
        rope_pairing=rope_pairing,
        position_energy_type=energy_type,
        position_kappa=position_kappa,
        position_offsets=position_offsets,
        position_weights=position_weights,
        position_logcomp_match=position_logcomp_match,
        lambda_min_requested=lambda_min,
        lambda_max_requested=lambda_max,
        mean_reference_map=position_mean_reference_map,
        mean_tolerance=position_mean_tolerance,
        lambda_permutation=lambda_permutation,
        lambda_permutation_seed=lambda_permutation_seed,
        theta=theta,
        position_energy=energy,
        normalized_log_energy=normalized,
        lambda_values=lambda_values,
        lambda_sq=lambda_sq,
        angular_multiplier=angular_multiplier,
        damping_mass=damping_mass,
        target_mean_angular_multiplier=target_mean,
    )


def build_pa_frequency_profile(
    lambda_map: str,
    *,
    head_dim: int,
    rope_base: float = 10_000.0,
    max_length: int = 256,
    rope_pairing: str = "llama",
    position_kappa: float = DEFAULT_POSITION_KAPPA,
    position_offsets: str | Sequence[int] = DEFAULT_POSITION_OFFSETS,
    position_weights: str | Sequence[float] | None = None,
    position_logcomp_match: str = "range",
    lambda_min: float = 1.0,
    lambda_max: float = 4.0,
    position_mean_reference_map: str = CURRENT_LOG_CLIP,
    position_mean_tolerance: float = DEFAULT_MEAN_TOLERANCE,
    lambda_permutation: str = "original",
    lambda_permutation_seed: int = 0,
) -> PAFrequencyProfile:
    """Pure, uncached construction of one immutable PA frequency profile."""

    configuration = _canonical_configuration(
        lambda_map,
        head_dim=head_dim,
        rope_base=rope_base,
        max_length=max_length,
        rope_pairing=rope_pairing,
        position_kappa=position_kappa,
        position_offsets=position_offsets,
        position_weights=position_weights,
        position_logcomp_match=position_logcomp_match,
        lambda_min=lambda_min,
        lambda_max=lambda_max,
        position_mean_reference_map=position_mean_reference_map,
        position_mean_tolerance=position_mean_tolerance,
        lambda_permutation=lambda_permutation,
        lambda_permutation_seed=lambda_permutation_seed,
    )
    return _build_from_canonical(configuration)


@lru_cache(maxsize=None)
def _cached_profile(configuration: tuple[Any, ...]) -> PAFrequencyProfile:
    return _build_from_canonical(configuration)


def get_pa_frequency_profile(
    lambda_map: str,
    *,
    head_dim: int,
    rope_base: float = 10_000.0,
    max_length: int = 256,
    rope_pairing: str = "llama",
    position_kappa: float = DEFAULT_POSITION_KAPPA,
    position_offsets: str | Sequence[int] = DEFAULT_POSITION_OFFSETS,
    position_weights: str | Sequence[float] | None = None,
    position_logcomp_match: str = "range",
    lambda_min: float = 1.0,
    lambda_max: float = 4.0,
    position_mean_reference_map: str = CURRENT_LOG_CLIP,
    position_mean_tolerance: float = DEFAULT_MEAN_TOLERANCE,
    lambda_permutation: str = "original",
    lambda_permutation_seed: int = 0,
) -> PAFrequencyProfile:
    """Return an immutable profile from the full semantic CPU cache."""

    configuration = _canonical_configuration(
        lambda_map,
        head_dim=head_dim,
        rope_base=rope_base,
        max_length=max_length,
        rope_pairing=rope_pairing,
        position_kappa=position_kappa,
        position_offsets=position_offsets,
        position_weights=position_weights,
        position_logcomp_match=position_logcomp_match,
        lambda_min=lambda_min,
        lambda_max=lambda_max,
        position_mean_reference_map=position_mean_reference_map,
        position_mean_tolerance=position_mean_tolerance,
        lambda_permutation=lambda_permutation,
        lambda_permutation_seed=lambda_permutation_seed,
    )
    return _cached_profile(configuration)


def clear_pa_frequency_profile_cache() -> None:
    """Clear the process-local semantic profile cache."""

    _cached_profile.cache_clear()


def pa_frequency_profile_cache_info():
    """Expose ``functools.lru_cache`` statistics for tests/diagnostics."""

    return _cached_profile.cache_info()


# Short aliases for callers that already provide PA-specific context.
build_frequency_profile = build_pa_frequency_profile
get_frequency_profile = get_pa_frequency_profile
clear_frequency_profile_cache = clear_pa_frequency_profile_cache


__all__ = [
    "CONSTANT_MATCHED",
    "CURRENT_LOG_CLIP",
    "DEFAULT_MEAN_TOLERANCE",
    "DEFAULT_POSITION_KAPPA",
    "DEFAULT_POSITION_OFFSETS",
    "LAMBDA_OFF",
    "LOGCOMP_POSITION_ENERGY_MAPS",
    "MAX_BISECTION_ITERATIONS",
    "MULTISCALE_POSITION_ENERGY_MAPS",
    "PAFrequencyProfile",
    "POSITION_ENERGY_ADJACENT_LOGCOMP",
    "POSITION_ENERGY_ADJACENT_RAW",
    "POSITION_ENERGY_LF_RAW",
    "POSITION_ENERGY_MAPS",
    "POSITION_ENERGY_MULTISCALE_LOGCOMP",
    "POSITION_ENERGY_MULTISCALE_RAW",
    "PROFILE_MAPS",
    "RAW_POSITION_ENERGY_MAPS",
    "adjacent_position_energy",
    "build_frequency_profile",
    "build_pa_frequency_profile",
    "clear_frequency_profile_cache",
    "clear_pa_frequency_profile_cache",
    "current_log_clip_profile",
    "current_mean_angular_multiplier",
    "get_frequency_profile",
    "get_pa_frequency_profile",
    "lf_position_energy",
    "logcomp_lambda_profile",
    "logcomp_lambda_sq",
    "mean_angular_multiplier",
    "multiscale_position_energy",
    "normalized_log_energy",
    "pa_frequency_profile_cache_info",
    "parse_position_offsets",
    "parse_position_weights",
    "permutation_indices",
    "raw_position_energy_lambda_sq",
    "solve_logcomp_lambda_max",
]
