import math
import warnings
from typing import Any

import torch

from .pa_frequency_profile import (
    CONSTANT_MATCHED,
    POSITION_ENERGY_MAPS,
    clear_pa_frequency_profile_cache,
    get_pa_frequency_profile,
)
from .rope_layout import resolve_rope_projection_layout


__all__ = [
    "PositionAwareAdam",
    "apply_pa_transform",
    "build_position_aware_param_groups",
    "resolve_tangent_multiplier_endpoints",
]


def apply_pa_transform(
    param: torch.Tensor,
    base_update: torch.Tensor,
    lr: float,
    group: dict[str, Any],
    state: dict[str, Any],
    *,
    stats_engine: "PositionAwareAdam | None" = None,
) -> torch.Tensor:
    """Apply the repository's PA geometry to an optimizer-independent direction.

    Args:
        param: Current 2D or 3D Q/K parameter. Its layout must match the
            ``num_heads``/``head_dim`` metadata in ``group``.
        base_update: Unscaled descent direction with exactly ``param.shape``.
            For example, this may be a bias-corrected Adam direction or a
            fully orthogonalized and shape-adjusted Muon direction.
        lr: Param-group learning rate. PA finite retractions and clipping use
            this value internally exactly once.
        group: PA metadata/configuration. Score-metric polar transforms may
            additionally provide the current per-frequency tensor as
            ``group["pa_score_metric_a"]`` (or Q/K-specific
            ``pa_score_metric_a_q``/``pa_score_metric_a_k``).
        state: Per-parameter state. ``first_order_regularized`` may initialize
            ``pa_tau_sq``. Base-direction polar modes only read ``step`` for
            warmup and never create or transport Adam/polar moment tensors.
        stats_engine: Optional existing PA optimizer instance. Supplying it
            reuses that optimizer's enabled low-frequency PA statistics and
            score-sensitivity metric without allocating reference Adam state.

    Returns:
        A float32 tensor with ``param.shape`` containing the PA-transformed
        descent direction *without* the learning-rate factor. A caller applies
        it as ``param.add_(direction, alpha=-lr)``. When ``lr == 0`` the result
        is an all-zero tensor, avoiding division by zero.

    This function does not mutate ``param`` or ``base_update``. Decoupled
    weight decay is intentionally outside its contract; callers that need the
    historical PA-AdamW ordering should decay ``param`` before calling it.
    """

    data, _, updated = _compute_pa_updated_data(
        param,
        base_update,
        lr,
        group,
        state,
        engine=stats_engine,
    )
    if lr == 0.0:
        return torch.zeros_like(data, dtype=torch.float32)
    return (data - updated).div(float(lr))


def _get_model_config(model: torch.nn.Module) -> Any:
    module = getattr(model, "module", model)
    config = getattr(module, "config", None)
    if config is None:
        raise ValueError("PositionAwareAdam needs model.config to infer RoPE head layout.")
    return config


def _rope_qk_kind(name: str) -> str | None:
    if name.endswith(".q_proj.weight") or name.endswith(".q_proj_weight"):
        return "q"
    if name.endswith(".k_proj.weight") or name.endswith(".k_proj_weight"):
        return "k"
    return None


def _is_rope_qk_param(name: str, param: torch.nn.Parameter, num_heads: int, head_dim: int) -> bool:
    if not param.requires_grad:
        return False

    if _rope_qk_kind(name) is None:
        return False

    if param.ndim == 2:
        return param.shape[0] == num_heads * head_dim

    # Low-rank variants in this repo split one logical W_Q/W_K across multiple
    # tensors. Only enable the geometric update when a 3D tensor already holds a
    # full per-head RoPE dimension, so we do not pair dimensions across the wrong
    # parameters.
    if param.ndim == 3:
        return param.shape[0] == num_heads and param.shape[1] == head_dim

    return False


def resolve_tangent_multiplier_endpoints(
    objective: str,
    strength: float,
    custom_high: float,
    custom_low: float,
) -> tuple[float, float]:
    if not 0.0 <= strength < 1.0:
        raise ValueError(f"pa_frequency_strength must satisfy 0 <= strength < 1, got {strength}")
    if strength > 0.2:
        warnings.warn(
            "pa_frequency_strength is greater than 0.2; this is allowed but may be a strong prior.",
            stacklevel=2,
        )

    if objective == "effective_position_alignment":
        a_high = 1.0
        a_low = 1.0 - strength
    elif objective == "low_frequency_favoring":
        a_high = 1.0 - strength
        a_low = 1.0
    elif objective == "custom":
        a_high = custom_high
        a_low = custom_low
    else:
        raise ValueError(
            "pa_frequency_objective must be 'effective_position_alignment', "
            "'low_frequency_favoring', or 'custom'"
        )

    if a_high <= 0.0 or a_low <= 0.0:
        raise ValueError(
            "Tangential multipliers must be strictly positive, got "
            f"high={a_high}, low={a_low}"
        )
    return float(a_high), float(a_low)


def _validate_position_profile_options(
    *,
    lambda_map: str,
    position_kappa: float,
    position_offsets,
    position_weights,
    position_logcomp_match: str,
    position_mean_reference_map: str,
    position_mean_tolerance: float,
    position_sequence_length: int | None,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    if not math.isfinite(float(position_kappa)) or float(position_kappa) < 0.0:
        raise ValueError("position_kappa must be finite and >= 0")
    offsets = tuple(position_offsets)
    weights = (
        (1.0,) * len(offsets)
        if position_weights is None
        else tuple(float(weight) for weight in position_weights)
    )
    if not offsets or any(
        isinstance(offset, bool) or not isinstance(offset, int) or offset <= 0
        for offset in offsets
    ):
        raise ValueError("position_offsets must contain positive integers")
    if len(set(offsets)) != len(offsets):
        raise ValueError("position_offsets must not contain duplicate values")
    if len(weights) != len(offsets):
        raise ValueError("position_weights must match position_offsets length")
    if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
        raise ValueError("position_weights must be finite and nonnegative")
    weight_sum = sum(weights)
    if not math.isfinite(weight_sum) or weight_sum <= 0.0:
        raise ValueError("position_weights must have a positive finite sum")
    if position_sequence_length is not None and lambda_map in {
        "position_energy_multiscale_raw",
        "position_energy_multiscale_logcomp",
    }:
        if int(position_sequence_length) <= 1:
            raise ValueError("position_sequence_length must be greater than 1")
        if max(offsets) > int(position_sequence_length) - 1:
            raise ValueError(
                "position_offsets cannot exceed position_sequence_length - 1"
            )
    if position_logcomp_match not in {"range", "mean"}:
        raise ValueError("position_logcomp_match must be 'range' or 'mean'")
    if (
        position_logcomp_match == "mean"
        and lambda_map != "position_energy_multiscale_logcomp"
    ):
        raise ValueError(
            "position_logcomp_match='mean' is only valid for "
            "position_energy_multiscale_logcomp"
        )
    if position_mean_reference_map != "log_clip":
        raise ValueError("position_mean_reference_map currently supports only 'log_clip'")
    if (
        not math.isfinite(float(position_mean_tolerance))
        or float(position_mean_tolerance) <= 0.0
    ):
        raise ValueError("position_mean_tolerance must be finite and > 0")
    # Preserve the caller's exact tuple here.  The shared float64 profile
    # builder performs the single canonical normalization used by both the
    # startup artifact and the optimizer cache; normalizing at both layers can
    # otherwise move custom weights by one binary64 ulp.
    return tuple(int(offset) for offset in offsets), weights


def build_position_aware_param_groups(
    model: torch.nn.Module,
    *,
    rope_base: float = 10000.0,
    rope_pairing: str = "llama",
    pa_apply_to: str = "qk",
    pa_adamw_decay_order: str | None = None,
    lambda_map: str = "position_energy_lf_raw",
    lambda_min: float = 1.0,
    lambda_max: float = 4.0,
    lambda_permutation: str = "original",
    lambda_permutation_seed: int = 0,
    position_kappa: float = 15.0,
    position_offsets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128),
    position_weights: tuple[float, ...] | None = None,
    position_logcomp_match: str = "range",
    position_mean_reference_map: str = "log_clip",
    position_mean_tolerance: float = 1e-12,
    position_sequence_length: int | None = None,
    theta_clip: float = 0.25,
    scale_clip: float = 0.25,
    radius_eps: float = 1e-8,
    pa_precondition_scope: str = "angular",
    pa_update_mode: str = "scale_rotate",
    pa_tau_ratio: float = 0.01,
    pa_frequency_objective: str = "custom",
    pa_frequency_strength: float = 0.1,
    pa_tangent_multiplier_high: float = 1.0,
    pa_tangent_multiplier_low: float = 1.0,
    pa_r_floor: float = 1e-2,
    pa_r_hard_min: float = 1e-6,
    pa_r_sqrt_eps: float = 1e-12,
    pa_radial_lr_mult: float = 1.0,
    pa_angular_lr_mult: float = 1.0,
    pa_polar_warmup_steps: int = 0,
    pa_trust_region: bool = True,
    pa_preserve_direction: bool = True,
    pa_trust_radial_relative: float = 5e-2,
    pa_trust_angular_max: float = 2e-2,
    pa_independent_phi_clip: bool = False,
    pa_independent_radial_clip: bool = False,
    pa_transport_momentum: bool = True,
    pa_transport_second_moment: bool = True,
    pa_score_metric: bool = False,
    pa_lambda_metric: bool = False,
) -> list[dict[str, Any]]:
    """Split model parameters into RoPE-aware Q/K params and ordinary Adam params."""

    if pa_lambda_metric and pa_score_metric:
        raise ValueError("pa_lambda_metric and pa_score_metric cannot both be enabled.")
    if pa_apply_to not in {"qk", "q", "k", "none"}:
        raise ValueError("pa_apply_to must be 'qk', 'q', 'k', or 'none'.")
    if pa_adamw_decay_order not in {None, "pa_then_decay", "decay_then_pa"}:
        raise ValueError(
            "pa_adamw_decay_order must be 'pa_then_decay' or 'decay_then_pa'."
        )
    if pa_precondition_scope not in {"angular", "radial", "both"}:
        raise ValueError(
            "pa_precondition_scope must be 'angular', 'radial', or 'both'."
        )
    if (pa_lambda_metric or pa_score_metric) and pa_apply_to != "qk":
        raise ValueError("PA score/lambda metrics currently require pa_apply_to='qk'.")
    if lambda_map not in {
        "log_clip",
        "linear_clip",
        "log_sq_clip",
        "log1p_sq_clip",
        "rope_theta_raw",
        "none",
        "tangent_log_interp",
        "position_energy_lf_raw",
        "position_energy_adjacent_raw",
        "position_energy_multiscale_raw",
        "position_energy_adjacent_logcomp",
        "position_energy_multiscale_logcomp",
        "constant_matched",
    }:
        raise ValueError(
            "lambda_map must be 'log_clip', 'linear_clip', 'log_sq_clip', "
            "'log1p_sq_clip', 'rope_theta_raw', 'none', or 'tangent_log_interp'"
        )
    if lambda_permutation not in {"original", "reverse", "random"}:
        raise ValueError(
            "lambda_permutation must be 'original', 'reverse', or 'random'"
        )
    if lambda_permutation_seed < 0:
        raise ValueError("lambda_permutation_seed must be >= 0")
    if lambda_map not in {
        "tangent_log_interp",
        "rope_theta_raw",
        "position_energy_lf_raw",
        "position_energy_adjacent_raw",
        "position_energy_multiscale_raw",
    } and (
        lambda_min <= 0.0 or lambda_max <= 0.0 or lambda_max < lambda_min
    ):
        raise ValueError("lambda_min/lambda_max must satisfy 0 < lambda_min <= lambda_max")
    position_offsets, position_weights = _validate_position_profile_options(
        lambda_map=lambda_map,
        position_kappa=position_kappa,
        position_offsets=position_offsets,
        position_weights=position_weights,
        position_logcomp_match=position_logcomp_match,
        position_mean_reference_map=position_mean_reference_map,
        position_mean_tolerance=position_mean_tolerance,
        position_sequence_length=position_sequence_length,
    )
    if pa_update_mode not in {"scale_rotate", "first_order", "first_order_regularized", "polar_riemannian", "polar_riemannian_adamw"}:
        raise ValueError(
            "pa_update_mode must be 'scale_rotate', 'first_order', "
            "'first_order_regularized', 'polar_riemannian', or 'polar_riemannian_adamw'"
        )
    if pa_tau_ratio < 0.0:
        raise ValueError(f"pa_tau_ratio must be >= 0.0, got {pa_tau_ratio}")
    if pa_update_mode == "first_order_regularized" and pa_tau_ratio <= 0.0:
        raise ValueError("pa_tau_ratio must be > 0.0 for first_order_regularized")
    if pa_r_floor <= 0.0:
        raise ValueError(f"pa_r_floor must be > 0.0, got {pa_r_floor}")
    if pa_r_hard_min < 0.0:
        raise ValueError(f"pa_r_hard_min must be >= 0.0, got {pa_r_hard_min}")
    if pa_r_sqrt_eps <= 0.0:
        raise ValueError(f"pa_r_sqrt_eps must be > 0.0, got {pa_r_sqrt_eps}")
    if pa_radial_lr_mult < 0.0 or pa_angular_lr_mult < 0.0:
        raise ValueError("pa_radial_lr_mult and pa_angular_lr_mult must be >= 0.0")
    if pa_polar_warmup_steps < 0:
        raise ValueError("pa_polar_warmup_steps in param groups must be resolved to >= 0")
    if pa_trust_radial_relative <= 0.0:
        raise ValueError(f"pa_trust_radial_relative must be > 0.0, got {pa_trust_radial_relative}")
    if pa_trust_angular_max <= 0.0:
        raise ValueError(f"pa_trust_angular_max must be > 0.0, got {pa_trust_angular_max}")
    tangent_multiplier_high, tangent_multiplier_low = resolve_tangent_multiplier_endpoints(
        pa_frequency_objective,
        pa_frequency_strength,
        pa_tangent_multiplier_high,
        pa_tangent_multiplier_low,
    )
    if lambda_map == "tangent_log_interp" and (tangent_multiplier_high > 1.0 or tangent_multiplier_low > 1.0):
        warnings.warn(
            "Some tangential multipliers are greater than 1. "
            "The PA preconditioner may amplify tangential Adam directions.",
            stacklevel=2,
        )

    config = _get_model_config(model)
    layout = resolve_rope_projection_layout(config)
    head_dim = layout.head_dim
    if (pa_lambda_metric or pa_score_metric) and layout.is_gqa:
        raise ValueError(
            "PA score/lambda metrics are not validated for grouped-query attention; "
            "disable them for Qwen3 runs."
        )

    q_rope_params = []
    k_rope_params = []
    ordinary_params = []
    target_kinds = {
        "qk": {"q", "k"},
        "q": {"q"},
        "k": {"k"},
        "none": set(),
    }[pa_apply_to]
    matched_kinds: set[str] = set()
    incompatible_targets: list[str] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        named_kind = _rope_qk_kind(name)
        expected_heads = (
            layout.heads_for(named_kind) if named_kind is not None else None
        )
        if (
            named_kind in target_kinds
            and not _is_rope_qk_param(name, param, expected_heads, head_dim)
        ):
            incompatible_targets.append(f"{name}: shape={tuple(param.shape)}")
        if named_kind is not None and _is_rope_qk_param(
            name, param, expected_heads, head_dim
        ):
            kind = named_kind
            if kind in target_kinds:
                matched_kinds.add(kind)
                if kind == "q":
                    q_rope_params.append(param)
                elif kind == "k":
                    k_rope_params.append(param)
            else:
                ordinary_params.append(param)
        else:
            ordinary_params.append(param)

    if incompatible_targets:
        raise ValueError(
            "PA target selection found incompatible trainable projection weights: "
            + "; ".join(incompatible_targets)
        )
    missing_kinds = target_kinds - matched_kinds
    if missing_kinds:
        raise ValueError(
            "PA target selection did not find compatible projection weights for: "
            f"{sorted(missing_kinds)}. Check the model layout and --pa_apply_to."
        )

    groups: list[dict[str, Any]] = []
    rope_group_common = {
        "position_aware": True,
        "head_dim": head_dim,
        "rope_base": rope_base,
        "rope_pairing": rope_pairing,
        "pa_apply_to": pa_apply_to,
        "lambda_map": lambda_map,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "lambda_permutation": lambda_permutation,
        "lambda_permutation_seed": lambda_permutation_seed,
        "position_kappa": position_kappa,
        "position_offsets": position_offsets,
        "position_weights": position_weights,
        "position_logcomp_match": position_logcomp_match,
        "position_mean_reference_map": position_mean_reference_map,
        "position_mean_tolerance": position_mean_tolerance,
        "position_sequence_length": position_sequence_length,
        "theta_clip": theta_clip,
        "scale_clip": scale_clip,
        "radius_eps": radius_eps,
        "pa_precondition_scope": pa_precondition_scope,
        "pa_update_mode": pa_update_mode,
        "pa_tau_ratio": pa_tau_ratio,
        "frequency_objective": pa_frequency_objective,
        "frequency_strength": pa_frequency_strength,
        "tangent_multiplier_high": tangent_multiplier_high,
        "tangent_multiplier_low": tangent_multiplier_low,
        "pa_r_floor": pa_r_floor,
        "pa_r_hard_min": pa_r_hard_min,
        "pa_r_sqrt_eps": pa_r_sqrt_eps,
        "pa_radial_lr_mult": pa_radial_lr_mult,
        "pa_angular_lr_mult": pa_angular_lr_mult,
        "pa_polar_warmup_steps": pa_polar_warmup_steps,
        "pa_trust_region": pa_trust_region,
        "pa_preserve_direction": pa_preserve_direction,
        "pa_trust_radial_relative": pa_trust_radial_relative,
        "pa_trust_angular_max": pa_trust_angular_max,
        "pa_independent_phi_clip": pa_independent_phi_clip,
        "pa_independent_radial_clip": pa_independent_radial_clip,
        "pa_transport_momentum": pa_transport_momentum,
        "pa_transport_second_moment": pa_transport_second_moment,
        "pa_score_metric": pa_score_metric,
        "pa_lambda_metric": pa_lambda_metric,
    }
    if pa_adamw_decay_order is not None:
        rope_group_common["pa_adamw_decay_order"] = pa_adamw_decay_order
    if pa_score_metric or layout.is_gqa:
        if q_rope_params:
            groups.append(
                {
                    **rope_group_common,
                    "params": q_rope_params,
                    "num_heads": layout.query_heads,
                    "rope_qk_kind": "q",
                }
            )
        if k_rope_params:
            groups.append(
                {
                    **rope_group_common,
                    "params": k_rope_params,
                    "num_heads": layout.key_value_heads,
                    "rope_qk_kind": "k",
                }
            )
    elif q_rope_params or k_rope_params:
        groups.append(
            {
                **rope_group_common,
                "params": q_rope_params + k_rope_params,
                "num_heads": layout.query_heads,
            }
        )
    if ordinary_params:
        groups.append(
            {
                "params": ordinary_params,
                "position_aware": False,
                "pa_apply_to": pa_apply_to,
            }
        )

    return groups


class PositionAwareAdam(torch.optim.Optimizer):
    """Adam with a RoPE position-aware geometric update for W_Q/W_K only.

    Adam moments are still computed in the ordinary Cartesian parameter space.
    For groups marked with ``position_aware=True``, the bias-corrected Adam
    direction is then interpreted as ``g_x, g_y`` in the derivation from
    ``position-aware.md`` and applied through the scale-rotate retraction.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        decoupled_weight_decay: bool = False,
        pa_adamw_decay_order: str = "decay_then_pa",
        maximize: bool = False,
        rope_base: float = 10000.0,
        rope_pairing: str = "llama",
        lambda_map: str = "position_energy_lf_raw",
        lambda_min: float = 1.0,
        lambda_max: float = 4.0,
        lambda_permutation: str = "original",
        lambda_permutation_seed: int = 0,
        position_kappa: float = 15.0,
        position_offsets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128),
        position_weights: tuple[float, ...] | None = None,
        position_logcomp_match: str = "range",
        position_mean_reference_map: str = "log_clip",
        position_mean_tolerance: float = 1e-12,
        position_sequence_length: int | None = None,
        theta_clip: float = 0.25,
        scale_clip: float = 0.25,
        radius_eps: float = 1e-8,
        pa_precondition_scope: str = "angular",
        pa_update_mode: str = "scale_rotate",
        pa_tau_ratio: float = 0.01,
        frequency_objective: str = "custom",
        frequency_strength: float = 0.1,
        tangent_multiplier_high: float = 1.0,
        tangent_multiplier_low: float = 1.0,
        pa_r_floor: float = 1e-2,
        pa_r_hard_min: float = 1e-6,
        pa_r_sqrt_eps: float = 1e-12,
        pa_radial_lr_mult: float = 1.0,
        pa_angular_lr_mult: float = 1.0,
        pa_polar_warmup_steps: int = 0,
        pa_trust_region: bool = True,
        pa_preserve_direction: bool = True,
        pa_trust_radial_relative: float = 5e-2,
        pa_trust_angular_max: float = 2e-2,
        pa_independent_phi_clip: bool = False,
        pa_independent_radial_clip: bool = False,
        pa_transport_momentum: bool = True,
        pa_transport_second_moment: bool = True,
        pa_score_metric: bool = False,
        pa_lambda_metric: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if pa_adamw_decay_order not in {"pa_then_decay", "decay_then_pa"}:
            raise ValueError(
                "pa_adamw_decay_order must be 'pa_then_decay' or 'decay_then_pa'."
            )
        if rope_base <= 1.0:
            raise ValueError(f"rope_base must be > 1.0, got {rope_base}")
        if rope_pairing not in {"llama", "adjacent"}:
            raise ValueError("rope_pairing must be either 'llama' or 'adjacent'")
        if lambda_map not in {
            "log_clip",
            "linear_clip",
            "log_sq_clip",
            "log1p_sq_clip",
            "rope_theta_raw",
            "none",
            "tangent_log_interp",
            "position_energy_lf_raw",
            "position_energy_adjacent_raw",
            "position_energy_multiscale_raw",
            "position_energy_adjacent_logcomp",
            "position_energy_multiscale_logcomp",
            "constant_matched",
        }:
            raise ValueError(
                "lambda_map must be 'log_clip', 'linear_clip', 'log_sq_clip', "
                "'log1p_sq_clip', 'rope_theta_raw', 'none', or 'tangent_log_interp'"
            )
        if lambda_permutation not in {"original", "reverse", "random"}:
            raise ValueError(
                "lambda_permutation must be 'original', 'reverse', or 'random'"
            )
        if lambda_permutation_seed < 0:
            raise ValueError("lambda_permutation_seed must be >= 0")
        if lambda_map not in {
            "tangent_log_interp",
            "rope_theta_raw",
            "position_energy_lf_raw",
            "position_energy_adjacent_raw",
            "position_energy_multiscale_raw",
        } and (
            lambda_min <= 0.0 or lambda_max <= 0.0 or lambda_max < lambda_min
        ):
            raise ValueError("lambda_min/lambda_max must satisfy 0 < lambda_min <= lambda_max")
        position_offsets, position_weights = _validate_position_profile_options(
            lambda_map=lambda_map,
            position_kappa=position_kappa,
            position_offsets=position_offsets,
            position_weights=position_weights,
            position_logcomp_match=position_logcomp_match,
            position_mean_reference_map=position_mean_reference_map,
            position_mean_tolerance=position_mean_tolerance,
            position_sequence_length=position_sequence_length,
        )
        if radius_eps <= 0.0:
            raise ValueError(f"radius_eps must be > 0.0, got {radius_eps}")
        if pa_precondition_scope not in {"angular", "radial", "both"}:
            raise ValueError(
                "pa_precondition_scope must be 'angular', 'radial', or 'both'."
            )
        if pa_update_mode not in {"scale_rotate", "first_order", "first_order_regularized", "polar_riemannian", "polar_riemannian_adamw"}:
            raise ValueError(
                "pa_update_mode must be 'scale_rotate', 'first_order', "
                "'first_order_regularized', 'polar_riemannian', or 'polar_riemannian_adamw'"
            )
        if pa_tau_ratio < 0.0:
            raise ValueError(f"pa_tau_ratio must be >= 0.0, got {pa_tau_ratio}")
        if pa_update_mode == "first_order_regularized" and pa_tau_ratio <= 0.0:
            raise ValueError("pa_tau_ratio must be > 0.0 for first_order_regularized")
        if pa_r_floor <= 0.0:
            raise ValueError(f"pa_r_floor must be > 0.0, got {pa_r_floor}")
        if pa_r_hard_min < 0.0:
            raise ValueError(f"pa_r_hard_min must be >= 0.0, got {pa_r_hard_min}")
        if pa_r_sqrt_eps <= 0.0:
            raise ValueError(f"pa_r_sqrt_eps must be > 0.0, got {pa_r_sqrt_eps}")
        if pa_radial_lr_mult < 0.0 or pa_angular_lr_mult < 0.0:
            raise ValueError("pa_radial_lr_mult and pa_angular_lr_mult must be >= 0.0")
        if pa_polar_warmup_steps < 0:
            raise ValueError("pa_polar_warmup_steps in optimizer defaults must be resolved to >= 0")
        if pa_trust_radial_relative <= 0.0:
            raise ValueError(f"pa_trust_radial_relative must be > 0.0, got {pa_trust_radial_relative}")
        if pa_trust_angular_max <= 0.0:
            raise ValueError(f"pa_trust_angular_max must be > 0.0, got {pa_trust_angular_max}")
        if pa_lambda_metric and pa_score_metric:
            raise ValueError("pa_lambda_metric and pa_score_metric cannot both be enabled.")
        resolved_high, resolved_low = resolve_tangent_multiplier_endpoints(
            frequency_objective,
            frequency_strength,
            tangent_multiplier_high,
            tangent_multiplier_low,
        )
        if lambda_map == "tangent_log_interp" and (resolved_high > 1.0 or resolved_low > 1.0):
            warnings.warn(
                "Some tangential multipliers are greater than 1. "
                "The PA preconditioner may amplify tangential Adam directions.",
                stacklevel=2,
            )

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "decoupled_weight_decay": decoupled_weight_decay,
            "maximize": maximize,
            "position_aware": False,
            "pa_apply_to": "qk",
            "pa_transform_enabled": True,
            "num_heads": None,
            "head_dim": None,
            "rope_base": rope_base,
            "rope_pairing": rope_pairing,
            "lambda_map": lambda_map,
            "lambda_min": lambda_min,
            "lambda_max": lambda_max,
            "lambda_permutation": lambda_permutation,
            "lambda_permutation_seed": lambda_permutation_seed,
            "position_kappa": position_kappa,
            "position_offsets": position_offsets,
            "position_weights": position_weights,
            "position_logcomp_match": position_logcomp_match,
            "position_mean_reference_map": position_mean_reference_map,
            "position_mean_tolerance": position_mean_tolerance,
            "position_sequence_length": position_sequence_length,
            "theta_clip": theta_clip,
            "scale_clip": scale_clip,
            "radius_eps": radius_eps,
            "pa_precondition_scope": pa_precondition_scope,
            "pa_update_mode": pa_update_mode,
            "pa_tau_ratio": pa_tau_ratio,
            "frequency_objective": frequency_objective,
            "frequency_strength": frequency_strength,
            "tangent_multiplier_high": resolved_high,
            "tangent_multiplier_low": resolved_low,
            "pa_r_floor": pa_r_floor,
            "pa_r_hard_min": pa_r_hard_min,
            "pa_r_sqrt_eps": pa_r_sqrt_eps,
            "pa_radial_lr_mult": pa_radial_lr_mult,
            "pa_angular_lr_mult": pa_angular_lr_mult,
            "pa_polar_warmup_steps": pa_polar_warmup_steps,
            "pa_trust_region": pa_trust_region,
            "pa_preserve_direction": pa_preserve_direction,
            "pa_trust_radial_relative": pa_trust_radial_relative,
            "pa_trust_angular_max": pa_trust_angular_max,
            "pa_independent_phi_clip": pa_independent_phi_clip,
            "pa_independent_radial_clip": pa_independent_radial_clip,
            "pa_transport_momentum": pa_transport_momentum,
            "pa_transport_second_moment": pa_transport_second_moment,
            "pa_score_metric": pa_score_metric,
            "pa_lambda_metric": pa_lambda_metric,
            "rope_qk_kind": None,
        }
        super().__init__(params, defaults)
        pa_decay_orders: set[str] = set()
        for group in self.param_groups:
            if group.get("pa_lambda_metric", False) and group.get("pa_score_metric", False):
                raise ValueError("pa_lambda_metric and pa_score_metric cannot both be enabled.")
            is_pa_adamw_group = (
                group.get("position_aware", False)
                and group.get("decoupled_weight_decay", False)
                and group.get("optimizer_kind") != "pa_muon_qk"
            )
            if is_pa_adamw_group:
                group.setdefault("pa_adamw_decay_order", pa_adamw_decay_order)
            decay_order = group.get("pa_adamw_decay_order", "decay_then_pa")
            if decay_order not in {"pa_then_decay", "decay_then_pa"}:
                raise ValueError(
                    "Position-aware parameter groups require pa_adamw_decay_order "
                    "to be 'pa_then_decay' or 'decay_then_pa'."
                )
            if is_pa_adamw_group:
                pa_decay_orders.add(decay_order)
        if len(pa_decay_orders) > 1:
            raise ValueError(
                "Position-aware parameter groups disagree on pa_adamw_decay_order: "
                f"{sorted(pa_decay_orders)}."
            )
        self.pa_log_stats = False
        self.pa_log_stats_samples = 4096
        self._pa_stats_parts: list[dict[str, Any]] = []
        self._pa_latest_stats: dict[str, Any] = {}
        self._lambda_permutation_cache: dict[
            tuple[int, int, str, int | None], torch.Tensor
        ] = {}
        self._lambda_profile_device_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self.score_metric_a_q: torch.Tensor | None = None
        self.score_metric_a_k: torch.Tensor | None = None
        # Compact globally aggregated raw score EMA. PA-Muon persists these
        # vectors so the model-side non-persistent instrumentation can be
        # reconstructed after a checkpoint load.
        self.score_metric_s_q: torch.Tensor | None = None
        self.score_metric_s_k: torch.Tensor | None = None

    def state_dict(self) -> dict[str, Any]:
        state_dict = super().state_dict()
        metric_tensors = {
            "a_q": self.score_metric_a_q,
            "a_k": self.score_metric_a_k,
            "s_q": self.score_metric_s_q,
            "s_k": self.score_metric_s_k,
        }
        if any(value is not None for value in metric_tensors.values()):
            if (
                self.score_metric_a_q is None
                or self.score_metric_a_k is None
                or (self.score_metric_s_q is None) != (self.score_metric_s_k is None)
            ):
                raise RuntimeError(
                    "Incomplete PA score-sensitivity state: a_q/a_k are required and "
                    "optional s_q/s_k tensors must be paired"
                )
            state_dict["pa_score_metric_state"] = {
                key: value.detach().clone()
                for key, value in metric_tensors.items()
                if value is not None
            }
        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        score_metric_state = state_dict.get("pa_score_metric_state")
        if score_metric_state is not None:
            metric_keys = set(score_metric_state)
            if metric_keys not in ({"a_q", "a_k"}, {"a_q", "a_k", "s_q", "s_k"}) or not all(
                isinstance(score_metric_state[key], torch.Tensor) for key in metric_keys
            ):
                raise ValueError(
                    "Invalid PA score-metric checkpoint state; expected a_q/a_k "
                    "and optional s_q/s_k tensor pairs"
                )
            metric_tensors = [score_metric_state[key] for key in sorted(metric_keys)]
            if any(tensor.ndim != 1 or tensor.numel() == 0 for tensor in metric_tensors):
                raise ValueError(
                    "PA score-metric checkpoint tensors must be nonempty 1D vectors"
                )
            if len({tensor.numel() for tensor in metric_tensors}) != 1:
                raise ValueError("PA score-metric checkpoint tensors must have matching shapes")
            if any(not torch.isfinite(tensor).all() for tensor in metric_tensors):
                raise ValueError("PA score-metric checkpoint contains NaN or Inf")
            if any((score_metric_state[key] <= 0).any() for key in ("a_q", "a_k")):
                raise ValueError("PA score-metric a_q/a_k values must be positive")
            if "s_q" in score_metric_state and any(
                (score_metric_state[key] < 0).any() for key in ("s_q", "s_k")
            ):
                raise ValueError("PA score-metric s_q/s_k values must be nonnegative")

        checkpoint_groups = state_dict.get("param_groups")
        if isinstance(checkpoint_groups, list):
            migrated_groups = []
            checkpoint_decay_orders: set[str] = set()
            for checkpoint_group in checkpoint_groups:
                if not isinstance(checkpoint_group, dict):
                    raise ValueError(
                        "PositionAwareAdam checkpoint param_groups must contain dictionaries."
                    )
                group = dict(checkpoint_group)
                is_pa_adamw_group = (
                    group.get("position_aware", False)
                    and group.get("decoupled_weight_decay", False)
                    and group.get("optimizer_kind") != "pa_muon_qk"
                )
                if is_pa_adamw_group:
                    # Missing metadata denotes a checkpoint from the historical
                    # implementation, whose only ordering was decay-then-PA.
                    group.setdefault("pa_adamw_decay_order", "decay_then_pa")
                    decay_order = group["pa_adamw_decay_order"]
                    if decay_order not in {"pa_then_decay", "decay_then_pa"}:
                        raise ValueError(
                            "Loaded PositionAwareAdam state has an invalid "
                            f"pa_adamw_decay_order={decay_order!r}."
                        )
                    checkpoint_decay_orders.add(decay_order)
                migrated_groups.append(group)
            if len(checkpoint_decay_orders) > 1:
                raise ValueError(
                    "Loaded position-aware parameter groups disagree on "
                    "pa_adamw_decay_order: "
                    f"{sorted(checkpoint_decay_orders)}."
                )
            migrated_state_dict = dict(state_dict)
            migrated_state_dict["param_groups"] = migrated_groups
            state_dict = migrated_state_dict

        super().load_state_dict(state_dict)
        self.score_metric_a_q = None
        self.score_metric_a_k = None
        self.score_metric_s_q = None
        self.score_metric_s_k = None
        if score_metric_state is not None:
            self.score_metric_a_q = score_metric_state["a_q"].detach().float()
            self.score_metric_a_k = score_metric_state["a_k"].detach().float()
            if "s_q" in score_metric_state:
                self.score_metric_s_q = score_metric_state["s_q"].detach().float()
                self.score_metric_s_k = score_metric_state["s_k"].detach().float()

        for group in self.param_groups:
            if (
                group.get("position_aware", False)
                and group.get("decoupled_weight_decay", False)
                and group.get("optimizer_kind") != "pa_muon_qk"
            ):
                # Checkpoints created before decay-order selection implemented
                # the decay-then-PA base point unconditionally.
                group.setdefault("pa_adamw_decay_order", "decay_then_pa")
            group.setdefault("lambda_permutation", "original")
            group.setdefault("lambda_permutation_seed", 0)
            group.setdefault("position_kappa", 16.0)
            group.setdefault(
                "position_offsets", (1, 2, 4, 8, 16, 32, 64, 128)
            )
            group.setdefault("position_weights", (0.125,) * 8)
            group.setdefault("position_logcomp_match", "range")
            group.setdefault("position_mean_reference_map", "log_clip")
            group.setdefault("position_mean_tolerance", 1e-12)
            group.setdefault("position_sequence_length", None)
            group.setdefault("pa_precondition_scope", "angular")
            group.setdefault("frequency_objective", "custom")
            group.setdefault("frequency_strength", 0.0)
            group.setdefault("tangent_multiplier_high", 1.0)
            group.setdefault("tangent_multiplier_low", 1.0)
            group.setdefault("pa_r_floor", 1e-2)
            group.setdefault("pa_r_hard_min", 1e-6)
            group.setdefault("pa_r_sqrt_eps", 1e-12)
            group.setdefault("pa_radial_lr_mult", 1.0)
            group.setdefault("pa_angular_lr_mult", 1.0)
            group.setdefault("pa_polar_warmup_steps", 0)
            group.setdefault("pa_trust_region", True)
            group.setdefault("pa_preserve_direction", True)
            group.setdefault("pa_trust_radial_relative", 5e-2)
            group.setdefault("pa_trust_angular_max", 2e-2)
            group.setdefault("pa_independent_phi_clip", False)
            group.setdefault("pa_independent_radial_clip", False)
            group.setdefault("pa_transport_momentum", True)
            group.setdefault("pa_transport_second_moment", True)
            group.setdefault("pa_score_metric", False)
            group.setdefault("pa_lambda_metric", False)
            group.setdefault("rope_qk_kind", None)
            group.setdefault("pa_apply_to", "qk")
            group.setdefault("pa_transform_enabled", True)
        pa_decay_orders = {
            group["pa_adamw_decay_order"]
            for group in self.param_groups
            if (
                group.get("position_aware", False)
                and group.get("decoupled_weight_decay", False)
                and group.get("optimizer_kind") != "pa_muon_qk"
            )
        }
        if not pa_decay_orders.issubset({"pa_then_decay", "decay_then_pa"}):
            raise ValueError(
                "Loaded PositionAwareAdam state has an invalid "
                f"pa_adamw_decay_order: {sorted(pa_decay_orders)}."
            )
        if len(pa_decay_orders) > 1:
            raise ValueError(
                "Loaded position-aware parameter groups disagree on "
                f"pa_adamw_decay_order: {sorted(pa_decay_orders)}."
            )
        self._lambda_permutation_cache.clear()
        self._lambda_profile_device_cache.clear()
        clear_pa_frequency_profile_cache()

    @torch.no_grad()
    def set_score_sensitivity_metric(
        self,
        a_q: torch.Tensor,
        a_k: torch.Tensor,
        s_q: torch.Tensor | None = None,
        s_k: torch.Tensor | None = None,
    ) -> None:
        self.score_metric_a_q = a_q.detach().float()
        self.score_metric_a_k = a_k.detach().float()
        if (s_q is None) != (s_k is None):
            raise ValueError("Score-sensitivity raw S_q and S_k must be provided together.")
        if s_q is not None:
            self.score_metric_s_q = s_q.detach().float()
            self.score_metric_s_k = s_k.detach().float()

    def _score_metric_for_group(self, group: dict[str, Any]) -> torch.Tensor | None:
        if not group.get("pa_score_metric", False):
            return None
        kind = group.get("rope_qk_kind", None)
        if kind == "q":
            return self.score_metric_a_q
        if kind == "k":
            return self.score_metric_a_k
        return None

    def _lambda_metric_a_for_group(
        self,
        *,
        num_pairs: int,
        device: torch.device,
        dtype: torch.dtype,
        group: dict[str, Any],
    ) -> torch.Tensor | None:
        if not group.get("pa_lambda_metric", False):
            return None

        lambda_sq = self._lambda_sq(
            num_pairs=num_pairs,
            device=device,
            dtype=dtype,
            group=group,
        ).clamp_min(torch.finfo(dtype).tiny)

        # Requested deterministic polar metric: a_i = lambda(theta_i)^2.
        a = lambda_sq

        if not torch.isfinite(a).all() or (a <= 0).any():
            raise ValueError("lambda-based polar metric produced non-finite or non-positive a_i.")

        return a

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.pa_log_stats:
            self._pa_stats_parts = []

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]

            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("PositionAwareAdam does not support sparse gradients.")

                grad = param.grad.detach()
                if group["maximize"]:
                    grad = -grad

                state = self.state[param]
                if group["position_aware"] and group.get("pa_update_mode") in {"polar_riemannian", "polar_riemannian_adamw"}:
                    if not group["decoupled_weight_decay"]:
                        raise ValueError(
                            "pa_update_mode=polar_riemannian requires decoupled_weight_decay=True. "
                            "Use optimizer=pa_adamw / position_aware_adamw."
                        )
                    if len(state) == 0:
                        state["step"] = 0
                    state["step"] += 1
                    decay_order = group.get(
                        "pa_adamw_decay_order", "decay_then_pa"
                    )
                    if decay_order not in {"pa_then_decay", "decay_then_pa"}:
                        raise ValueError(
                            "pa_adamw_decay_order must be 'pa_then_decay' or "
                            "'decay_then_pa'."
                        )
                    if (
                        decay_order == "pa_then_decay"
                        and group["weight_decay"] != 0
                        and lr != 0.0
                    ):
                        # Match PA-Muon's ordering semantics: evaluate the PA
                        # geometry at the historical pre-decay point, then
                        # decay the live parameter and apply that same effective
                        # direction without decaying the update itself.
                        # Use a float32 base so the effective direction follows
                        # the same unquantized path as apply_pa_transform in
                        # PA-Muon, even when the live parameter is bf16.
                        pa_base = param.detach().float().clone(
                            memory_format=torch.preserve_format
                        )
                        self._apply_polar_riemannian_update_(
                            pa_base, grad, lr, group, state, beta1, beta2
                        )
                        pa_direction = (
                            param.detach().float() - pa_base.detach().float()
                        ).div(float(lr))
                        param.mul_(1.0 - lr * group["weight_decay"])
                        param.add_(pa_direction, alpha=-lr)
                    else:
                        if group["weight_decay"] != 0:
                            param.mul_(1.0 - lr * group["weight_decay"])
                        self._apply_polar_riemannian_update_(
                            param, grad, lr, group, state, beta1, beta2
                        )
                    continue

                if group["weight_decay"] != 0 and not group["decoupled_weight_decay"]:
                    grad = grad.add(param, alpha=group["weight_decay"])

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** state["step"]
                bias_correction2 = 1.0 - beta2 ** state["step"]
                denom = exp_avg_sq.sqrt().div(math.sqrt(bias_correction2)).add(group["eps"])
                adam_direction = exp_avg.div(denom).div(bias_correction1)

                decay_order = group.get(
                    "pa_adamw_decay_order", "decay_then_pa"
                )
                if decay_order not in {"pa_then_decay", "decay_then_pa"}:
                    raise ValueError(
                        "pa_adamw_decay_order must be 'pa_then_decay' or "
                        "'decay_then_pa'."
                    )
                pa_then_decay = (
                    group["position_aware"]
                    and group["decoupled_weight_decay"]
                    and group["weight_decay"] != 0
                    and decay_order == "pa_then_decay"
                )

                if pa_then_decay:
                    self._apply_pa_then_decay_update_(
                        param, adam_direction, lr, group, state
                    )
                else:
                    if group["decoupled_weight_decay"] and group["weight_decay"] != 0:
                        param.mul_(1.0 - lr * group["weight_decay"])

                    if group["position_aware"]:
                        self._apply_position_aware_update_(param, adam_direction, lr, group, state)
                    else:
                        param.add_(adam_direction, alpha=-lr)

        if self.pa_log_stats:
            self._pa_latest_stats = self._merge_pa_stats()

        return loss

    def get_position_aware_stats(self) -> dict[str, Any]:
        return self._pa_latest_stats

    def clear_position_aware_stats(self) -> None:
        self._pa_latest_stats = {}

    def _sample_flat_cpu(self, tensor: torch.Tensor, max_samples: int) -> torch.Tensor:
        flat = tensor.detach().flatten()
        if flat.numel() == 0:
            return flat.cpu()
        if flat.numel() > max_samples:
            indices = torch.linspace(
                0,
                flat.numel() - 1,
                steps=max_samples,
                device=flat.device,
            ).long()
            flat = flat.index_select(0, indices)
        return flat.float().cpu()

    def _sample_same_cells_cpu(
        self,
        tensors: dict[str, torch.Tensor],
        max_samples: int,
    ) -> dict[str, torch.Tensor]:
        if not tensors:
            return {}

        first_tensor = next(iter(tensors.values())).detach().flatten()
        numel = first_tensor.numel()
        if numel == 0:
            return {key: tensor.detach().flatten().cpu() for key, tensor in tensors.items()}

        indices = None
        if numel > max_samples:
            indices = torch.linspace(
                0,
                numel - 1,
                steps=max_samples,
                device=first_tensor.device,
            ).long()

        samples = {}
        for key, tensor in tensors.items():
            flat = tensor.detach().flatten()
            if flat.numel() != numel:
                raise ValueError("All PA stats tensors sampled together must have the same number of elements.")
            if indices is not None:
                flat = flat.index_select(0, indices)
            samples[key] = flat.float().cpu()
        return samples

    def _append_pa_stats(
        self,
        *,
        lambda_sq: torch.Tensor,
        lambda_sq_raw: torch.Tensor | None = None,
        lambda_sq_lower_clipped: torch.Tensor | None = None,
        lambda_sq_upper_clipped: torch.Tensor | None = None,
        radial_step_raw: torch.Tensor,
        phase_step_raw: torch.Tensor,
        radial_step_raw_for_clip: torch.Tensor,
        phase_step_raw_for_clip: torch.Tensor,
        radial_step: torch.Tensor,
        phase_step: torch.Tensor,
        scale_clip: float | None,
        theta_clip: float | None,
        lambda_map: str | None = None,
    ) -> None:
        if not self.pa_log_stats:
            return

        # The optimizer is called once per Q/K tensor. Keep each tensor's sample
        # small, then merge them after the optimizer step.
        max_samples = max(1, int(self.pa_log_stats_samples) // 32)
        radial_abs = radial_step_raw.detach().abs()
        phase_abs = phase_step_raw.detach().abs()
        radial_abs_for_clip = radial_step_raw_for_clip.detach().abs()
        phase_abs_for_clip = phase_step_raw_for_clip.detach().abs()

        radial_clip_active = scale_clip is not None and scale_clip > 0.0
        phase_clip_active = theta_clip is not None and theta_clip > 0.0
        radial_clipped = radial_abs_for_clip > float(scale_clip) if radial_clip_active else torch.zeros_like(radial_abs_for_clip, dtype=torch.bool)
        phase_clipped = phase_abs_for_clip > float(theta_clip) if phase_clip_active else torch.zeros_like(phase_abs_for_clip, dtype=torch.bool)
        pair_cell_samples = self._sample_same_cells_cpu(
            {
                "rho_raw": radial_step_raw,
                "rho_clipped": radial_step,
                "phi_raw": phase_step_raw,
                "phi_clipped": phase_step,
            },
            max_samples,
        )

        stats_part = {
            # lambda_sq has shape [1, num_pairs, 1], so these are unique
            # RoPE-frequency values, not repeated over heads, columns, Q/K,
            # or layers.
            "lambda_sq": self._sample_flat_cpu(lambda_sq, max_samples),
            **pair_cell_samples,
            "rho_clip_hits": int(radial_clipped.sum().item()),
            "rho_count": int(radial_clipped.numel()),
            "phi_clip_hits": int(phase_clipped.sum().item()),
            "phi_count": int(phase_clipped.numel()),
            "rho_raw_abs_max": float(radial_abs.max().item()) if radial_abs.numel() else 0.0,
            "phi_raw_abs_max": float(phase_abs.max().item()) if phase_abs.numel() else 0.0,
            "sampled_pair_cells": int(pair_cell_samples["rho_raw"].numel()),
            "lambda_unique_count": int(lambda_sq.numel()),
            "lambda_map": lambda_map,
            # Set by optimizers which reuse the PA geometry with separately
            # tagged Q/K groups (notably PA-Muon).  The legacy PA-Adam path
            # leaves this as ``None`` and therefore preserves its old merge
            # behavior exactly.
            "rope_qk_kind": getattr(self, "_pa_active_qk_kind", None),
        }

        if lambda_sq_raw is not None:
            stats_part["lambda_sq_raw"] = self._sample_flat_cpu(lambda_sq_raw, max_samples)
            lower_hits = (
                int(lambda_sq_lower_clipped.sum().item())
                if lambda_sq_lower_clipped is not None
                else 0
            )
            upper_hits = (
                int(lambda_sq_upper_clipped.sum().item())
                if lambda_sq_upper_clipped is not None
                else 0
            )
            stats_part["lambda_sq_lower_clip_hits"] = lower_hits
            stats_part["lambda_sq_upper_clip_hits"] = upper_hits
            stats_part["lambda_sq_clip_hits"] = lower_hits + upper_hits
            stats_part["lambda_sq_clip_count"] = int(lambda_sq_raw.numel())

        self._pa_stats_parts.append(stats_part)

    def _append_first_order_stats(
        self,
        *,
        lambda_sq: torch.Tensor,
        lambda_sq_raw: torch.Tensor | None = None,
        lambda_sq_lower_clipped: torch.Tensor | None = None,
        lambda_sq_upper_clipped: torch.Tensor | None = None,
        preconditioned_norm: torch.Tensor,
        adam_norm: torch.Tensor,
        radius_sq: torch.Tensor,
        tau_sq: float | None = None,
        lambda_map: str | None = None,
    ) -> None:
        if not self.pa_log_stats:
            return

        max_samples = max(1, int(self.pa_log_stats_samples) // 32)
        ratio = preconditioned_norm / adam_norm.clamp_min(torch.finfo(adam_norm.dtype).tiny)
        stats_part = {
            "lambda_sq": self._sample_flat_cpu(lambda_sq, max_samples),
            "preconditioned_to_adam_ratio": self._sample_flat_cpu(ratio, max_samples),
            "radius_sq": self._sample_flat_cpu(radius_sq, max_samples),
            "preconditioned_to_adam_ratio_mean": float(ratio.mean().item()) if ratio.numel() else 0.0,
            "preconditioned_to_adam_ratio_max": float(ratio.max().item()) if ratio.numel() else 0.0,
            "radius_sq_mean": float(radius_sq.mean().item()) if radius_sq.numel() else 0.0,
            "radius_sq_min": float(radius_sq.min().item()) if radius_sq.numel() else 0.0,
            "sampled_pair_cells": int(min(radius_sq.numel(), max_samples)),
            "lambda_unique_count": int(lambda_sq.numel()),
            "lambda_map": lambda_map,
            "rope_qk_kind": getattr(self, "_pa_active_qk_kind", None),
        }

        if tau_sq is not None:
            stats_part["tau_sq"] = float(tau_sq)

        if lambda_sq_raw is not None:
            stats_part["lambda_sq_raw"] = self._sample_flat_cpu(lambda_sq_raw, max_samples)
            lower_hits = (
                int(lambda_sq_lower_clipped.sum().item())
                if lambda_sq_lower_clipped is not None
                else 0
            )
            upper_hits = (
                int(lambda_sq_upper_clipped.sum().item())
                if lambda_sq_upper_clipped is not None
                else 0
            )
            stats_part["lambda_sq_lower_clip_hits"] = lower_hits
            stats_part["lambda_sq_upper_clip_hits"] = upper_hits
            stats_part["lambda_sq_clip_hits"] = lower_hits + upper_hits
            stats_part["lambda_sq_clip_count"] = int(lambda_sq_raw.numel())

        self._pa_stats_parts.append(stats_part)

    def _append_polar_riemannian_stats(
        self,
        *,
        radius_sq: torch.Tensor,
        delta_phi: torch.Tensor,
        a_r: torch.Tensor,
        r_eff: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        trust_active: torch.Tensor,
        v_r: torch.Tensor,
        v_tau: torch.Tensor,
        polar_step_norm: torch.Tensor,
        adam_like_norm: torch.Tensor,
        preserve_direction: bool,
    ) -> None:
        if not self.pa_log_stats:
            return

        max_samples = max(1, int(self.pa_log_stats_samples) // 32)
        tiny = torch.finfo(v_r.dtype).tiny
        radial_step_rel = a_r.abs() / r_eff
        v_tau_over_v_r = v_tau / v_r.clamp_min(tiny)
        ratio = polar_step_norm / adam_like_norm.clamp_min(tiny)
        pair_cell_samples = self._sample_same_cells_cpu(
            {
                "polar_radius_sq": radius_sq,
                "polar_angle_step": delta_phi,
                "polar_angle_step_abs": delta_phi.abs(),
                "polar_radial_step": a_r,
                "polar_radial_step_abs": a_r.abs(),
                "polar_radial_step_rel": radial_step_rel,
                "polar_trust_q": q,
                "polar_trust_alpha": alpha,
                "polar_trust_active": trust_active,
                "polar_v_r": v_r,
                "polar_v_tau": v_tau,
                "polar_v_tau_over_v_r": v_tau_over_v_r,
                "polar_preconditioned_to_adam_ratio": ratio,
            },
            max_samples,
        )

        stats_part = {
            **pair_cell_samples,
            "polar_trust_active_hits": int(trust_active.sum().item()),
            "polar_trust_active_count": int(trust_active.numel()),
            "polar_trust_alpha_min": float(alpha.min().item()) if alpha.numel() else 1.0,
            "polar_angle_step_abs_max": float(delta_phi.detach().abs().max().item()) if delta_phi.numel() else 0.0,
            "polar_radial_step_rel_max": float(radial_step_rel.detach().max().item()) if radial_step_rel.numel() else 0.0,
            "polar_radius_sq_min": float(radius_sq.detach().min().item()) if radius_sq.numel() else 0.0,
            "polar_radius_sq_max": float(radius_sq.detach().max().item()) if radius_sq.numel() else 0.0,
            "polar_trust_preserve_direction": 1 if preserve_direction else 0,
            "sampled_pair_cells": int(pair_cell_samples["polar_radius_sq"].numel()),
            "rope_qk_kind": getattr(self, "_pa_active_qk_kind", None),
        }

        self._pa_stats_parts.append(stats_part)

    def _append_update_comparison_stats(
        self,
        *,
        update_step: torch.Tensor,
        adamw_step: torch.Tensor,
    ) -> None:
        if not self.pa_log_stats:
            return

        update_flat = update_step.detach().float().flatten()
        adamw_flat = adamw_step.detach().float().flatten()
        if update_flat.numel() == 0 or adamw_flat.numel() == 0:
            return
        if update_flat.numel() != adamw_flat.numel():
            raise ValueError("PA update and AdamW reference update must have the same number of elements.")

        diff_flat = update_flat - adamw_flat
        dot = torch.dot(update_flat, adamw_flat)
        update_norm_sq = torch.dot(update_flat, update_flat).clamp_min(0.0)
        adamw_norm_sq = torch.dot(adamw_flat, adamw_flat).clamp_min(0.0)
        diff_norm_sq = torch.dot(diff_flat, diff_flat).clamp_min(0.0)
        tiny = torch.finfo(update_flat.dtype).tiny

        projection_scale = dot / adamw_norm_sq.clamp_min(tiny)
        orthogonal_flat = update_flat - projection_scale * adamw_flat
        orthogonal_norm_sq = torch.dot(orthogonal_flat, orthogonal_flat).clamp_min(0.0)

        self._pa_stats_parts.append(
            {
                "update_dot": float(dot.item()),
                "update_norm_sq": float(update_norm_sq.item()),
                "adamw_update_norm_sq": float(adamw_norm_sq.item()),
                "update_diff_norm_sq": float(diff_norm_sq.item()),
                "update_orthogonal_norm_sq": float(orthogonal_norm_sq.item()),
            }
        )

    def _merge_pa_stats(self) -> dict[str, Any]:
        if not self._pa_stats_parts:
            return {}

        merged: dict[str, Any] = {}
        tensor_keys = [
            "rho_raw",
            "rho_clipped",
            "phi_raw",
            "phi_clipped",
            "preconditioned_to_adam_ratio",
            "radius_sq",
            "polar_radius_sq",
            "polar_angle_step",
            "polar_angle_step_abs",
            "polar_radial_step",
            "polar_radial_step_abs",
            "polar_radial_step_rel",
            "polar_trust_q",
            "polar_trust_alpha",
            "polar_trust_active",
            "polar_v_r",
            "polar_v_tau",
            "polar_v_tau_over_v_r",
            "polar_preconditioned_to_adam_ratio",
        ]
        for key in tensor_keys:
            values = [
                part[key]
                for part in self._pa_stats_parts
                if key in part and part[key].numel() > 0
            ]
            if values:
                merged[key] = torch.cat(values)

        # lambda(theta_i) is identical for every layer/Q/K tensor with the same
        # model config. Keep only one unique frequency vector to avoid repeated
        # samples from regions that are mathematically the same.
        lambda_values = [
            part["lambda_sq"]
            for part in self._pa_stats_parts
            if "lambda_sq" in part and part["lambda_sq"].numel() > 0
        ]
        if lambda_values:
            merged["lambda_sq"] = lambda_values[0]

        if any(part.get("lambda_map") == "tangent_log_interp" for part in self._pa_stats_parts) and "lambda_sq" in merged:
            tangent_multiplier = merged["lambda_sq"].float().reciprocal()
            merged["tangent_multiplier"] = tangent_multiplier
            merged["tangent_multiplier_mean"] = float(tangent_multiplier.mean().item())
            merged["tangent_multiplier_min"] = float(tangent_multiplier.min().item())
            merged["tangent_multiplier_max"] = float(tangent_multiplier.max().item())

        lambda_sq_raw_values = [
            part["lambda_sq_raw"]
            for part in self._pa_stats_parts
            if "lambda_sq_raw" in part and part["lambda_sq_raw"].numel() > 0
        ]
        if lambda_sq_raw_values:
            merged["lambda_sq_raw"] = lambda_sq_raw_values[0]
            lambda_clip_part = next(part for part in self._pa_stats_parts if "lambda_sq_raw" in part)
            lower_hits = lambda_clip_part.get("lambda_sq_lower_clip_hits", 0)
            upper_hits = lambda_clip_part.get("lambda_sq_upper_clip_hits", 0)
            clip_hits = lambda_clip_part.get("lambda_sq_clip_hits", 0)
            clip_count = lambda_clip_part.get("lambda_sq_clip_count", 0)
            merged["lambda_sq_lower_clip_fraction"] = lower_hits / max(1, clip_count)
            merged["lambda_sq_upper_clip_fraction"] = upper_hits / max(1, clip_count)
            merged["lambda_sq_clip_fraction"] = clip_hits / max(1, clip_count)
            merged["lambda_sq_clip_count"] = clip_count
            merged["lambda_sq_clip_hits"] = clip_hits

        polar_metric_a_values = [
            part["polar_metric_a"]
            for part in self._pa_stats_parts
            if "polar_metric_a" in part and part["polar_metric_a"].numel() > 0
        ]
        if polar_metric_a_values:
            polar_metric_a = torch.cat(polar_metric_a_values).float()
            merged["polar_metric_a_mean"] = float(polar_metric_a.mean().item())
            merged["polar_metric_a_min"] = float(polar_metric_a.min().item())
            merged["polar_metric_a_max"] = float(polar_metric_a.max().item())

        rho_parts = [part for part in self._pa_stats_parts if "rho_clip_hits" in part]
        if rho_parts:
            rho_clip_hits = sum(part["rho_clip_hits"] for part in rho_parts)
            rho_count = sum(part["rho_count"] for part in rho_parts)
            phi_clip_hits = sum(part["phi_clip_hits"] for part in rho_parts)
            phi_count = sum(part["phi_count"] for part in rho_parts)
            merged["rho_clip_fraction"] = rho_clip_hits / max(1, rho_count)
            merged["phi_clip_fraction"] = phi_clip_hits / max(1, phi_count)
            merged["rho_raw_abs_max"] = max(part["rho_raw_abs_max"] for part in rho_parts)
            merged["phi_raw_abs_max"] = max(part["phi_raw_abs_max"] for part in rho_parts)

        for key in ["preconditioned_to_adam_ratio_mean", "radius_sq_mean"]:
            values = [part[key] for part in self._pa_stats_parts if key in part]
            if values:
                merged[key] = sum(values) / len(values)

        ratio_max_values = [
            part["preconditioned_to_adam_ratio_max"]
            for part in self._pa_stats_parts
            if "preconditioned_to_adam_ratio_max" in part
        ]
        if ratio_max_values:
            merged["preconditioned_to_adam_ratio_max"] = max(ratio_max_values)

        radius_sq_min_values = [part["radius_sq_min"] for part in self._pa_stats_parts if "radius_sq_min" in part]
        if radius_sq_min_values:
            merged["radius_sq_min"] = min(radius_sq_min_values)

        radius_values = [part["radius_sq"] for part in self._pa_stats_parts if "radius_sq" in part and part["radius_sq"].numel() > 0]
        if radius_values:
            radius_sq = torch.cat(radius_values).float()
            quantile_probs = torch.tensor([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
            quantiles = torch.quantile(radius_sq, quantile_probs)
            for suffix, value in zip(["p01", "p05", "p25", "p50", "p75", "p95", "p99"], quantiles):
                merged[f"radius_sq_{suffix}"] = float(value.item())

        tau_values = [part["tau_sq"] for part in self._pa_stats_parts if "tau_sq" in part]
        if tau_values:
            merged["tau_sq_mean"] = sum(tau_values) / len(tau_values)
            merged["tau_sq_min"] = min(tau_values)
            merged["tau_sq_max"] = max(tau_values)

        if "polar_radius_sq" in merged:
            polar_radius_sq = merged["polar_radius_sq"].float()
            merged["polar_radius_sq_mean"] = float(polar_radius_sq.mean().item())
            radius_min_values = [
                part["polar_radius_sq_min"]
                for part in self._pa_stats_parts
                if "polar_radius_sq_min" in part
            ]
            radius_max_values = [
                part["polar_radius_sq_max"]
                for part in self._pa_stats_parts
                if "polar_radius_sq_max" in part
            ]
            merged["polar_radius_sq_min"] = min(radius_min_values) if radius_min_values else float(polar_radius_sq.min().item())
            merged["polar_radius_sq_max"] = max(radius_max_values) if radius_max_values else float(polar_radius_sq.max().item())
            quantile_probs = torch.tensor([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
            quantiles = torch.quantile(polar_radius_sq, quantile_probs)
            for suffix, value in zip(["p01", "p05", "p25", "p50", "p75", "p95", "p99"], quantiles):
                merged[f"polar_radius_sq_{suffix}"] = float(value.item())

        if "polar_angle_step_abs" in merged:
            angle_abs = merged["polar_angle_step_abs"].float()
            merged["polar_angle_step_abs_mean"] = float(angle_abs.mean().item())
            quantiles = torch.quantile(angle_abs, torch.tensor([0.95, 0.99]))
            merged["polar_angle_step_abs_p95"] = float(quantiles[0].item())
            merged["polar_angle_step_abs_p99"] = float(quantiles[1].item())
            angle_max_values = [
                part["polar_angle_step_abs_max"]
                for part in self._pa_stats_parts
                if "polar_angle_step_abs_max" in part
            ]
            merged["polar_angle_step_abs_max"] = max(angle_max_values) if angle_max_values else float(angle_abs.max().item())

        if "polar_radial_step_abs" in merged:
            radial_abs = merged["polar_radial_step_abs"].float()
            merged["polar_radial_step_abs_mean"] = float(radial_abs.mean().item())

        if "polar_radial_step_rel" in merged:
            radial_rel = merged["polar_radial_step_rel"].float()
            quantiles = torch.quantile(radial_rel, torch.tensor([0.95, 0.99]))
            merged["polar_radial_step_rel_p95"] = float(quantiles[0].item())
            merged["polar_radial_step_rel_p99"] = float(quantiles[1].item())
            radial_rel_max_values = [
                part["polar_radial_step_rel_max"]
                for part in self._pa_stats_parts
                if "polar_radial_step_rel_max" in part
            ]
            merged["polar_radial_step_rel_max"] = max(radial_rel_max_values) if radial_rel_max_values else float(radial_rel.max().item())

        if "polar_trust_alpha" in merged:
            alpha_values = merged["polar_trust_alpha"].float()
            merged["polar_trust_alpha_mean"] = float(alpha_values.mean().item())
            alpha_min_values = [
                part["polar_trust_alpha_min"]
                for part in self._pa_stats_parts
                if "polar_trust_alpha_min" in part
            ]
            merged["polar_trust_alpha_min"] = min(alpha_min_values) if alpha_min_values else float(alpha_values.min().item())
            active_hits = sum(part.get("polar_trust_active_hits", 0) for part in self._pa_stats_parts)
            active_count = sum(part.get("polar_trust_active_count", 0) for part in self._pa_stats_parts)
            merged["polar_trust_region_active_fraction"] = active_hits / max(1, active_count)

        for tensor_key, scalar_key in [
            ("polar_v_r", "polar_v_r_mean"),
            ("polar_v_tau", "polar_v_tau_mean"),
            ("polar_v_tau_over_v_r", "polar_v_tau_over_v_r_mean"),
            ("polar_preconditioned_to_adam_ratio", "polar_preconditioned_to_adam_ratio_mean"),
        ]:
            if tensor_key in merged:
                merged[scalar_key] = float(merged[tensor_key].float().mean().item())

        if "polar_preconditioned_to_adam_ratio" in merged:
            merged["polar_preconditioned_to_adam_ratio_max"] = float(
                merged["polar_preconditioned_to_adam_ratio"].float().max().item()
            )

        update_dot_values = [part["update_dot"] for part in self._pa_stats_parts if "update_dot" in part]
        if update_dot_values:
            update_dot = sum(update_dot_values)
            update_norm_sq = sum(part["update_norm_sq"] for part in self._pa_stats_parts if "update_norm_sq" in part)
            adamw_norm_sq = sum(
                part["adamw_update_norm_sq"]
                for part in self._pa_stats_parts
                if "adamw_update_norm_sq" in part
            )
            diff_norm_sq = sum(
                part["update_diff_norm_sq"]
                for part in self._pa_stats_parts
                if "update_diff_norm_sq" in part
            )
            orthogonal_norm_sq = sum(
                part["update_orthogonal_norm_sq"]
                for part in self._pa_stats_parts
                if "update_orthogonal_norm_sq" in part
            )
            tiny = torch.finfo(torch.float32).tiny
            update_norm = math.sqrt(max(update_norm_sq, 0.0))
            adamw_norm = math.sqrt(max(adamw_norm_sq, 0.0))
            diff_norm = math.sqrt(max(diff_norm_sq, 0.0))
            orthogonal_norm = math.sqrt(max(orthogonal_norm_sq, 0.0))
            merged["update_cosine_vs_adamw"] = update_dot / max(update_norm * adamw_norm, tiny)
            merged["update_norm_ratio_vs_adamw"] = update_norm / max(adamw_norm, tiny)
            merged["update_relative_diff_vs_adamw"] = diff_norm / max(adamw_norm, tiny)
            merged["update_parallel_ratio_vs_adamw"] = update_dot / max(adamw_norm_sq, tiny)
            merged["update_orthogonal_ratio_vs_adamw"] = orthogonal_norm / max(update_norm, tiny)

        merged["sampled_pair_cells"] = sum(part.get("sampled_pair_cells", 0) for part in self._pa_stats_parts)
        lambda_counts = [part["lambda_unique_count"] for part in self._pa_stats_parts if "lambda_unique_count" in part]
        if lambda_counts:
            merged["lambda_unique_count"] = max(lambda_counts)
        return merged

    def _apply_position_aware_update_(
        self,
        param: torch.Tensor,
        adam_direction: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
    ) -> None:
        data, direction, updated = _compute_pa_updated_data(
            param,
            adam_direction,
            lr,
            group,
            state,
            engine=self,
        )
        if self.pa_log_stats:
            self._append_update_comparison_stats(
                update_step=updated - data,
                adamw_step=-lr * direction,
            )
        # Copy the directly computed retraction, rather than reconstructing it
        # from the public unscaled direction. This preserves the historical
        # PositionAwareAdam rounding path for low-precision parameters.
        param.copy_(updated.to(dtype=param.dtype))

    def _apply_pa_then_decay_update_(
        self,
        param: torch.Tensor,
        adam_direction: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
    ) -> None:
        """Evaluate PA before decay, then decay the live parameter and add PA."""

        pa_direction = apply_pa_transform(
            param,
            adam_direction,
            lr,
            group,
            state,
            stats_engine=self,
        )
        if self.pa_log_stats:
            self._append_update_comparison_stats(
                update_step=-lr * pa_direction,
                adamw_step=-lr * adam_direction,
            )
        param.mul_(1.0 - lr * group["weight_decay"])
        param.add_(pa_direction, alpha=-lr)

    def _apply_polar_riemannian_update_(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
        beta1: float,
        beta2: float,
    ) -> None:
        num_heads = group["num_heads"]
        head_dim = group["head_dim"]
        if num_heads is None or head_dim is None:
            raise ValueError("position_aware=True requires num_heads and head_dim in the param group.")
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}.")

        data = param.detach().float()
        grad_data = grad.detach().float()

        if param.ndim == 2:
            if param.shape[0] != num_heads * head_dim:
                raise ValueError(
                    "2D RoPE-aware parameters must have shape "
                    f"[num_heads * head_dim, in_features], got {tuple(param.shape)}."
                )
            data_heads = data.reshape(num_heads, head_dim, -1)
            grad_heads = grad_data.reshape(num_heads, head_dim, -1)
        elif param.ndim == 3:
            if param.shape[0] != num_heads or param.shape[1] != head_dim:
                raise ValueError(
                    "3D RoPE-aware parameters must have shape "
                    f"[num_heads, head_dim, in_features], got {tuple(param.shape)}."
                )
            data_heads = data.reshape(num_heads, head_dim, -1)
            grad_heads = grad_data.reshape(num_heads, head_dim, -1)
        else:
            raise ValueError(f"Unsupported RoPE-aware parameter shape: {tuple(param.shape)}")

        adamw_reference_step = None
        if self.pa_log_stats:
            adamw_reference_step = self._adamw_reference_step_for_stats(
                param,
                grad_data,
                lr,
                group,
                state,
                beta1,
                beta2,
            ).reshape_as(data_heads)

        updated = self._polar_riemannian_heads(data_heads, grad_heads, lr, group, state, beta1, beta2)
        if adamw_reference_step is not None:
            self._append_update_comparison_stats(
                update_step=updated - data_heads,
                adamw_step=adamw_reference_step,
            )
        param.copy_(updated.reshape_as(data).to(dtype=param.dtype))

    def _adamw_reference_step_for_stats(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
        beta1: float,
        beta2: float,
    ) -> torch.Tensor:
        ref_exp_avg_key = "pa_ref_exp_avg"
        ref_exp_avg_sq_key = "pa_ref_exp_avg_sq"
        if ref_exp_avg_key not in state:
            state[ref_exp_avg_key] = torch.zeros_like(param, dtype=torch.float32, memory_format=torch.preserve_format)
            state[ref_exp_avg_sq_key] = torch.zeros_like(param, dtype=torch.float32, memory_format=torch.preserve_format)

        ref_exp_avg = state[ref_exp_avg_key]
        ref_exp_avg_sq = state[ref_exp_avg_sq_key]
        ref_exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        ref_exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

        step = int(state["step"])
        bias_correction1 = 1.0 - beta1 ** step
        bias_correction2 = 1.0 - beta2 ** step
        denom = ref_exp_avg_sq.sqrt().div(math.sqrt(bias_correction2)).add(group["eps"])
        adam_direction = ref_exp_avg.div(denom).div(bias_correction1)
        return -lr * adam_direction

    def _polar_riemannian_heads(
        self,
        data_heads: torch.Tensor,
        grad_heads: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
        beta1: float,
        beta2: float,
    ) -> torch.Tensor:
        if group["rope_pairing"] == "llama":
            x_slice = slice(0, data_heads.shape[1] // 2)
            y_slice = slice(data_heads.shape[1] // 2, data_heads.shape[1])
            x = data_heads[:, x_slice, :]
            y = data_heads[:, y_slice, :]
            gx = grad_heads[:, x_slice, :]
            gy = grad_heads[:, y_slice, :]
            state_shape = x.shape
            self._init_polar_state_(state, state_shape, x)
            new_x, new_y = self._polar_riemannian_pair_values(x, y, gx, gy, lr, group, state, beta1, beta2)
            updated = data_heads.clone()
            updated[:, x_slice, :] = new_x
            updated[:, y_slice, :] = new_y
            return updated

        x = data_heads[:, 0::2, :]
        y = data_heads[:, 1::2, :]
        gx = grad_heads[:, 0::2, :]
        gy = grad_heads[:, 1::2, :]
        state_shape = x.shape
        self._init_polar_state_(state, state_shape, x)
        new_x, new_y = self._polar_riemannian_pair_values(x, y, gx, gy, lr, group, state, beta1, beta2)
        updated = data_heads.clone()
        updated[:, 0::2, :] = new_x
        updated[:, 1::2, :] = new_y
        return updated

    def _init_polar_state_(self, state: dict[str, Any], shape: torch.Size, ref: torch.Tensor) -> None:
        for key in ("polar_exp_avg_r", "polar_exp_avg_tau", "polar_exp_avg_sq_r", "polar_exp_avg_sq_tau"):
            if key not in state:
                state[key] = torch.zeros(shape, device=ref.device, dtype=ref.dtype)

    def _polar_riemannian_pair_values(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        gx: torch.Tensor,
        gy: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
        beta1: float,
        beta2: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        radius_sq = x.square() + y.square()
        r = torch.sqrt(radius_sq)
        r_safe = torch.sqrt(radius_sq + float(group["pa_r_sqrt_eps"]))
        r_eff = r.clamp_min(float(group["pa_r_floor"]))

        hard_min = float(group["pa_r_hard_min"])
        cos_phi = torch.where(r < hard_min, torch.ones_like(x), x / r_safe)
        sin_phi = torch.where(r < hard_min, torch.zeros_like(y), y / r_safe)

        g_r = gx * cos_phi + gy * sin_phi
        g_tau = -gx * sin_phi + gy * cos_phi

        m_r = state["polar_exp_avg_r"]
        m_tau = state["polar_exp_avg_tau"]
        v_r = state["polar_exp_avg_sq_r"]
        v_tau = state["polar_exp_avg_sq_tau"]

        m_r.mul_(beta1).add_(g_r, alpha=1.0 - beta1)
        m_tau.mul_(beta1).add_(g_tau, alpha=1.0 - beta1)
        v_r.mul_(beta2).addcmul_(g_r, g_r, value=1.0 - beta2)
        v_tau.mul_(beta2).addcmul_(g_tau, g_tau, value=1.0 - beta2)

        step = int(state["step"])
        bias_correction1 = 1.0 - beta1 ** step
        bias_correction2 = 1.0 - beta2 ** step
        mhat_r = m_r / bias_correction1
        mhat_tau = m_tau / bias_correction1
        vhat_r = v_r / bias_correction2
        vhat_tau = v_tau / bias_correction2

        s_r = mhat_r / (vhat_r.sqrt() + group["eps"])
        s_tau = mhat_tau / (vhat_tau.sqrt() + group["eps"])

        warmup_steps = int(group.get("pa_polar_warmup_steps", 0))
        gamma = min(1.0, step / warmup_steps) if warmup_steps > 0 else 1.0
        a_r = -lr * gamma * float(group["pa_radial_lr_mult"]) * s_r
        a_tau = -lr * gamma * float(group["pa_angular_lr_mult"]) * s_tau

        metric_a = None
        lambda_metric_a = self._lambda_metric_a_for_group(
            num_pairs=x.shape[1],
            device=x.device,
            dtype=x.dtype,
            group=group,
        )
        score_metric_a = self._score_metric_for_group(group)

        if lambda_metric_a is not None and score_metric_a is not None:
            raise ValueError("Both lambda metric and score-sensitivity metric are enabled for the same group.")

        if lambda_metric_a is not None:
            metric_a = lambda_metric_a.view(1, -1, 1)
        elif score_metric_a is not None:
            if score_metric_a.numel() != x.shape[1]:
                raise ValueError(
                    "score-sensitivity metric shape mismatch: expected "
                    f"{x.shape[1]} RoPE pairs, got {score_metric_a.numel()}"
                )
            metric_a = score_metric_a.to(device=x.device, dtype=x.dtype).view(1, -1, 1)

        if metric_a is not None:
            metric_a = metric_a.clamp_min(torch.finfo(a_tau.dtype).tiny)
            a_tau = a_tau / metric_a
            if self.pa_log_stats:
                metric_a_flat = metric_a.detach().float()
                self._pa_stats_parts.append(
                    {
                        "polar_metric_a": self._sample_flat_cpu(
                            metric_a_flat,
                            max(1, int(self.pa_log_stats_samples) // 32),
                        ),
                        "polar_metric_a_mean": float(metric_a_flat.mean().item()),
                        "polar_metric_a_min": float(metric_a_flat.min().item()),
                        "polar_metric_a_max": float(metric_a_flat.max().item()),
                        "polar_metric_source_lambda": 1 if group.get("pa_lambda_metric", False) else 0,
                    }
                )
        a_r_raw = a_r
        a_tau_raw = a_tau

        radial_limit = float(group["pa_trust_radial_relative"]) * r_eff
        angular_arc_limit = float(group["pa_trust_angular_max"]) * r_eff
        q = torch.zeros_like(a_r)
        alpha = torch.ones_like(a_r)
        trust_active = torch.zeros_like(a_r, dtype=torch.bool)

        if group.get("pa_trust_region", True):
            q = (a_r_raw / radial_limit).square() + (a_tau_raw / angular_arc_limit).square()
            trust_active = q > 1.0
            if group.get("pa_preserve_direction", True):
                alpha = torch.where(trust_active, torch.rsqrt(q.clamp_min(torch.finfo(q.dtype).tiny)), torch.ones_like(q))
                a_r = a_r * alpha
                a_tau = a_tau * alpha
            else:
                a_r = a_r.clamp(min=-radial_limit, max=radial_limit)
                a_tau = a_tau.clamp(min=-angular_arc_limit, max=angular_arc_limit)

        if group.get("pa_independent_radial_clip", False):
            a_r = a_r.clamp(min=-radial_limit, max=radial_limit)

        delta_phi = a_tau / r_eff
        if group.get("pa_independent_phi_clip", False):
            delta_phi = delta_phi.clamp(
                min=-float(group["pa_trust_angular_max"]),
                max=float(group["pa_trust_angular_max"]),
            )
            a_tau = delta_phi * r_eff

        polar_step_norm = torch.sqrt(a_r.square() + a_tau.square())
        adam_like_norm = lr * gamma * torch.sqrt(s_r.square() + s_tau.square())
        self._append_polar_riemannian_stats(
            radius_sq=radius_sq,
            delta_phi=delta_phi,
            a_r=a_r,
            r_eff=r_eff,
            q=q,
            alpha=alpha,
            trust_active=trust_active,
            v_r=v_r,
            v_tau=v_tau,
            polar_step_norm=polar_step_norm,
            adam_like_norm=adam_like_norm,
            preserve_direction=bool(group.get("pa_preserve_direction", True)),
        )

        # In polar AdamW mode, decoupled weight decay has already been applied
        # to param before entering this function, so r is r_wd here.
        new_r = (r + a_r).clamp_min(float(group["pa_r_hard_min"]))
        cos_delta = torch.cos(delta_phi)
        sin_delta = torch.sin(delta_phi)
        new_cos = cos_phi * cos_delta - sin_phi * sin_delta
        new_sin = sin_phi * cos_delta + cos_phi * sin_delta
        new_x = new_r * new_cos
        new_y = new_r * new_sin

        if group.get("pa_transport_momentum", True):
            old_m_r = m_r.clone()
            old_m_tau = m_tau.clone()
            m_r.copy_(old_m_r * cos_delta + old_m_tau * sin_delta)
            m_tau.copy_(-old_m_r * sin_delta + old_m_tau * cos_delta)

        if group.get("pa_transport_second_moment", True):
            cos_sq = cos_delta.square()
            sin_sq = sin_delta.square()
            old_v_r = v_r.clone()
            old_v_tau = v_tau.clone()
            v_r.copy_(old_v_r * cos_sq + old_v_tau * sin_sq)
            v_tau.copy_(old_v_r * sin_sq + old_v_tau * cos_sq)
            v_r.clamp_min_(0.0)
            v_tau.clamp_min_(0.0)

        return new_x, new_y

    def _base_direction_polar_heads(
        self,
        data_heads: torch.Tensor,
        direction_heads: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
    ) -> torch.Tensor:
        """Retract a ready-made base direction through the polar PA geometry.

        Unlike ``_polar_riemannian_heads``, this path deliberately owns no
        optimizer moments: the caller's base optimizer has already produced
        ``direction_heads``. Consequently ``pa_transport_momentum`` and
        ``pa_transport_second_moment`` are natural no-ops here.
        """

        return self._paired_update_heads(
            data_heads,
            direction_heads,
            (
                lambda x, y, dx, dy: self._base_direction_polar_pair_values(
                    x,
                    y,
                    dx,
                    dy,
                    lr,
                    group,
                    state,
                ),
                group,
            ),
        )

    def _base_direction_polar_pair_values(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        dx: torch.Tensor,
        dy: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project a base direction into the polar frame and retract it.

        The radial/tangential projections, warmup, optional metric, trust
        region, independent clips, and retraction intentionally mirror the
        existing Polar-Riemannian Adam path. No state tensor is created or
        updated; only ``state["step"]`` is read when present.
        """

        radius_sq = x.square() + y.square()
        r = torch.sqrt(radius_sq)
        r_safe = torch.sqrt(radius_sq + float(group["pa_r_sqrt_eps"]))
        r_eff = r.clamp_min(float(group["pa_r_floor"]))

        hard_min = float(group["pa_r_hard_min"])
        cos_phi = torch.where(r < hard_min, torch.ones_like(x), x / r_safe)
        sin_phi = torch.where(r < hard_min, torch.zeros_like(y), y / r_safe)

        direction_r = dx * cos_phi + dy * sin_phi
        direction_tau = -dx * sin_phi + dy * cos_phi

        # The base optimizer owns and increments the step. Defaulting to one
        # makes a standalone first call behave like the first optimizer step.
        step = int(state.get("step", 1))
        step = max(1, step)
        warmup_steps = int(group.get("pa_polar_warmup_steps", 0))
        gamma = min(1.0, step / warmup_steps) if warmup_steps > 0 else 1.0
        a_r = -lr * gamma * float(group["pa_radial_lr_mult"]) * direction_r
        a_tau = -lr * gamma * float(group["pa_angular_lr_mult"]) * direction_tau

        lambda_metric_a = self._lambda_metric_a_for_group(
            num_pairs=x.shape[1],
            device=x.device,
            dtype=x.dtype,
            group=group,
        )
        score_metric_a = self._score_metric_for_group(group)
        if lambda_metric_a is not None and score_metric_a is not None:
            raise ValueError("Both lambda metric and score-sensitivity metric are enabled for the same group.")

        metric_a = None
        if lambda_metric_a is not None:
            metric_a = lambda_metric_a.view(1, -1, 1)
        elif score_metric_a is not None:
            if score_metric_a.numel() != x.shape[1]:
                raise ValueError(
                    "score-sensitivity metric shape mismatch: expected "
                    f"{x.shape[1]} RoPE pairs, got {score_metric_a.numel()}"
                )
            metric_a = score_metric_a.to(device=x.device, dtype=x.dtype).view(1, -1, 1)

        if metric_a is not None:
            metric_a = metric_a.clamp_min(torch.finfo(a_tau.dtype).tiny)
            a_tau = a_tau / metric_a
            if self.pa_log_stats:
                metric_a_flat = metric_a.detach().float()
                self._pa_stats_parts.append(
                    {
                        "polar_metric_a": self._sample_flat_cpu(
                            metric_a_flat,
                            max(1, int(self.pa_log_stats_samples) // 32),
                        ),
                        "polar_metric_a_mean": float(metric_a_flat.mean().item()),
                        "polar_metric_a_min": float(metric_a_flat.min().item()),
                        "polar_metric_a_max": float(metric_a_flat.max().item()),
                        "polar_metric_source_lambda": 1 if group.get("pa_lambda_metric", False) else 0,
                        "rope_qk_kind": group.get("rope_qk_kind"),
                    }
                )

        radial_limit = float(group["pa_trust_radial_relative"]) * r_eff
        angular_arc_limit = float(group["pa_trust_angular_max"]) * r_eff
        q = torch.zeros_like(a_r)
        alpha = torch.ones_like(a_r)
        trust_active = torch.zeros_like(a_r, dtype=torch.bool)

        if group.get("pa_trust_region", True):
            q = (a_r / radial_limit).square() + (a_tau / angular_arc_limit).square()
            trust_active = q > 1.0
            if group.get("pa_preserve_direction", True):
                alpha = torch.where(
                    trust_active,
                    torch.rsqrt(q.clamp_min(torch.finfo(q.dtype).tiny)),
                    torch.ones_like(q),
                )
                a_r = a_r * alpha
                a_tau = a_tau * alpha
            else:
                a_r = a_r.clamp(min=-radial_limit, max=radial_limit)
                a_tau = a_tau.clamp(min=-angular_arc_limit, max=angular_arc_limit)

        if group.get("pa_independent_radial_clip", False):
            a_r = a_r.clamp(min=-radial_limit, max=radial_limit)

        delta_phi = a_tau / r_eff
        if group.get("pa_independent_phi_clip", False):
            delta_phi = delta_phi.clamp(
                min=-float(group["pa_trust_angular_max"]),
                max=float(group["pa_trust_angular_max"]),
            )

        if self.pa_log_stats:
            max_samples = max(1, int(self.pa_log_stats_samples) // 32)
            effective_a_tau = delta_phi * r_eff
            radial_step_rel = a_r.abs() / r_eff
            base_step_norm = lr * gamma * torch.sqrt(direction_r.square() + direction_tau.square())
            transformed_step_norm = torch.sqrt(a_r.square() + effective_a_tau.square())
            ratio = transformed_step_norm / base_step_norm.clamp_min(torch.finfo(base_step_norm.dtype).tiny)
            samples = self._sample_same_cells_cpu(
                {
                    "polar_radius_sq": radius_sq,
                    "polar_angle_step": delta_phi,
                    "polar_angle_step_abs": delta_phi.abs(),
                    "polar_radial_step": a_r,
                    "polar_radial_step_abs": a_r.abs(),
                    "polar_radial_step_rel": radial_step_rel,
                    "polar_trust_q": q,
                    "polar_trust_alpha": alpha,
                    "polar_trust_active": trust_active,
                    "polar_preconditioned_to_adam_ratio": ratio,
                },
                max_samples,
            )
            self._pa_stats_parts.append(
                {
                    **samples,
                    "polar_trust_active_hits": int(trust_active.sum().item()),
                    "polar_trust_active_count": int(trust_active.numel()),
                    "polar_trust_alpha_min": float(alpha.min().item()) if alpha.numel() else 1.0,
                    "polar_angle_step_abs_max": float(delta_phi.abs().max().item()) if delta_phi.numel() else 0.0,
                    "polar_radial_step_rel_max": float(radial_step_rel.max().item()) if radial_step_rel.numel() else 0.0,
                    "polar_radius_sq_min": float(radius_sq.min().item()) if radius_sq.numel() else 0.0,
                    "polar_radius_sq_max": float(radius_sq.max().item()) if radius_sq.numel() else 0.0,
                    "polar_trust_preserve_direction": 1 if group.get("pa_preserve_direction", True) else 0,
                    "sampled_pair_cells": int(samples["polar_radius_sq"].numel()),
                    "pa_warmup_factor": float(gamma),
                    "rope_qk_kind": group.get("rope_qk_kind"),
                }
            )

        new_r = (r + a_r).clamp_min(hard_min)
        cos_delta = torch.cos(delta_phi)
        sin_delta = torch.sin(delta_phi)
        new_cos = cos_phi * cos_delta - sin_phi * sin_delta
        new_sin = sin_phi * cos_delta + cos_phi * sin_delta
        return new_r * new_cos, new_r * new_sin

    def _paired_update_heads(
        self,
        data_heads: torch.Tensor,
        direction_heads: torch.Tensor,
        pair_update,
    ) -> torch.Tensor:
        pairing = "llama"
        group = None
        if isinstance(pair_update, tuple):
            pair_update, group = pair_update
            pairing = group["rope_pairing"]

        if pairing == "llama":
            x_slice = slice(0, data_heads.shape[1] // 2)
            y_slice = slice(data_heads.shape[1] // 2, data_heads.shape[1])
            x = data_heads[:, x_slice, :]
            y = data_heads[:, y_slice, :]
            gx = direction_heads[:, x_slice, :]
            gy = direction_heads[:, y_slice, :]
            new_x, new_y = pair_update(x, y, gx, gy)
            updated = data_heads.clone()
            updated[:, x_slice, :] = new_x
            updated[:, y_slice, :] = new_y
            return updated

        x = data_heads[:, 0::2, :]
        y = data_heads[:, 1::2, :]
        gx = direction_heads[:, 0::2, :]
        gy = direction_heads[:, 1::2, :]
        new_x, new_y = pair_update(x, y, gx, gy)
        updated = data_heads.clone()
        updated[:, 0::2, :] = new_x
        updated[:, 1::2, :] = new_y
        return updated

    def _scale_rotate_heads(
        self,
        data_heads: torch.Tensor,
        direction_heads: torch.Tensor,
        lr: float,
        group: dict[str, Any],
    ) -> torch.Tensor:
        pairing = group["rope_pairing"]
        if pairing == "llama":
            return self._scale_rotate_labeled_pairs(
                data_heads,
                direction_heads,
                lr,
                group,
                x_slice=slice(0, data_heads.shape[1] // 2),
                y_slice=slice(data_heads.shape[1] // 2, data_heads.shape[1]),
            )

        x = data_heads[:, 0::2, :]
        y = data_heads[:, 1::2, :]
        gx = direction_heads[:, 0::2, :]
        gy = direction_heads[:, 1::2, :]
        new_x, new_y = self._scale_rotate_pair_values(x, y, gx, gy, lr, group)

        updated = data_heads.clone()
        updated[:, 0::2, :] = new_x
        updated[:, 1::2, :] = new_y
        return updated

    def _first_order_heads(
        self,
        data_heads: torch.Tensor,
        direction_heads: torch.Tensor,
        lr: float,
        group: dict[str, Any],
    ) -> torch.Tensor:
        return self._paired_update_heads(
            data_heads,
            direction_heads,
            (
                lambda x, y, gx, gy: self._first_order_pair_values(x, y, gx, gy, lr, group),
                group,
            ),
        )

    def _first_order_regularized_heads(
        self,
        data_heads: torch.Tensor,
        direction_heads: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
    ) -> torch.Tensor:
        if "pa_tau_sq" not in state:
            radius_sq = data_heads.square().reshape(data_heads.shape[0], data_heads.shape[1], -1)
            if group["rope_pairing"] == "llama":
                x = radius_sq[:, : data_heads.shape[1] // 2, :]
                y = radius_sq[:, data_heads.shape[1] // 2 :, :]
                pair_radius_sq = x + y
            else:
                pair_radius_sq = radius_sq[:, 0::2, :] + radius_sq[:, 1::2, :]
            initial_mean_radius_sq = float(pair_radius_sq.mean().item()) if pair_radius_sq.numel() else 0.0
            state["pa_tau_sq"] = max(float(group.get("pa_tau_ratio", 0.01)) * initial_mean_radius_sq, float(group["radius_eps"]))

        tau_sq = float(state["pa_tau_sq"])
        return self._paired_update_heads(
            data_heads,
            direction_heads,
            (
                lambda x, y, gx, gy: self._first_order_regularized_pair_values(
                    x,
                    y,
                    gx,
                    gy,
                    lr,
                    group,
                    tau_sq,
                ),
                group,
            ),
        )

    def _scale_rotate_labeled_pairs(
        self,
        data_heads: torch.Tensor,
        direction_heads: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        *,
        x_slice: slice,
        y_slice: slice,
    ) -> torch.Tensor:
        x = data_heads[:, x_slice, :]
        y = data_heads[:, y_slice, :]
        gx = direction_heads[:, x_slice, :]
        gy = direction_heads[:, y_slice, :]
        new_x, new_y = self._scale_rotate_pair_values(x, y, gx, gy, lr, group)

        updated = data_heads.clone()
        updated[:, x_slice, :] = new_x
        updated[:, y_slice, :] = new_y
        return updated

    def _scale_rotate_pair_values(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        gx: torch.Tensor,
        gy: torch.Tensor,
        lr: float,
        group: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lambda_sq = self._lambda_sq(
            num_pairs=x.shape[1],
            device=x.device,
            dtype=x.dtype,
            group=group,
        ).view(1, -1, 1)
        lambda_sq_raw = None
        lambda_sq_lower_clipped = None
        lambda_sq_upper_clipped = None
        if self.pa_log_stats and group["lambda_map"] in {"log_sq_clip", "log1p_sq_clip"}:
            lambda_sq_raw = self._direct_sq_clip_lambda_sq_raw(
                num_pairs=x.shape[1],
                device=x.device,
                dtype=x.dtype,
                group=group,
            ).view(1, -1, 1)
            lambda_sq_raw = self._apply_lambda_permutation(
                lambda_sq_raw.reshape(-1), group
            ).view(1, -1, 1)
            lambda_min_sq = float(group["lambda_min"]) * float(group["lambda_min"])
            lambda_max_sq = float(group["lambda_max"]) * float(group["lambda_max"])
            lambda_sq_lower_clipped = lambda_sq_raw < lambda_min_sq
            lambda_sq_upper_clipped = lambda_sq_raw > lambda_max_sq

        radius_sq = (x.square() + y.square()).clamp_min(group["radius_eps"])
        precondition_scope = group.get("pa_precondition_scope", "angular")
        if precondition_scope == "angular":
            # Keep this branch identical to the historical implementation.
            radial_step_raw = (x * gx + y * gy) / radius_sq
            phase_step_raw = (y * gx - x * gy) / (lambda_sq * radius_sq)
        elif precondition_scope == "radial":
            radial_step_raw = (x * gx + y * gy) / (lambda_sq * radius_sq)
            phase_step_raw = (y * gx - x * gy) / radius_sq
        elif precondition_scope == "both":
            radial_step_raw = (x * gx + y * gy) / (lambda_sq * radius_sq)
            phase_step_raw = (y * gx - x * gy) / (lambda_sq * radius_sq)
        else:
            raise ValueError(
                "pa_precondition_scope must be 'angular', 'radial', or 'both', "
                f"got {precondition_scope!r}."
            )
        radial_step = lr * radial_step_raw
        phase_step = lr * phase_step_raw
        radial_step_raw_for_clip = radial_step
        phase_step_raw_for_clip = phase_step

        scale_clip = group["scale_clip"]
        theta_clip = group["theta_clip"]
        if scale_clip is not None and scale_clip > 0.0:
            radial_step = radial_step.clamp(min=-scale_clip, max=scale_clip)
        if theta_clip is not None and theta_clip > 0.0:
            phase_step = phase_step.clamp(min=-theta_clip, max=theta_clip)

        self._append_pa_stats(
            lambda_sq=lambda_sq,
            lambda_sq_raw=lambda_sq_raw,
            lambda_sq_lower_clipped=lambda_sq_lower_clipped,
            lambda_sq_upper_clipped=lambda_sq_upper_clipped,
            radial_step_raw=radial_step_raw,
            phase_step_raw=phase_step_raw,
            radial_step_raw_for_clip=radial_step_raw_for_clip,
            phase_step_raw_for_clip=phase_step_raw_for_clip,
            radial_step=radial_step,
            phase_step=phase_step,
            scale_clip=scale_clip,
            theta_clip=theta_clip,
            lambda_map=group.get("lambda_map"),
        )

        scale = 1.0 - radial_step
        cos_theta = torch.cos(phase_step)
        sin_theta = torch.sin(phase_step)

        new_x = scale * (x * cos_theta - y * sin_theta)
        new_y = scale * (x * sin_theta + y * cos_theta)
        if lr != 0.0:
            effective_x = (x - new_x) / lr
            effective_y = (y - new_y) / lr
        else:
            effective_x = torch.zeros_like(x)
            effective_y = torch.zeros_like(y)
        self._append_first_order_stats(
            lambda_sq=lambda_sq,
            lambda_sq_raw=lambda_sq_raw,
            lambda_sq_lower_clipped=lambda_sq_lower_clipped,
            lambda_sq_upper_clipped=lambda_sq_upper_clipped,
            preconditioned_norm=torch.sqrt(effective_x.square() + effective_y.square()),
            adam_norm=torch.sqrt(gx.square() + gy.square()),
            radius_sq=x.square() + y.square(),
            lambda_map=group.get("lambda_map"),
        )
        return new_x, new_y

    def _lambda_sq_with_optional_raw(
        self,
        *,
        num_pairs: int,
        device: torch.device,
        dtype: torch.dtype,
        group: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        lambda_sq = self._lambda_sq(
            num_pairs=num_pairs,
            device=device,
            dtype=dtype,
            group=group,
        ).view(1, -1, 1)
        lambda_sq_raw = None
        lambda_sq_lower_clipped = None
        lambda_sq_upper_clipped = None
        if self.pa_log_stats and group["lambda_map"] in {"log_sq_clip", "log1p_sq_clip"}:
            lambda_sq_raw = self._direct_sq_clip_lambda_sq_raw(
                num_pairs=num_pairs,
                device=device,
                dtype=dtype,
                group=group,
            ).view(1, -1, 1)
            lambda_sq_raw = self._apply_lambda_permutation(
                lambda_sq_raw.reshape(-1), group
            ).view(1, -1, 1)
            lambda_min_sq = float(group["lambda_min"]) * float(group["lambda_min"])
            lambda_max_sq = float(group["lambda_max"]) * float(group["lambda_max"])
            lambda_sq_lower_clipped = lambda_sq_raw < lambda_min_sq
            lambda_sq_upper_clipped = lambda_sq_raw > lambda_max_sq
        return lambda_sq, lambda_sq_raw, lambda_sq_lower_clipped, lambda_sq_upper_clipped

    def _first_order_pair_values(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        dx: torch.Tensor,
        dy: torch.Tensor,
        lr: float,
        group: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lambda_sq, lambda_sq_raw, lambda_sq_lower_clipped, lambda_sq_upper_clipped = self._lambda_sq_with_optional_raw(
            num_pairs=x.shape[1],
            device=x.device,
            dtype=x.dtype,
            group=group,
        )
        radius_sq = x.square() + y.square()
        safe_radius_sq = radius_sq.clamp_min(group["radius_eps"])
        dot = x * dx + y * dy
        cross = y * dx - x * dy
        alpha = lambda_sq.reciprocal()
        pd_x_projected = (x * dot + alpha * y * cross) / safe_radius_sq
        pd_y_projected = (y * dot - alpha * x * cross) / safe_radius_sq
        use_adam = radius_sq <= group["radius_eps"]
        pd_x = torch.where(use_adam, dx, pd_x_projected)
        pd_y = torch.where(use_adam, dy, pd_y_projected)

        self._append_first_order_stats(
            lambda_sq=lambda_sq,
            lambda_sq_raw=lambda_sq_raw,
            lambda_sq_lower_clipped=lambda_sq_lower_clipped,
            lambda_sq_upper_clipped=lambda_sq_upper_clipped,
            preconditioned_norm=torch.sqrt(pd_x.square() + pd_y.square()),
            adam_norm=torch.sqrt(dx.square() + dy.square()),
            radius_sq=radius_sq,
            lambda_map=group.get("lambda_map"),
        )

        return x - lr * pd_x, y - lr * pd_y

    def _first_order_regularized_pair_values(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        dx: torch.Tensor,
        dy: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        tau_sq: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lambda_sq, lambda_sq_raw, lambda_sq_lower_clipped, lambda_sq_upper_clipped = self._lambda_sq_with_optional_raw(
            num_pairs=x.shape[1],
            device=x.device,
            dtype=x.dtype,
            group=group,
        )
        radius_sq = x.square() + y.square()
        denom = radius_sq + tau_sq
        dot = x * dx + y * dy
        cross = y * dx - x * dy
        alpha = lambda_sq.reciprocal()
        pd_x = (tau_sq * dx + x * dot + alpha * y * cross) / denom
        pd_y = (tau_sq * dy + y * dot - alpha * x * cross) / denom

        self._append_first_order_stats(
            lambda_sq=lambda_sq,
            lambda_sq_raw=lambda_sq_raw,
            lambda_sq_lower_clipped=lambda_sq_lower_clipped,
            lambda_sq_upper_clipped=lambda_sq_upper_clipped,
            preconditioned_norm=torch.sqrt(pd_x.square() + pd_y.square()),
            adam_norm=torch.sqrt(dx.square() + dy.square()),
            radius_sq=radius_sq,
            tau_sq=tau_sq,
            lambda_map=group.get("lambda_map"),
        )

        return x - lr * pd_x, y - lr * pd_y

    def _log_sq_clip_lambda_sq_raw(
        self,
        *,
        num_pairs: int,
        device: torch.device,
        dtype: torch.dtype,
        group: dict[str, Any],
    ) -> torch.Tensor:
        pair_index = torch.arange(num_pairs, device=device, dtype=torch.float32)
        rope_dim = int(group["head_dim"])
        inv_freq = group["rope_base"] ** (-(2.0 * pair_index) / float(rope_dim))
        return inv_freq.clamp_min(1e-30).log().square().to(dtype=dtype)

    def _log1p_sq_clip_lambda_sq_raw(
        self,
        *,
        num_pairs: int,
        device: torch.device,
        dtype: torch.dtype,
        group: dict[str, Any],
    ) -> torch.Tensor:
        pair_index = torch.arange(num_pairs, device=device, dtype=torch.float32)
        rope_dim = int(group["head_dim"])
        inv_freq = group["rope_base"] ** (-(2.0 * pair_index) / float(rope_dim))
        return inv_freq.log1p().square().to(dtype=dtype)

    def _direct_sq_clip_lambda_sq_raw(
        self,
        *,
        num_pairs: int,
        device: torch.device,
        dtype: torch.dtype,
        group: dict[str, Any],
    ) -> torch.Tensor:
        if group["lambda_map"] == "log1p_sq_clip":
            return self._log1p_sq_clip_lambda_sq_raw(
                num_pairs=num_pairs,
                device=device,
                dtype=dtype,
                group=group,
            )
        return self._log_sq_clip_lambda_sq_raw(
            num_pairs=num_pairs,
            device=device,
            dtype=dtype,
            group=group,
        )

    def _tangent_log_interp_lambda_sq(
        self,
        *,
        num_pairs: int,
        device: torch.device,
        dtype: torch.dtype,
        group: dict[str, Any],
    ) -> torch.Tensor:
        pair_index = torch.arange(num_pairs, device=device, dtype=torch.float32)
        rope_dim = int(group["head_dim"])
        theta = group["rope_base"] ** (-(2.0 * pair_index) / float(rope_dim))

        if num_pairs == 1:
            low_frequency_score = torch.zeros_like(theta)
        else:
            log_theta = theta.clamp_min(1e-30).log()
            denominator = (log_theta.max() - log_theta.min()).clamp_min(1e-12)
            low_frequency_score = (log_theta.max() - log_theta) / denominator

        low_frequency_score = low_frequency_score.clamp(0.0, 1.0)
        a_high = float(group.get("tangent_multiplier_high", 1.0))
        a_low = float(group.get("tangent_multiplier_low", 1.0))
        if a_high <= 0.0 or a_low <= 0.0:
            raise ValueError(
                "Tangential multipliers must be strictly positive, got "
                f"high={a_high}, low={a_low}"
            )

        log_a = (1.0 - low_frequency_score) * math.log(a_high) + low_frequency_score * math.log(a_low)
        tangent_multiplier = torch.exp(log_a).clamp(min=min(a_high, a_low), max=max(a_high, a_low))
        if num_pairs > 0:
            tangent_multiplier[0] = a_high
            tangent_multiplier[-1] = a_low
        lambda_sq = tangent_multiplier.reciprocal()
        if not torch.isfinite(lambda_sq).all() or (lambda_sq <= 0.0).any():
            raise ValueError("tangent_log_interp produced non-finite or non-positive lambda_sq values")
        return lambda_sq.to(dtype=dtype)

    def _lambda_sq(
        self,
        *,
        num_pairs: int,
        device: torch.device,
        dtype: torch.dtype,
        group: dict[str, Any],
    ) -> torch.Tensor:
        """Return the effective lambda-squared vector from a device cache."""

        position_offsets = tuple(
            group.get("position_offsets", (1, 2, 4, 8, 16, 32, 64, 128))
        )
        configured_position_weights = group.get("position_weights")
        position_weights = tuple(
            float(value)
            for value in (
                (1.0,) * len(position_offsets)
                if configured_position_weights is None
                else configured_position_weights
            )
        )
        cache_key = (
            int(num_pairs),
            device.type,
            device.index,
            dtype,
            group.get("lambda_map", "log_clip"),
            int(group.get("head_dim", num_pairs * 2)),
            float(group.get("rope_base", 10000.0)),
            float(group.get("lambda_min", 1.0)),
            float(group.get("lambda_max", 4.0)),
            group.get("lambda_permutation", "original"),
            int(group.get("lambda_permutation_seed", 0)),
            float(group.get("position_kappa", 16.0)),
            position_offsets,
            position_weights,
            group.get("position_logcomp_match", "range"),
            group.get("position_mean_reference_map", "log_clip"),
            float(group.get("position_mean_tolerance", 1e-12)),
            group.get("position_sequence_length"),
            group.get("rope_pairing", "llama"),
            float(group.get("tangent_multiplier_high", 1.0)),
            float(group.get("tangent_multiplier_low", 1.0)),
        )
        cached = self._lambda_profile_device_cache.get(cache_key)
        if cached is None:
            cached = self._lambda_sq_uncached(
                num_pairs=num_pairs,
                device=device,
                dtype=dtype,
                group=group,
            )
            self._lambda_profile_device_cache[cache_key] = cached
        return cached

    def _lambda_sq_uncached(
        self,
        *,
        num_pairs: int,
        device: torch.device,
        dtype: torch.dtype,
        group: dict[str, Any],
    ) -> torch.Tensor:
        lambda_map = group["lambda_map"]

        if lambda_map in POSITION_ENERGY_MAPS or lambda_map == CONSTANT_MATCHED:
            rope_dim = int(group["head_dim"])
            if num_pairs != rope_dim // 2:
                raise ValueError(
                    "position-energy profile length must equal head_dim // 2: "
                    f"num_pairs={num_pairs}, head_dim={rope_dim}"
                )
            offsets = tuple(
                group.get("position_offsets", (1, 2, 4, 8, 16, 32, 64, 128))
            )
            sequence_length = group.get("position_sequence_length")
            if sequence_length is None:
                sequence_length = max(256, max(offsets) + 1)
            profile = get_pa_frequency_profile(
                lambda_map,
                head_dim=rope_dim,
                rope_base=float(group["rope_base"]),
                max_length=int(sequence_length),
                rope_pairing=group.get("rope_pairing", "llama"),
                position_kappa=float(group.get("position_kappa", 16.0)),
                position_offsets=offsets,
                position_weights=(
                    (1.0,) * len(offsets)
                    if group.get("position_weights") is None
                    else tuple(group["position_weights"])
                ),
                position_logcomp_match=group.get(
                    "position_logcomp_match", "range"
                ),
                lambda_min=float(group.get("lambda_min", 1.0)),
                lambda_max=float(group.get("lambda_max", 4.0)),
                position_mean_reference_map=group.get(
                    "position_mean_reference_map", "log_clip"
                ),
                position_mean_tolerance=float(
                    group.get("position_mean_tolerance", 1e-12)
                ),
                lambda_permutation=group.get("lambda_permutation", "original"),
                lambda_permutation_seed=int(
                    group.get("lambda_permutation_seed", 0)
                ),
            )
            return torch.tensor(
                profile.lambda_sq, device=device, dtype=torch.float64
            ).to(dtype=dtype)

        if lambda_map == "none":
            lambda_sq = torch.ones(num_pairs, device=device, dtype=dtype)
            return self._apply_lambda_permutation(lambda_sq, group)

        if lambda_map == "tangent_log_interp":
            lambda_sq = self._tangent_log_interp_lambda_sq(
                num_pairs=num_pairs,
                device=device,
                dtype=dtype,
                group=group,
            )
            return self._apply_lambda_permutation(lambda_sq, group)

        pair_index = torch.arange(num_pairs, device=device, dtype=torch.float32)
        rope_dim = int(group["head_dim"])
        inv_freq = group["rope_base"] ** (-(2.0 * pair_index) / float(rope_dim))

        if lambda_map == "rope_theta_raw":
            lambda_sq = inv_freq.square()
            if not torch.isfinite(lambda_sq).all() or (lambda_sq <= 0.0).any():
                raise ValueError(
                    "rope_theta_raw produced non-finite or non-positive lambda_sq values"
                )
            return self._apply_lambda_permutation(
                lambda_sq.to(dtype=dtype), group
            )

        lambda_min = float(group["lambda_min"])
        lambda_max = float(group["lambda_max"])

        if lambda_map in {"log_sq_clip", "log1p_sq_clip"}:
            lambda_sq = self._direct_sq_clip_lambda_sq_raw(
                num_pairs=num_pairs,
                device=device,
                dtype=torch.float32,
                group=group,
            ).clamp(min=lambda_min * lambda_min, max=lambda_max * lambda_max)
            return self._apply_lambda_permutation(
                lambda_sq.to(dtype=dtype), group
            )

        if num_pairs == 1:
            freq_score = torch.ones_like(inv_freq)
        elif lambda_map == "linear_clip":
            freq_score = (inv_freq - inv_freq.min()) / (inv_freq.max() - inv_freq.min()).clamp_min(1e-12)
        else:
            log_freq = inv_freq.clamp_min(1e-30).log()
            freq_score = (log_freq - log_freq.min()) / (log_freq.max() - log_freq.min()).clamp_min(1e-12)

        freq_score = freq_score.clamp(0.0, 1.0)
        lambda_value = lambda_min + (lambda_max - lambda_min) * freq_score
        lambda_sq = lambda_value.square().clamp(min=lambda_min * lambda_min, max=lambda_max * lambda_max)
        return self._apply_lambda_permutation(lambda_sq.to(dtype=dtype), group)

    def _apply_lambda_permutation(
        self,
        lambda_sq: torch.Tensor,
        group: dict[str, Any],
    ) -> torch.Tensor:
        """Reassign a fixed lambda multiset without changing its values.

        The permutation is applied after constructing the base mapping.  Thus
        original/reverse/random differ only in which RoPE pair receives each
        value.  Random permutations use a dedicated seed rather than the
        training seed, so all training seeds test the same assignment.
        """

        permutation = group.get("lambda_permutation", "original")
        if permutation == "original" or lambda_sq.numel() <= 1:
            return lambda_sq
        if permutation == "reverse":
            return lambda_sq.flip(0)
        if permutation != "random":
            raise ValueError(
                "lambda_permutation must be 'original', 'reverse', or 'random', "
                f"got {permutation!r}."
            )

        seed = int(group.get("lambda_permutation_seed", 0))
        if seed < 0:
            raise ValueError("lambda_permutation_seed must be >= 0")
        device_index = lambda_sq.device.index
        cache_key = (
            int(lambda_sq.numel()),
            seed,
            lambda_sq.device.type,
            device_index,
        )
        index = self._lambda_permutation_cache.get(cache_key)
        if index is None:
            # Fisher-Yates driven by SplitMix64.  Keeping the PRNG algorithm
            # local makes the exact assignment independent of PyTorch/CUDA
            # versions while avoiding any mutation of global RNG state.
            indices = list(range(lambda_sq.numel()))
            mask = (1 << 64) - 1
            state = seed & mask
            for position in range(len(indices) - 1, 0, -1):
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
            index = torch.tensor(
                indices, dtype=torch.long, device=lambda_sq.device
            )
            self._lambda_permutation_cache[cache_key] = index
        return lambda_sq.index_select(0, index)


class _FunctionalPAGeometry:
    """Stateless host for the PA kernels shared by external base optimizers."""

    _append_pa_stats = PositionAwareAdam._append_pa_stats
    _append_first_order_stats = PositionAwareAdam._append_first_order_stats
    _lambda_metric_a_for_group = PositionAwareAdam._lambda_metric_a_for_group
    _paired_update_heads = PositionAwareAdam._paired_update_heads
    _scale_rotate_heads = PositionAwareAdam._scale_rotate_heads
    _first_order_heads = PositionAwareAdam._first_order_heads
    _first_order_regularized_heads = PositionAwareAdam._first_order_regularized_heads
    _scale_rotate_labeled_pairs = PositionAwareAdam._scale_rotate_labeled_pairs
    _scale_rotate_pair_values = PositionAwareAdam._scale_rotate_pair_values
    _lambda_sq_with_optional_raw = PositionAwareAdam._lambda_sq_with_optional_raw
    _first_order_pair_values = PositionAwareAdam._first_order_pair_values
    _first_order_regularized_pair_values = PositionAwareAdam._first_order_regularized_pair_values
    _log_sq_clip_lambda_sq_raw = PositionAwareAdam._log_sq_clip_lambda_sq_raw
    _log1p_sq_clip_lambda_sq_raw = PositionAwareAdam._log1p_sq_clip_lambda_sq_raw
    _direct_sq_clip_lambda_sq_raw = PositionAwareAdam._direct_sq_clip_lambda_sq_raw
    _tangent_log_interp_lambda_sq = PositionAwareAdam._tangent_log_interp_lambda_sq
    _lambda_sq = PositionAwareAdam._lambda_sq
    _lambda_sq_uncached = PositionAwareAdam._lambda_sq_uncached
    _apply_lambda_permutation = PositionAwareAdam._apply_lambda_permutation
    _base_direction_polar_heads = PositionAwareAdam._base_direction_polar_heads
    _base_direction_polar_pair_values = PositionAwareAdam._base_direction_polar_pair_values

    def __init__(self) -> None:
        # Existing kernels already guard all diagnostic work with this flag.
        # Keeping it false makes the public transform allocation-free beyond
        # the tensors required by the actual geometry.
        self.pa_log_stats = False
        self.pa_log_stats_samples = 0
        self._pa_stats_parts: list[dict[str, Any]] = []
        self._lambda_permutation_cache: dict[
            tuple[int, int, str, int | None], torch.Tensor
        ] = {}
        self._lambda_profile_device_cache: dict[tuple[Any, ...], torch.Tensor] = {}

    def _score_metric_for_group(self, group: dict[str, Any]) -> torch.Tensor | None:
        if not group.get("pa_score_metric", False):
            return None

        metric = group.get("pa_score_metric_a")
        if metric is None:
            kind = group.get("rope_qk_kind")
            if kind == "q":
                metric = group.get("pa_score_metric_a_q")
            elif kind == "k":
                metric = group.get("pa_score_metric_a_k")

        if metric is None:
            raise ValueError(
                "pa_score_metric=True requires group['pa_score_metric_a'] or the "
                "matching Q/K-specific metric tensor for apply_pa_transform()."
            )
        if not isinstance(metric, torch.Tensor):
            metric = torch.as_tensor(metric, dtype=torch.float32)
        return metric


def _compute_pa_updated_data(
    param: torch.Tensor,
    base_update: torch.Tensor,
    lr: float,
    group: dict[str, Any],
    state: dict[str, Any],
    *,
    engine: PositionAwareAdam | _FunctionalPAGeometry | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return float32 ``(param, base_direction, retracted_param)`` tensors."""

    if param.shape != base_update.shape:
        raise ValueError(
            "PA base update must have exactly the parameter shape, got "
            f"param={tuple(param.shape)} and base_update={tuple(base_update.shape)}."
        )

    num_heads = group.get("num_heads")
    head_dim = group.get("head_dim")
    if num_heads is None or head_dim is None:
        raise ValueError("PA transform requires num_heads and head_dim in the param group.")
    num_heads = int(num_heads)
    head_dim = int(head_dim)
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {head_dim}.")
    if group.get("rope_pairing", "llama") not in {"llama", "adjacent"}:
        raise ValueError("rope_pairing must be either 'llama' or 'adjacent'.")

    data = param.detach().float()
    direction = base_update.detach().float()

    if param.ndim == 2:
        if param.shape[0] != num_heads * head_dim:
            raise ValueError(
                "2D RoPE-aware parameters must have shape "
                f"[num_heads * head_dim, in_features], got {tuple(param.shape)}."
            )
    elif param.ndim == 3:
        if param.shape[0] != num_heads or param.shape[1] != head_dim:
            raise ValueError(
                "3D RoPE-aware parameters must have shape "
                f"[num_heads, head_dim, in_features], got {tuple(param.shape)}."
            )
    else:
        raise ValueError(f"Unsupported RoPE-aware parameter shape: {tuple(param.shape)}")

    data_heads = data.reshape(num_heads, head_dim, -1)
    direction_heads = direction.reshape(num_heads, head_dim, -1)
    if engine is None:
        engine = _FunctionalPAGeometry()

    update_mode = group.get("pa_update_mode", "scale_rotate")
    if update_mode == "scale_rotate":
        updated_heads = engine._scale_rotate_heads(data_heads, direction_heads, lr, group)
    elif update_mode == "first_order":
        updated_heads = engine._first_order_heads(data_heads, direction_heads, lr, group)
    elif update_mode == "first_order_regularized":
        updated_heads = engine._first_order_regularized_heads(data_heads, direction_heads, lr, group, state)
    elif update_mode in {"polar_riemannian", "polar_riemannian_adamw"}:
        updated_heads = engine._base_direction_polar_heads(data_heads, direction_heads, lr, group, state)
    else:
        raise ValueError(f"Unsupported pa_update_mode: {update_mode}")

    return data, direction, updated_heads.reshape_as(data)
