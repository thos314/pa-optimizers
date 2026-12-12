"""Position-aware Muon with an AdamW fallback.

The optimizer deliberately has one :class:`torch.optim.Optimizer` state dict.
Hidden-layer matrices use Muon, RoPE Q/K matrices additionally pass the Muon
direction through the existing PA geometry, and all remaining parameters use
AdamW. DDP gradients are already synchronized by the training loop. In a
distributed run, each rank owns a deterministic subset of matrix parameters,
computes their Muon/PA directions, and publishes the updated parameters while
retaining only its owned matrix-momentum state.

For PA-enabled Q/K groups, ``pa_muon_decay_order`` selects whether the PA
geometry reads the historical pre-decay parameter or the decayed parameter,
matching PA-AdamW's retraction base point.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.distributed as dist

from .my_adam_optimizer import (
    PositionAwareAdam,
    apply_pa_transform,
    resolve_tangent_multiplier_endpoints,
)
from .rope_layout import RopeProjectionLayout, resolve_rope_projection_layout


__all__ = [
    "NS_COEFFICIENTS",
    "PAMuon",
    "build_pa_muon_param_groups",
    "compute_muon_direction",
    "muon_update_scale",
    "newton_schulz_orthogonalize",
]


NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
_ADJUST_LR_FNS = {"original", "match_rms_adamw", "spectral_unclamped"}
_OPTIMIZER_KINDS = {"pa_muon_qk", "muon_matrix", "adamw_fallback"}
_NS_COMPUTE_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
_FUSED_QKV_NAMES = {
    "c_attn",
    "in_proj",
    "in_proj_weight",
    "qkv",
    "qkv_proj",
    "qkv_weight",
    "query_key_value",
    "w_pack",
    "w_pack_weight",
    "wqkv",
}


_DISTRIBUTED_STATE_FORMAT = "rank_sharded_v1"
_DISTRIBUTED_OWNER_RULE = "param_group_index_mod_world_size"


def _distributed_rank_world() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _tensors_all_finite(tensors: Iterable[torch.Tensor]) -> bool:
    """Check a tensor collection with one host synchronization.

    ``torch._foreach_norm`` uses the backend's multi-tensor path for each
    device/dtype bucket.  Infinity norm is finite exactly when every element
    is finite, while avoiding the old per-parameter ``isfinite(...).all()``
    device synchronizations in the production optimizer step.
    """

    buckets: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = defaultdict(list)
    for tensor in tensors:
        if tensor.numel() > 0:
            buckets[(tensor.device, tensor.dtype)].append(tensor.detach())
    if not buckets:
        return True

    norms: list[torch.Tensor] = []
    for bucket in buckets.values():
        try:
            norms.extend(torch._foreach_norm(bucket, ord=float("inf")))
        except (RuntimeError, TypeError):
            # Older CPU/test builds may not implement foreach norm for every
            # dtype. This fallback still performs only one final host sync.
            norms.extend(torch.linalg.vector_norm(tensor, ord=float("inf")) for tensor in bucket)
    finite = torch.stack(
        [torch.isfinite(norm).to(device=norms[0].device) for norm in norms]
    ).all()
    return bool(finite.item())


def _first_nonfinite_name(
    named_tensors: Iterable[tuple[str, torch.Tensor]],
) -> str | None:
    """Slow failure-only localization after an aggregate check has failed."""

    for name, tensor in named_tensors:
        if not bool(torch.isfinite(tensor.detach()).all().item()):
            return name
    return None


def muon_update_scale(rows: int, cols: int, adjust_lr_fn: str) -> float:
    """Return PyTorch Muon's shape-dependent update multiplier.

    ``rows`` and ``cols`` are the original two dimensions of the parameter,
    conventionally ``(fan_out, fan_in)``.  This scale multiplies the
    Newton--Schulz output; it is not a param-group learning rate.
    """

    if rows <= 0 or cols <= 0:
        raise ValueError(f"Muon matrix dimensions must be positive, got {(rows, cols)}")
    if adjust_lr_fn == "original":
        return math.sqrt(max(1.0, float(rows) / float(cols)))
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * math.sqrt(float(max(rows, cols)))
    if adjust_lr_fn == "spectral_unclamped":
        return math.sqrt(float(rows) / float(cols))
    raise ValueError(
        f"Unknown Muon adjust_lr_fn={adjust_lr_fn!r}; expected one of "
        f"{sorted(_ADJUST_LR_FNS)}"
    )


def _resolve_ns_compute_dtype(value: str | torch.dtype) -> tuple[str, torch.dtype]:
    if isinstance(value, torch.dtype):
        for name, dtype in _NS_COMPUTE_DTYPES.items():
            if value == dtype:
                return name, dtype
        raise ValueError(
            "PA-Muon Newton--Schulz compute dtype must be torch.bfloat16 or "
            f"torch.float32, got {value}."
        )
    name = str(value).strip().lower()
    if name not in _NS_COMPUTE_DTYPES:
        raise ValueError(
            "PA_MUON_NS_COMPUTE_DTYPE must be 'bfloat16' or 'float32', "
            f"got {value!r}."
        )
    return name, _NS_COMPUTE_DTYPES[name]


def _orthogonality_defect(matrix: torch.Tensor) -> float:
    """Relative Frobenius defect on the smaller side of a 2D matrix."""

    work = matrix.detach().float()
    rows, cols = work.shape
    if rows <= cols:
        gram = work @ work.transpose(0, 1)
        size = rows
    else:
        gram = work.transpose(0, 1) @ work
        size = cols
    identity = torch.eye(size, device=gram.device, dtype=gram.dtype)
    return float(torch.linalg.vector_norm(gram - identity).div(math.sqrt(size)).item())


def newton_schulz_orthogonalize(
    matrix: torch.Tensor,
    *,
    steps: int = 5,
    coefficients: tuple[float, float, float] = NS_COEFFICIENTS,
    eps: float = 1e-7,
    compute_dtype: str | torch.dtype = torch.bfloat16,
    output_dtype: torch.dtype | None = None,
    return_stats: bool = False,
    compute_orthogonality: bool = False,
    check_finite: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Apply the quintic Newton--Schulz iteration to one 2D matrix.

    The work tensor is normalized by its Frobenius norm, transposed when the
    matrix is tall, and evaluated in ``compute_dtype``.  The historical and
    default path uses bfloat16; float32 is exposed only as an explicit
    numerical-diagnosis variant.  The returned tensor has the original shape
    and ``output_dtype`` (the input dtype by default).  No input tensor is
    modified.
    """

    if matrix.ndim != 2:
        raise ValueError(f"Muon Newton--Schulz requires a 2D matrix, got shape {tuple(matrix.shape)}")
    if steps < 0:
        raise ValueError(f"Newton--Schulz steps must be >= 0, got {steps}")
    if steps >= 100:
        raise ValueError(f"Newton--Schulz steps must be < 100, got {steps}")
    if len(coefficients) != 3 or not all(math.isfinite(float(value)) for value in coefficients):
        raise ValueError("Newton--Schulz coefficients must contain three finite values")
    if eps <= 0.0 or not math.isfinite(float(eps)):
        raise ValueError(f"Muon eps must be finite and > 0, got {eps}")
    if check_finite and not torch.isfinite(matrix).all():
        raise FloatingPointError("Muon Newton--Schulz input contains NaN or Inf")

    compute_dtype_name, resolved_compute_dtype = _resolve_ns_compute_dtype(
        compute_dtype
    )
    destination_dtype = output_dtype if output_dtype is not None else matrix.dtype
    work = matrix.detach().to(dtype=resolved_compute_dtype)
    transposed = work.shape[0] > work.shape[1]
    if transposed:
        work = work.transpose(0, 1)

    # Match PyTorch Muon: normalize by the full Frobenius norm and clamp the
    # denominator for an exactly-zero (or extremely small) matrix.
    denominator = work.norm().clamp_min(float(eps))
    work = work / denominator
    a, b, c = (float(value) for value in coefficients)
    for _ in range(steps):
        gram = work @ work.transpose(0, 1)
        polynomial = b * gram + c * (gram @ gram)
        work = a * work + polynomial @ work

    if transposed:
        work = work.transpose(0, 1)
    if check_finite and not torch.isfinite(work).all():
        raise FloatingPointError("Muon Newton--Schulz output contains NaN or Inf")

    output = work.to(dtype=destination_dtype)
    if check_finite and not torch.isfinite(output).all():
        raise FloatingPointError(
            "Muon Newton--Schulz output cast contains NaN or Inf"
        )
    if return_stats:
        stats = {
            "input_fro_norm": float(
                torch.linalg.vector_norm(matrix.detach().float()).item()
            ),
            "output_fro_norm": float(torch.linalg.vector_norm(work.float()).item()),
            "nonfinite_count": 0.0,
            "compute_dtype_float32": 1.0
            if compute_dtype_name == "float32"
            else 0.0,
        }
        if compute_orthogonality:
            stats["orthogonality_defect"] = _orthogonality_defect(work)
        return output, stats
    return output


def compute_muon_direction(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    *,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    ns_coefficients: tuple[float, float, float] = NS_COEFFICIENTS,
    eps: float = 1e-7,
    ns_compute_dtype: str | torch.dtype = torch.bfloat16,
    adjust_lr_fn: str = "match_rms_adamw",
    return_stats: bool = False,
    compute_orthogonality: bool = False,
    check_finite: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Compute one Muon direction and update ``momentum_buffer`` in place.

    ``grad`` and ``momentum_buffer`` must be same-shaped 2D tensors.  The
    gradient is never modified.  The momentum update follows ordinary Muon's
    in-place update path.
    """

    if grad.ndim != 2:
        raise ValueError(f"Muon requires a 2D gradient, got shape {tuple(grad.shape)}")
    if momentum_buffer.shape != grad.shape:
        raise ValueError(
            "Muon momentum buffer shape mismatch: "
            f"gradient={tuple(grad.shape)}, buffer={tuple(momentum_buffer.shape)}"
        )
    if momentum_buffer.device != grad.device:
        raise ValueError("Muon gradient and momentum buffer must be on the same device")
    if not 0.0 <= momentum < 1.0:
        raise ValueError(f"Muon momentum must satisfy 0 <= value < 1, got {momentum}")
    if adjust_lr_fn not in _ADJUST_LR_FNS:
        raise ValueError(
            f"Unknown Muon adjust_lr_fn={adjust_lr_fn!r}; expected one of "
            f"{sorted(_ADJUST_LR_FNS)}"
        )
    momentum_buffer.lerp_(grad, 1.0 - momentum)
    update = grad.lerp(momentum_buffer, momentum) if nesterov else momentum_buffer
    ns_result = newton_schulz_orthogonalize(
        update,
        steps=ns_steps,
        coefficients=ns_coefficients,
        eps=eps,
        compute_dtype=ns_compute_dtype,
        output_dtype=grad.dtype,
        return_stats=return_stats,
        compute_orthogonality=compute_orthogonality,
        check_finite=check_finite,
    )
    if return_stats:
        direction, stats = ns_result
    else:
        direction = ns_result
        stats = None

    scale = muon_update_scale(grad.shape[0], grad.shape[1], adjust_lr_fn)
    direction = direction.mul(scale)
    if check_finite and not torch.isfinite(direction).all():
        raise FloatingPointError(
            "Muon Newton--Schulz shape-scaled direction contains NaN or Inf"
        )
    if stats is not None:
        stats["update_scale"] = scale
        return direction, stats
    return direction


def _unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "module", model)


def _model_config(model: nn.Module) -> RopeProjectionLayout:
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("PA-Muon needs model.config to infer the RoPE head layout")
    return resolve_rope_projection_layout(config)


def _named_parameters_with_aliases(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], dict[int, list[str]]]:
    try:
        all_named = list(model.named_parameters(remove_duplicate=False))
    except TypeError:  # PyTorch versions before remove_duplicate was exposed.
        all_named = list(model.named_parameters())

    aliases: dict[int, list[str]] = defaultdict(list)
    ordered: list[tuple[str, nn.Parameter]] = []
    seen: set[int] = set()
    for name, parameter in all_named:
        aliases[id(parameter)].append(name)
        if id(parameter) not in seen:
            seen.add(id(parameter))
            ordered.append((name, parameter))
    return ordered, aliases


def _is_attention_module(name: str, module: nn.Module) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return leaf == "self_attn" or "llamaattention" in module.__class__.__name__.lower()


def _fused_qkv_members(module: nn.Module) -> list[str]:
    found = []
    for child_name, _ in module.named_children():
        if child_name.lower() in _FUSED_QKV_NAMES:
            found.append(child_name)
    for parameter_name, _ in module.named_parameters(recurse=False):
        if parameter_name.lower() in _FUSED_QKV_NAMES:
            found.append(parameter_name)
    for attribute_name in _FUSED_QKV_NAMES:
        if hasattr(module, attribute_name):
            found.append(attribute_name)
    return sorted(set(found))


def _direct_projection_weight(module: nn.Module, attribute: str) -> nn.Parameter | None:
    projection = getattr(module, attribute, None)
    weight = getattr(projection, "weight", None)
    return weight if isinstance(weight, nn.Parameter) else None


def _is_norm_module(module: nn.Module) -> bool:
    return isinstance(module, nn.LayerNorm) or "norm" in module.__class__.__name__.lower()


def _make_group(
    *,
    params: list[nn.Parameter],
    names: list[str],
    optimizer_kind: str,
    group_name: str,
    lr: float,
    weight_decay: float,
    position_aware: bool,
    pa_common: dict[str, Any],
    rope_qk_kind: str | None = None,
) -> dict[str, Any]:
    group = {
        "params": params,
        "param_names": names,
        "optimizer_kind": optimizer_kind,
        "group_name": group_name,
        "optimizer_name": "pa_muon",
        "state_schema_version": PAMuon.CHECKPOINT_VERSION,
        "lr": float(lr),
        "base_lr": float(lr),
        "initial_lr": float(lr),
        "weight_decay": float(weight_decay),
        "position_aware": position_aware,
        "pa_apply_to": pa_common.get("pa_apply_to", "qk"),
    }
    if position_aware:
        group.update(pa_common)
        group["rope_qk_kind"] = rope_qk_kind
        apply_to = group.get("pa_apply_to", "qk")
        group["pa_transform_enabled"] = apply_to == "qk" or apply_to == rope_qk_kind
    return group


def build_pa_muon_param_groups(
    model: nn.Module,
    *,
    matrix_lr: float,
    qk_lr: float,
    nonmatrix_lr: float,
    weight_decay: float = 0.0,
    pa_muon_decay_order: str = "pa_then_decay",
    rope_base: float = 10000.0,
    rope_pairing: str = "llama",
    pa_apply_to: str = "qk",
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
    """Partition every trainable parameter into exactly one PA-Muon class.

    Q/K and ordinary Muon matrices are recognized from module identity and
    exact projection attributes.  Merely being 2D is not sufficient.
    Embeddings, lm_head, norms, biases, and unrecognized weights use AdamW.
    Every group receives the configured weight decay, including biases and
    normalization gains, matching this project's legacy Muon policy.
    """

    for label, value in {
        "matrix_lr": matrix_lr,
        "qk_lr": qk_lr,
        "nonmatrix_lr": nonmatrix_lr,
        "weight_decay": weight_decay,
    }.items():
        if value < 0.0 or not math.isfinite(float(value)):
            raise ValueError(f"{label} must be finite and >= 0, got {value}")
    if pa_apply_to not in {"qk", "q", "k", "none"}:
        raise ValueError("pa_apply_to must be 'qk', 'q', 'k', or 'none'.")
    if lambda_permutation not in {"original", "reverse", "random"}:
        raise ValueError(
            "lambda_permutation must be 'original', 'reverse', or 'random'"
        )
    if lambda_permutation_seed < 0:
        raise ValueError("lambda_permutation_seed must be >= 0")
    if pa_precondition_scope not in {"angular", "radial", "both"}:
        raise ValueError(
            "pa_precondition_scope must be 'angular', 'radial', or 'both'."
        )
    if pa_muon_decay_order not in {"pa_then_decay", "decay_then_pa"}:
        raise ValueError(
            "pa_muon_decay_order must be 'pa_then_decay' or 'decay_then_pa'."
        )
    if (pa_score_metric or pa_lambda_metric) and pa_apply_to != "qk":
        raise ValueError("PA score/lambda metrics currently require pa_apply_to='qk'.")

    module = _unwrap_model(model)
    layout = _model_config(module)
    head_dim = layout.head_dim
    if (pa_score_metric or pa_lambda_metric) and layout.is_gqa:
        raise ValueError(
            "PA score/lambda metrics are not validated for grouped-query attention; "
            "disable them for Qwen3 PA-Muon runs."
        )
    ordered_named, aliases = _named_parameters_with_aliases(module)
    trainable_named = [(name, p) for name, p in ordered_named if p.requires_grad]
    trainable_ids = {id(parameter) for _, parameter in trainable_named}

    q_ids: set[int] = set()
    k_ids: set[int] = set()
    hidden_matrix_ids: set[int] = set()
    norm_parameter_ids: set[int] = set()

    for module_name, submodule in module.named_modules():
        if _is_norm_module(submodule):
            norm_parameter_ids.update(
                id(parameter)
                for parameter in submodule.parameters(recurse=False)
                if parameter.requires_grad
            )

        if _is_attention_module(module_name, submodule):
            q_weight = _direct_projection_weight(submodule, "q_proj")
            k_weight = _direct_projection_weight(submodule, "k_proj")
            fused_members = _fused_qkv_members(submodule)
            if q_weight is None or k_weight is None:
                if fused_members:
                    raise ValueError(
                        f"PA-Muon does not support fused QKV in attention module {module_name!r}; "
                        f"found {fused_members}. Independent q_proj.weight and k_proj.weight are required."
                    )
                if q_weight is not None or k_weight is not None:
                    raise ValueError(
                        f"PA-Muon found only one independent Q/K projection in {module_name!r}; "
                        "both q_proj.weight and k_proj.weight are required"
                    )
                continue

            for kind, parameter in (("q", q_weight), ("k", k_weight)):
                if not parameter.requires_grad:
                    continue
                expected_heads = layout.heads_for(kind)
                expected_rows = expected_heads * head_dim
                if parameter.ndim != 2 or parameter.shape[0] != expected_rows:
                    raise ValueError(
                        f"PA-Muon cannot apply the existing PA layout to {module_name}.{kind}_proj.weight: "
                        f"expected 2D shape [{expected_rows}, in_features], got {tuple(parameter.shape)}. "
                        f"Resolved {expected_heads} {kind.upper()} heads with head_dim={head_dim}."
                    )
                (q_ids if kind == "q" else k_ids).add(id(parameter))

        name_parts = module_name.split(".")
        leaf = name_parts[-1]
        parent_leaf = name_parts[-2] if len(name_parts) >= 2 else ""
        is_hidden_projection = (
            leaf in {"v_proj", "o_proj"} and parent_leaf == "self_attn"
        ) or (
            leaf in {"gate_proj", "up_proj", "down_proj"} and parent_leaf == "mlp"
        )
        if is_hidden_projection:
            weight = getattr(submodule, "weight", None)
            if isinstance(weight, nn.Parameter) and weight.requires_grad:
                if weight.ndim != 2:
                    raise ValueError(
                        f"Muon hidden projection {module_name}.weight must be 2D, got {tuple(weight.shape)}"
                    )
                hidden_matrix_ids.add(id(weight))

    # Exact suffixes are a cross-check, not the primary classifier.  A standard
    # Llama Q/K name that module-identity discovery missed must never silently
    # become ordinary Muon or AdamW.
    for name, parameter in trainable_named:
        is_named_q = name.endswith(".self_attn.q_proj.weight")
        is_named_k = name.endswith(".self_attn.k_proj.weight")
        is_split_q = name.endswith(".self_attn.q_proj_weight")
        is_split_k = name.endswith(".self_attn.k_proj_weight")
        if is_split_q or is_split_k:
            raise ValueError(
                f"PA-Muon does not support split/3D Q/K parameter {name!r}; only "
                "independent 2D q_proj.weight and k_proj.weight layouts are supported"
            )
        if is_named_q and id(parameter) not in q_ids:
            raise ValueError(f"Failed to identify Llama Q parameter by module identity: {name}")
        if is_named_k and id(parameter) not in k_ids:
            raise ValueError(f"Failed to identify Llama K parameter by module identity: {name}")
        lowered_parts = {part.lower() for part in name.split(".")}
        is_attention_path = "self_attn" in lowered_parts or "attention" in lowered_parts
        if is_attention_path and lowered_parts.intersection(_FUSED_QKV_NAMES):
            raise ValueError(
                f"PA-Muon does not support fused QKV parameter {name!r}; "
                "Q and K must be independent matrices"
            )

    qk_ids = q_ids | k_ids
    required_qk = {
        "qk": {"q", "k"},
        "q": {"q"},
        "k": {"k"},
        "none": set(),
    }[pa_apply_to]
    missing_qk = []
    if "q" in required_qk and not q_ids:
        missing_qk.append("q")
    if "k" in required_qk and not k_ids:
        missing_qk.append("k")
    if missing_qk:
        raise ValueError(
            "PA-Muon did not find the compatible trainable projection(s) selected "
            f"by pa_apply_to={pa_apply_to!r}: {missing_qk}."
        )
    hidden_matrix_ids.difference_update(qk_ids)
    unknown_ids = (qk_ids | hidden_matrix_ids) - trainable_ids
    if unknown_ids:
        raise AssertionError("PA-Muon classifier selected parameters outside the trainable parameter set")

    tangent_high, tangent_low = resolve_tangent_multiplier_endpoints(
        pa_frequency_objective,
        pa_frequency_strength,
        pa_tangent_multiplier_high,
        pa_tangent_multiplier_low,
    )
    position_offsets = tuple(position_offsets)
    if position_weights is None:
        position_weights = (1.0,) * len(position_offsets)

    pa_common = {
        "head_dim": head_dim,
        "rope_base": rope_base,
        "rope_pairing": rope_pairing,
        "pa_apply_to": pa_apply_to,
        "pa_muon_decay_order": pa_muon_decay_order,
        "lambda_map": lambda_map,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "lambda_permutation": lambda_permutation,
        "lambda_permutation_seed": lambda_permutation_seed,
        "position_kappa": position_kappa,
        "position_offsets": tuple(position_offsets),
        "position_weights": tuple(position_weights),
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
        "tangent_multiplier_high": tangent_high,
        "tangent_multiplier_low": tangent_low,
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

    buckets: dict[tuple[str, str | None, bool], list[tuple[str, nn.Parameter]]] = defaultdict(list)
    assigned: set[int] = set()
    for canonical_name, parameter in trainable_named:
        parameter_id = id(parameter)
        if parameter_id in assigned:
            raise AssertionError(f"Duplicate PA-Muon parameter assignment: {canonical_name}")
        assigned.add(parameter_id)

        if parameter_id in q_ids:
            optimizer_kind, qk_kind = "pa_muon_qk", "q"
        elif parameter_id in k_ids:
            optimizer_kind, qk_kind = "pa_muon_qk", "k"
        elif parameter_id in hidden_matrix_ids:
            optimizer_kind, qk_kind = "muon_matrix", None
        else:
            optimizer_kind, qk_kind = "adamw_fallback", None

        parameter_aliases = aliases.get(parameter_id, [canonical_name])
        is_bias = any(name.endswith(".bias") or name == "bias" for name in parameter_aliases)
        # Keep the historical primary/auxiliary bucket boundary so checkpoints
        # retain a stable param-group count and ordering. Both buckets now use
        # the same configured weight decay; the split is structural only.
        auxiliary_bucket = parameter.ndim < 2 or is_bias or parameter_id in norm_parameter_ids
        buckets[(optimizer_kind, qk_kind, not auxiliary_bucket)].append(
            (canonical_name, parameter)
        )

    if assigned != trainable_ids:
        missing = [name for name, parameter in trainable_named if id(parameter) not in assigned]
        raise AssertionError(f"PA-Muon parameter partition is incomplete; missing={missing}")
    if len(assigned) != len(trainable_named):
        raise AssertionError("PA-Muon parameter partition contains duplicated Parameter objects")

    groups: list[dict[str, Any]] = []
    for optimizer_kind, lr in (
        ("pa_muon_qk", qk_lr),
        ("muon_matrix", matrix_lr),
        ("adamw_fallback", nonmatrix_lr),
    ):
        qk_kinds: Iterable[str | None] = ("q", "k") if optimizer_kind == "pa_muon_qk" else (None,)
        for qk_kind in qk_kinds:
            for primary_bucket in (True, False):
                entries = buckets.get((optimizer_kind, qk_kind, primary_bucket), [])
                if not entries:
                    continue
                suffix_parts = []
                if qk_kind is not None:
                    suffix_parts.append(qk_kind)
                suffix_parts.append("decay" if primary_bucket else "decay_aux")
                group_name = "_".join((optimizer_kind, *suffix_parts))
                groups.append(
                    _make_group(
                        params=[parameter for _, parameter in entries],
                        names=[name for name, _ in entries],
                        optimizer_kind=optimizer_kind,
                        group_name=group_name,
                        lr=lr,
                        weight_decay=weight_decay,
                        position_aware=optimizer_kind == "pa_muon_qk",
                        pa_common=(
                            {
                                **pa_common,
                                "num_heads": layout.heads_for(qk_kind),
                            }
                            if qk_kind is not None
                            else pa_common
                        ),
                        rope_qk_kind=qk_kind,
                    )
                )

    group_parameter_ids = [id(parameter) for group in groups for parameter in group["params"]]
    if len(group_parameter_ids) != len(set(group_parameter_ids)):
        raise AssertionError("A Parameter appears in more than one PA-Muon param group")
    if set(group_parameter_ids) != trainable_ids:
        raise AssertionError("PA-Muon param-group union differs from all trainable parameters")
    return groups


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _spectral_norm_estimate(matrix: torch.Tensor, iterations: int = 2) -> float:
    """Cheap deterministic power-iteration estimate used only for diagnostics."""

    work = matrix.detach().float()
    # Starting from the largest-norm column guarantees a nonzero initial image
    # for every nonzero matrix.  An all-ones vector can be exactly orthogonal to
    # the dominant singular subspace and incorrectly report zero.
    column_index = work.square().sum(dim=0).argmax()
    vector = torch.zeros(work.shape[1], device=work.device, dtype=work.dtype)
    vector.scatter_(0, column_index.reshape(1), 1.0)
    for _ in range(max(1, iterations)):
        left = work @ vector
        left.div_(torch.linalg.vector_norm(left).clamp_min(torch.finfo(work.dtype).tiny))
        vector = work.transpose(0, 1) @ left
        vector.div_(torch.linalg.vector_norm(vector).clamp_min(torch.finfo(work.dtype).tiny))
    return float(torch.linalg.vector_norm(work @ vector).item())


def _tensor_numerical_summary(tensor: torch.Tensor) -> dict[str, Any]:
    """Return compact scalar diagnostics without copying a full tensor."""

    value = tensor.detach()
    summary: dict[str, Any] = {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "numel": int(value.numel()),
    }
    if value.numel() == 0:
        summary.update(
            {
                "finite": True,
                "nan_count": 0,
                "posinf_count": 0,
                "neginf_count": 0,
                "finite_min": None,
                "finite_max": None,
                "finite_abs_max": None,
                "finite_l2_norm": None,
                "first_bad_flat_index": None,
                "first_bad_index": None,
            }
        )
        return summary

    finite_mask = torch.isfinite(value)
    nan_mask = torch.isnan(value)
    posinf_mask = torch.isposinf(value)
    neginf_mask = torch.isneginf(value)
    finite_count = int(finite_mask.sum().item())
    summary.update(
        {
            "finite": finite_count == value.numel(),
            "nan_count": int(nan_mask.sum().item()),
            "posinf_count": int(posinf_mask.sum().item()),
            "neginf_count": int(neginf_mask.sum().item()),
        }
    )
    if finite_count:
        finite_values = value[finite_mask].double()
        summary.update(
            {
                "finite_min": float(finite_values.min().item()),
                "finite_max": float(finite_values.max().item()),
                "finite_abs_max": float(finite_values.abs().max().item()),
                "finite_l2_norm": float(
                    torch.linalg.vector_norm(finite_values).item()
                ),
            }
        )
    else:
        summary.update(
            {
                "finite_min": None,
                "finite_max": None,
                "finite_abs_max": None,
                "finite_l2_norm": None,
            }
        )
    if finite_count == value.numel():
        summary["first_bad_flat_index"] = None
        summary["first_bad_index"] = None
    else:
        first_bad = torch.nonzero(~finite_mask.reshape(-1), as_tuple=False)[0, 0]
        flat_index = int(first_bad.item())
        summary["first_bad_flat_index"] = flat_index
        coordinate = []
        remainder = flat_index
        for size in reversed(value.shape):
            remainder, offset = divmod(remainder, int(size))
            coordinate.append(offset)
        summary["first_bad_index"] = list(reversed(coordinate))
    return summary


def _direction_comparison(
    reference: torch.Tensor,
    candidate: torch.Tensor,
) -> dict[str, Any]:
    # Float64 keeps a finite-but-near-float32-limit direction from overflowing
    # the diagnostic norm/dot products that are meant to describe it.
    reference_f = reference.detach().double().reshape(-1)
    candidate_f = candidate.detach().double().reshape(-1)
    delta = candidate_f - reference_f
    tiny = torch.finfo(torch.float64).tiny
    denominator = (
        torch.linalg.vector_norm(reference_f)
        * torch.linalg.vector_norm(candidate_f)
    ).clamp_min(tiny)
    max_abs_delta = float(delta.abs().max().item())
    relative_fro_delta = float(
        (
            torch.linalg.vector_norm(delta)
            / torch.linalg.vector_norm(reference_f).clamp_min(tiny)
        ).item()
    )
    cosine = float(torch.dot(reference_f, candidate_f).div(denominator).item())
    return {
        "bitwise_equal_after_output_cast": bool(torch.equal(reference, candidate)),
        "max_abs_delta": max_abs_delta if math.isfinite(max_abs_delta) else None,
        "relative_fro_delta": (
            relative_fro_delta if math.isfinite(relative_fro_delta) else None
        ),
        "cosine": cosine if math.isfinite(cosine) else None,
    }


def _trace_newton_schulz(
    matrix: torch.Tensor,
    *,
    steps: int,
    coefficients: tuple[float, float, float],
    eps: float,
    compute_dtype: str | torch.dtype,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Replay Newton--Schulz with per-operation summaries after a failure."""

    compute_dtype_name, resolved_compute_dtype = _resolve_ns_compute_dtype(
        compute_dtype
    )
    work = matrix.detach().to(dtype=resolved_compute_dtype)
    transposed = work.shape[0] > work.shape[1]
    if transposed:
        work = work.transpose(0, 1)
    native_norm = work.norm()
    denominator = native_norm.clamp_min(float(eps))
    float32_norm = torch.linalg.vector_norm(work.float())
    trace: dict[str, Any] = {
        "compute_dtype": compute_dtype_name,
        "transposed": transposed,
        "input": _tensor_numerical_summary(work),
        "native_norm": _tensor_numerical_summary(native_norm),
        "float32_reference_norm": _tensor_numerical_summary(float32_norm),
        "denominator": _tensor_numerical_summary(denominator),
        "iterations": [],
    }
    work = work / denominator
    trace["normalized_work"] = _tensor_numerical_summary(work)
    a, b, c = (float(value) for value in coefficients)
    for iteration in range(1, steps + 1):
        gram = work @ work.transpose(0, 1)
        gram_sq = gram @ gram
        polynomial = b * gram + c * gram_sq
        next_work = a * work + polynomial @ work
        trace["iterations"].append(
            {
                "iteration": iteration,
                "gram": _tensor_numerical_summary(gram),
                "gram_sq": _tensor_numerical_summary(gram_sq),
                "polynomial": _tensor_numerical_summary(polynomial),
                "work": _tensor_numerical_summary(next_work),
            }
        )
        work = next_work
    if transposed:
        work = work.transpose(0, 1)
    output = work.to(dtype=output_dtype)
    trace["output_before_cast"] = _tensor_numerical_summary(work)
    trace["output_after_cast"] = _tensor_numerical_summary(output)
    ordered_summaries: list[tuple[str, dict[str, Any]]] = [
        ("input", trace["input"]),
        ("native_norm", trace["native_norm"]),
        ("denominator", trace["denominator"]),
        ("normalized_work", trace["normalized_work"]),
    ]
    for iteration_trace in trace["iterations"]:
        iteration = int(iteration_trace["iteration"])
        for operation in ("gram", "gram_sq", "polynomial", "work"):
            ordered_summaries.append(
                (
                    f"iteration_{iteration}.{operation}",
                    iteration_trace[operation],
                )
            )
    ordered_summaries.extend(
        [
            ("output_before_cast", trace["output_before_cast"]),
            ("output_after_cast", trace["output_after_cast"]),
        ]
    )
    trace["earliest_observed_nonfinite_stage"] = next(
        (name for name, summary in ordered_summaries if not summary["finite"]),
        None,
    )
    return output, trace


class PAMuon(PositionAwareAdam):
    """Unified PA-Muon/Muon/AdamW optimizer selected by param-group metadata."""

    CHECKPOINT_VERSION = 4
    COMPATIBLE_CHECKPOINT_VERSIONS = (1, 2, 3, 4)

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_coefficients: tuple[float, float, float] = NS_COEFFICIENTS,
        adjust_lr_fn: str = "match_rms_adamw",
        muon_eps: float = 1e-7,
        decay_order: str = "pa_then_decay",
        **pa_kwargs,
    ) -> None:
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Muon momentum must satisfy 0 <= value < 1, got {momentum}")
        if not 1 <= ns_steps < 100:
            raise ValueError(f"Muon ns_steps must satisfy 1 <= value < 100, got {ns_steps}")
        if adjust_lr_fn not in _ADJUST_LR_FNS:
            raise ValueError(
                f"Unknown Muon adjust_lr_fn={adjust_lr_fn!r}; expected one of "
                f"{sorted(_ADJUST_LR_FNS)}"
            )
        if muon_eps <= 0.0 or not math.isfinite(float(muon_eps)):
            raise ValueError(f"Muon eps must be finite and > 0, got {muon_eps}")
        if decay_order not in {"pa_then_decay", "decay_then_pa"}:
            raise ValueError(
                "PA-Muon decay_order must be 'pa_then_decay' or 'decay_then_pa'."
            )

        ns_compute_dtype_name, _ = _resolve_ns_compute_dtype(
            os.environ.get("PA_MUON_NS_COMPUTE_DTYPE", "bfloat16")
        )
        numerical_diagnostics_value = os.environ.get(
            "PA_MUON_NUMERICAL_DIAGNOSTICS", "0"
        ).strip().lower()
        if numerical_diagnostics_value not in {
            "0",
            "1",
            "false",
            "true",
            "no",
            "yes",
            "off",
            "on",
        }:
            raise ValueError(
                "PA_MUON_NUMERICAL_DIAGNOSTICS must be a boolean-like value, "
                f"got {numerical_diagnostics_value!r}."
            )
        self.ns_compute_dtype_name = ns_compute_dtype_name
        self.numerical_diagnostics = numerical_diagnostics_value in {
            "1",
            "true",
            "yes",
            "on",
        }

        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=adamw_eps,
            weight_decay=weight_decay,
            decoupled_weight_decay=True,
            **pa_kwargs,
        )

        qk_decay_orders: set[str] = set()
        for group in self.param_groups:
            kind = group.get("optimizer_kind")
            if kind not in _OPTIMIZER_KINDS:
                raise ValueError(
                    f"Every PA-Muon param group needs optimizer_kind in {sorted(_OPTIMIZER_KINDS)}, "
                    f"got {kind!r}"
                )
            group.setdefault("group_name", kind)
            group.setdefault("base_lr", float(group["lr"]))
            group.setdefault("initial_lr", float(group["base_lr"]))
            group["optimizer_name"] = "pa_muon"
            group["state_schema_version"] = self.CHECKPOINT_VERSION
            if kind in {"pa_muon_qk", "muon_matrix"}:
                group.setdefault("momentum", momentum)
                group.setdefault("nesterov", nesterov)
                group.setdefault("ns_steps", ns_steps)
                group.setdefault("ns_coefficients", tuple(ns_coefficients))
                group.setdefault("adjust_lr_fn", adjust_lr_fn)
                group.setdefault("muon_eps", muon_eps)
                group["ns_compute_dtype"] = self.ns_compute_dtype_name
            if kind == "pa_muon_qk":
                group.setdefault("pa_muon_decay_order", decay_order)
                if group["pa_muon_decay_order"] not in {
                    "pa_then_decay",
                    "decay_then_pa",
                }:
                    raise ValueError(
                        "PA-Muon Q/K groups require pa_muon_decay_order to be "
                        "'pa_then_decay' or 'decay_then_pa'."
                    )
                qk_decay_orders.add(group["pa_muon_decay_order"])
            if kind == "pa_muon_qk" and not group.get("position_aware", False):
                raise ValueError("optimizer_kind='pa_muon_qk' requires position_aware=True")
            if kind == "muon_matrix" and any(parameter.ndim != 2 for parameter in group["params"]):
                raise ValueError("optimizer_kind='muon_matrix' accepts only 2D parameters")
        if len(qk_decay_orders) > 1:
            raise ValueError(
                "PA-Muon Q/K groups disagree on pa_muon_decay_order: "
                f"{sorted(qk_decay_orders)}."
            )
        if self.numerical_diagnostics:
            print(
                "PA_MUON_DIAGNOSTIC_CONFIG "
                f"ns_compute_dtype={self.ns_compute_dtype_name} enabled=1",
                flush=True,
            )

        self._muon_stats_parts: list[dict[str, Any]] = []
        self._muon_latest_stats: dict[str, float] = {}
        # Apply this cap independently to Q, K, and ordinary Muon matrices so
        # a deep model's first Q group cannot consume every diagnostic sample.
        self.muon_diagnostic_max_matrices_per_kind = 2

    def distributed_state_dict_is_sharded(self) -> bool:
        """Whether matrix momentum is owned by one rank instead of replicated."""

        _, world_size = _distributed_rank_world()
        return world_size > 1

    @staticmethod
    def _owns_matrix_parameter(parameter_index: int, rank: int, world_size: int) -> bool:
        return world_size == 1 or parameter_index % world_size == rank

    def _drop_unowned_matrix_state(self) -> None:
        """Discard stale/full matrix states after loading into a sharded run."""

        rank, world_size = _distributed_rank_world()
        if world_size == 1:
            return
        for group in self.param_groups:
            if group.get("optimizer_kind") not in {"pa_muon_qk", "muon_matrix"}:
                continue
            for parameter_index, parameter in enumerate(group["params"]):
                if not self._owns_matrix_parameter(parameter_index, rank, world_size):
                    self.state.pop(parameter, None)

    @staticmethod
    def _synchronize_parameter_chunks(params: list[torch.Tensor]) -> None:
        """Gather equal-shaped matrices directly into their parameter buffers.

        Parameters are grouped by shape without changing their param-group
        indices, which still determine momentum ownership. Missing owner slots
        use temporary buffers. Noncontiguous parameters use a packed fallback
        because collectives require contiguous input and output tensors.
        """

        rank, world_size = _distributed_rank_world()
        if world_size == 1 or not params:
            return
        shape_buckets: dict[
            tuple[torch.device, torch.dtype, tuple[int, ...]],
            list[list[torch.Tensor]],
        ] = {}
        for parameter_index, parameter in enumerate(params):
            key = (parameter.device, parameter.dtype, tuple(parameter.shape))
            if key not in shape_buckets:
                shape_buckets[key] = [[] for _ in range(world_size)]
            shape_buckets[key][parameter_index % world_size].append(parameter)

        for (device, dtype, shape), owner_queues in shape_buckets.items():
            rounds = max(len(queue) for queue in owner_queues)
            for round_index in range(rounds):
                outputs = [
                    queue[round_index].detach()
                    if round_index < len(queue)
                    else torch.empty(shape, device=device, dtype=dtype)
                    for queue in owner_queues
                ]
                if all(tensor.is_contiguous() for tensor in outputs):
                    dist.all_gather(outputs, outputs[rank])
                else:
                    # Only unusual strided parameters need a copy path.
                    send = outputs[rank].contiguous()
                    gathered = [torch.empty_like(send) for _ in range(world_size)]
                    dist.all_gather(gathered, send)
                    for parameter, value in zip(outputs, gathered):
                        parameter.copy_(value)

    def state_dict(self) -> dict[str, Any]:
        state_dict = super().state_dict()
        state_dict["optimizer_name"] = "pa_muon"
        state_dict["pa_muon_format_version"] = self.CHECKPOINT_VERSION
        rank, world_size = _distributed_rank_world()
        state_dict["distributed_state_layout"] = {
            "format": _DISTRIBUTED_STATE_FORMAT,
            "sharded": world_size > 1,
            "rank": rank,
            "world_size": world_size,
            "owner_rule": _DISTRIBUTED_OWNER_RULE,
        }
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
        optimizer_name = state_dict.get("optimizer_name")
        version = state_dict.get("pa_muon_format_version")
        if isinstance(version, str) and version.isdigit():
            version = int(version)
        checkpoint_groups = state_dict.get("param_groups", [])
        distributed_layout = state_dict.get("distributed_state_layout")
        if distributed_layout is not None:
            if not isinstance(distributed_layout, dict):
                raise ValueError("Invalid PA-Muon distributed_state_layout metadata")
            if distributed_layout.get("format") != _DISTRIBUTED_STATE_FORMAT:
                raise ValueError(
                    "Unsupported PA-Muon distributed state format: "
                    f"{distributed_layout.get('format')!r}"
                )
            if distributed_layout.get("owner_rule") != _DISTRIBUTED_OWNER_RULE:
                raise ValueError(
                    "Unsupported PA-Muon distributed owner rule: "
                    f"{distributed_layout.get('owner_rule')!r}"
                )
            if distributed_layout.get("sharded", False):
                rank, world_size = _distributed_rank_world()
                if int(distributed_layout.get("world_size", -1)) != world_size:
                    raise ValueError(
                        "PA-Muon rank-sharded optimizer state requires the same "
                        "world size on resume: checkpoint="
                        f"{distributed_layout.get('world_size')}, current={world_size}"
                    )
                if int(distributed_layout.get("rank", -1)) != rank:
                    raise ValueError(
                        "PA-Muon optimizer shard belongs to a different rank: "
                        f"checkpoint={distributed_layout.get('rank')}, current={rank}"
                    )
        group_markers_valid = bool(checkpoint_groups) and all(
            group.get("optimizer_name") == "pa_muon" for group in checkpoint_groups
        )
        if (
            optimizer_name != "pa_muon"
            or version not in self.COMPATIBLE_CHECKPOINT_VERSIONS
            or not group_markers_valid
        ):
            raise ValueError(
                "This optimizer can only load a PA-Muon optimizer state "
                f"(supported format versions: {self.COMPATIBLE_CHECKPOINT_VERSIONS}). "
                "A PA-Adam/AdamW/Muon checkpoint cannot be reinterpreted as PA-Muon. "
                "Use --resume_model_only to load model weights and initialize fresh PA-Muon state."
            )

        # Version 2 records whether Q and/or K bypass the PA transform. Version
        # 3 records the decay/PA composition order; version 4 adds deterministic
        # rank-sharded matrix-momentum ownership. Older checkpoints migrate
        # to the historical qk + pa_then_decay behavior. Transitional states
        # that already contain the fields are honored, but all Q/K group
        # metadata must be internally consistent.
        migrated_state_dict = dict(state_dict)
        migrated_groups = []
        apply_targets: set[str] = set()
        decay_orders: set[str] = set()
        for checkpoint_group in checkpoint_groups:
            group = dict(checkpoint_group)
            if group.get("optimizer_kind") == "pa_muon_qk":
                qk_kind = group.get("rope_qk_kind")
                if qk_kind not in {"q", "k"}:
                    raise ValueError(
                        "Restored PA-Muon Q/K group has invalid rope_qk_kind="
                        f"{qk_kind!r}."
                    )
                if version >= 2 and "pa_apply_to" not in group:
                    raise ValueError(
                        f"PA-Muon v{version} Q/K group is missing pa_apply_to metadata."
                    )
                apply_to = group.get("pa_apply_to", "qk")
                if apply_to not in {"qk", "q", "k", "none"}:
                    raise ValueError(
                        f"Restored PA-Muon group has invalid pa_apply_to={apply_to!r}."
                    )
                expected_enabled = apply_to == "qk" or apply_to == qk_kind
                if (
                    version >= 2
                    and "pa_transform_enabled" not in group
                ):
                    raise ValueError(
                        f"PA-Muon v{version} Q/K group is missing "
                        "pa_transform_enabled metadata."
                    )
                transform_enabled = group.get(
                    "pa_transform_enabled", expected_enabled
                )
                if not isinstance(transform_enabled, bool) or transform_enabled != expected_enabled:
                    raise ValueError(
                        "Inconsistent PA-Muon target metadata: "
                        f"apply_to={apply_to!r}, qk_kind={qk_kind!r}, "
                        f"pa_transform_enabled={transform_enabled!r}."
                    )
                group["pa_apply_to"] = apply_to
                group["pa_transform_enabled"] = transform_enabled
                apply_targets.add(apply_to)
                if version >= 3 and "pa_muon_decay_order" not in group:
                    raise ValueError(
                        f"PA-Muon v{version} Q/K group is missing "
                        "pa_muon_decay_order metadata."
                    )
                decay_order = group.get("pa_muon_decay_order", "pa_then_decay")
                if decay_order not in {"pa_then_decay", "decay_then_pa"}:
                    raise ValueError(
                        "Restored PA-Muon Q/K group has invalid "
                        f"pa_muon_decay_order={decay_order!r}."
                    )
                group["pa_muon_decay_order"] = decay_order
                decay_orders.add(decay_order)
            group["state_schema_version"] = self.CHECKPOINT_VERSION
            migrated_groups.append(group)
        if len(apply_targets) > 1:
            raise ValueError(
                "Restored PA-Muon Q/K groups disagree on pa_apply_to: "
                f"{sorted(apply_targets)}."
            )
        if len(decay_orders) > 1:
            raise ValueError(
                "Restored PA-Muon Q/K groups disagree on pa_muon_decay_order: "
                f"{sorted(decay_orders)}."
            )
        migrated_state_dict["param_groups"] = migrated_groups
        migrated_state_dict["pa_muon_format_version"] = self.CHECKPOINT_VERSION
        state_dict = migrated_state_dict
        if score_metric_state is not None:
            metric_keys = set(score_metric_state)
            if metric_keys not in ({"a_q", "a_k"}, {"a_q", "a_k", "s_q", "s_k"}) or not all(
                isinstance(score_metric_state[key], torch.Tensor) for key in metric_keys
            ):
                raise ValueError(
                    "Invalid PA-Muon score-metric checkpoint state; expected a_q/a_k "
                    "and optional s_q/s_k tensor pairs"
                )
            metric_tensors = [score_metric_state[key] for key in sorted(metric_keys)]
            if any(tensor.ndim != 1 or tensor.numel() == 0 for tensor in metric_tensors):
                raise ValueError(
                    "PA-Muon score-metric checkpoint tensors must be nonempty 1D vectors"
                )
            if len({tensor.numel() for tensor in metric_tensors}) != 1:
                raise ValueError(
                    "PA-Muon score-metric checkpoint tensors must have matching shapes"
                )
            if any(not torch.isfinite(tensor).all() for tensor in metric_tensors):
                raise ValueError("PA-Muon score-metric checkpoint contains NaN or Inf")
            if any((score_metric_state[key] <= 0).any() for key in ("a_q", "a_k")):
                raise ValueError("PA-Muon score-metric a_q/a_k values must be positive")
            if "s_q" in score_metric_state and any(
                (score_metric_state[key] < 0).any() for key in ("s_q", "s_k")
            ):
                raise ValueError("PA-Muon score-metric s_q/s_k values must be nonnegative")

        # Validate auxiliary PA-Muon state before mutating the optimizer.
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

        requested_ns_compute_dtype = self.ns_compute_dtype_name
        restored_ns_compute_dtypes: set[str] = set()
        for group in self.param_groups:
            kind = group.get("optimizer_kind")
            if kind not in _OPTIMIZER_KINDS:
                raise ValueError(f"Restored PA-Muon group has invalid optimizer_kind={kind!r}")
            group.setdefault("base_lr", float(group.get("initial_lr", group["lr"])))
            group.setdefault("group_name", kind)
            if kind in {"pa_muon_qk", "muon_matrix"}:
                ns_compute_dtype_name, _ = _resolve_ns_compute_dtype(
                    group.get("ns_compute_dtype", "bfloat16")
                )
                group["ns_compute_dtype"] = ns_compute_dtype_name
                restored_ns_compute_dtypes.add(ns_compute_dtype_name)
            for parameter in group["params"]:
                state = self.state.get(parameter, {})
                if kind in {"pa_muon_qk", "muon_matrix"}:
                    forbidden = {"exp_avg", "exp_avg_sq"}.intersection(state)
                    if forbidden:
                        raise ValueError(
                            f"Restored {kind} state contains AdamW fields {sorted(forbidden)}; "
                            "refusing incompatible optimizer state"
                        )
                elif "momentum_buffer" in state:
                    raise ValueError(
                        "Restored AdamW fallback state contains a Muon momentum_buffer; "
                        "refusing incompatible optimizer state"
                    )
        if len(restored_ns_compute_dtypes) > 1:
            raise ValueError(
                "Restored PA-Muon matrix groups have inconsistent Newton--Schulz "
                f"compute dtypes: {sorted(restored_ns_compute_dtypes)}"
            )
        restored_ns_compute_dtype = next(
            iter(restored_ns_compute_dtypes), "bfloat16"
        )
        self.ns_compute_dtype_name = restored_ns_compute_dtype
        self._drop_unowned_matrix_state()
        if (
            restored_ns_compute_dtype != requested_ns_compute_dtype
            and (
                not torch.distributed.is_available()
                or not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            )
        ):
            print(
                "PA_MUON_NS_COMPUTE_DTYPE_RESTORED "
                f"requested={requested_ns_compute_dtype} "
                f"checkpoint={restored_ns_compute_dtype}",
                flush=True,
            )

    def _append_muon_diagnostics(
        self,
        *,
        group: dict[str, Any],
        raw_update: torch.Tensor,
        ns_stats: dict[str, float],
        pa_update: torch.Tensor | None,
    ) -> None:
        if not self.pa_log_stats:
            return
        bucket = (
            group["optimizer_kind"],
            group.get("rope_qk_kind") if group["optimizer_kind"] == "pa_muon_qk" else None,
        )
        diagnostic_count = sum(
            1
            for part in self._muon_stats_parts
            if part.get("diagnostic_bucket") == bucket
        )
        if diagnostic_count >= int(self.muon_diagnostic_max_matrices_per_kind):
            return

        raw = raw_update.detach().float()
        raw_fro = torch.linalg.vector_norm(raw)
        stats_part: dict[str, Any] = {
            "has_matrix_stats": True,
            "diagnostic_bucket": bucket,
            "optimizer_kind": group["optimizer_kind"],
            "qk_kind": group.get("rope_qk_kind"),
            "update_rms": float(raw.square().mean().sqrt().item()),
            "update_fro_norm": float(raw_fro.item()),
            "update_spectral_estimate": _spectral_norm_estimate(raw),
            **ns_stats,
        }
        if pa_update is not None:
            pa = pa_update.detach().float()
            pa_fro = torch.linalg.vector_norm(pa)
            tiny = torch.finfo(torch.float32).tiny
            dot = torch.dot(pa.flatten(), raw.flatten())
            delta = torch.linalg.vector_norm(pa - raw)
            stats_part.update(
                {
                    "pa_to_raw_norm_ratio": float((pa_fro / raw_fro.clamp_min(tiny)).item()),
                    "pa_raw_cosine": float(
                        (dot / (pa_fro * raw_fro).clamp_min(tiny)).item()
                    ),
                    "update_delta_relative_norm": float(
                        (delta / raw_fro.clamp_min(tiny)).item()
                    ),
                }
            )
        self._muon_stats_parts.append(stats_part)

    def _merge_muon_stats(self) -> dict[str, float]:
        parts = [part for part in self._muon_stats_parts if part.get("has_matrix_stats")]
        if not parts:
            return {}
        stats: dict[str, float] = {
            "pa_muon/ns/input_fro_norm_mean": _mean([part["input_fro_norm"] for part in parts]),
            "pa_muon/ns/output_fro_norm_mean": _mean([part["output_fro_norm"] for part in parts]),
            "pa_muon/ns/nonfinite_count": sum(part.get("nonfinite_count", 0.0) for part in parts),
        }
        orthogonality = [part["orthogonality_defect"] for part in parts if "orthogonality_defect" in part]
        if orthogonality:
            stats["pa_muon/ns/orthogonality_defect_mean"] = _mean(orthogonality)

        matrix_parts = [part for part in parts if part["optimizer_kind"] == "muon_matrix"]
        if matrix_parts:
            stats.update(
                {
                    "pa_muon/matrix/update_rms": _mean([part["update_rms"] for part in matrix_parts]),
                    "pa_muon/matrix/update_fro_norm": _mean(
                        [part["update_fro_norm"] for part in matrix_parts]
                    ),
                    "pa_muon/matrix/update_spectral_estimate": _mean(
                        [part["update_spectral_estimate"] for part in matrix_parts]
                    ),
                }
            )

        qk_parts = [part for part in parts if part["optimizer_kind"] == "pa_muon_qk"]
        if qk_parts:
            ratios = [part["pa_to_raw_norm_ratio"] for part in qk_parts]
            stats.update(
                {
                    "pa_muon/qk/raw_update_rms": _mean([part["update_rms"] for part in qk_parts]),
                    "pa_muon/qk/raw_update_fro_norm": _mean(
                        [part["update_fro_norm"] for part in qk_parts]
                    ),
                    "pa_muon/qk/raw_update_spectral_estimate": _mean(
                        [part["update_spectral_estimate"] for part in qk_parts]
                    ),
                    "pa_muon/qk/pa_to_raw_norm_ratio_mean": _mean(ratios),
                    "pa_muon/qk/pa_to_raw_norm_ratio_max": max(ratios),
                    "pa_muon/qk/pa_raw_cosine_mean": _mean(
                        [part["pa_raw_cosine"] for part in qk_parts]
                    ),
                    "pa_muon/qk/update_delta_relative_norm": _mean(
                        [part["update_delta_relative_norm"] for part in qk_parts]
                    ),
                }
            )
            for qk_kind in ("q", "k"):
                kind_parts = [part for part in qk_parts if part.get("qk_kind") == qk_kind]
                if kind_parts:
                    stats[f"pa_muon/{qk_kind}/raw_update_rms"] = _mean(
                        [part["update_rms"] for part in kind_parts]
                    )
                    stats[f"pa_muon/{qk_kind}/pa_raw_cosine_mean"] = _mean(
                        [part["pa_raw_cosine"] for part in kind_parts]
                    )

        # Reuse the already sampled PA diagnostics instead of introducing any
        # extra device synchronization or full-matrix copies.  Scale/rotate
        # reports rho/phi, while polar modes report radial/angle steps.
        pa_parts = self._pa_stats_parts
        warmup_values = [
            float(part["pa_warmup_factor"])
            for part in pa_parts
            if "pa_warmup_factor" in part
        ]
        if warmup_values:
            stats["pa_muon/qk/pa_warmup_factor"] = _mean(warmup_values)

        for qk_kind in ("q", "k"):
            kind_parts = [
                part for part in pa_parts if part.get("rope_qk_kind") == qk_kind
            ]
            kind_warmups = [
                float(part["pa_warmup_factor"])
                for part in kind_parts
                if "pa_warmup_factor" in part
            ]
            if kind_warmups:
                stats[f"pa_muon/{qk_kind}/pa_warmup_factor"] = _mean(kind_warmups)

            clip_parts = [part for part in kind_parts if "rho_clip_hits" in part]
            if clip_parts:
                rho_hits = sum(int(part["rho_clip_hits"]) for part in clip_parts)
                rho_count = sum(int(part["rho_count"]) for part in clip_parts)
                phi_hits = sum(int(part["phi_clip_hits"]) for part in clip_parts)
                phi_count = sum(int(part["phi_count"]) for part in clip_parts)
                stats[f"pa_muon/{qk_kind}/rho_clip_fraction"] = rho_hits / max(
                    1, rho_count
                )
                stats[f"pa_muon/{qk_kind}/phi_clip_fraction"] = phi_hits / max(
                    1, phi_count
                )

            radius_samples = [
                part[key].detach().float().mean().item()
                for part in kind_parts
                for key in ("radius_sq", "polar_radius_sq")
                if key in part and part[key].numel() > 0
            ]
            if radius_samples:
                stats[f"pa_muon/{qk_kind}/radius_sq_mean"] = _mean(radius_samples)

            radial_samples = [
                part[key].detach().float().abs().mean().item()
                for part in kind_parts
                for key in ("rho_raw", "polar_radial_step_abs")
                if key in part and part[key].numel() > 0
            ]
            angular_samples = [
                part[key].detach().float().abs().mean().item()
                for part in kind_parts
                for key in ("phi_raw", "polar_angle_step_abs")
                if key in part and part[key].numel() > 0
            ]
            if radial_samples:
                stats[f"pa_muon/{qk_kind}/radial_update_abs_mean"] = _mean(
                    radial_samples
                )
            if angular_samples:
                stats[f"pa_muon/{qk_kind}/angular_update_abs_mean"] = _mean(
                    angular_samples
                )
        return stats

    def get_position_aware_stats(self) -> dict[str, Any]:
        merged = dict(self._pa_latest_stats)
        merged.update(self._muon_latest_stats)
        return merged

    def clear_position_aware_stats(self) -> None:
        super().clear_position_aware_stats()
        self._muon_latest_stats = {}

    def _scale_rotate_failure_stages(
        self,
        *,
        parameter: torch.Tensor,
        raw_update: torch.Tensor,
        lr: float,
        group: dict[str, Any],
    ) -> dict[str, Any]:
        """Recompute scale/rotate intermediates only after a detected failure."""

        if group.get("pa_update_mode", "scale_rotate") != "scale_rotate":
            return {
                "supported": False,
                "reason": "stage diagnostics currently target scale_rotate",
            }

        num_heads = int(group["num_heads"])
        head_dim = int(group["head_dim"])
        data_heads = parameter.detach().float().reshape(num_heads, head_dim, -1)
        direction_heads = raw_update.detach().float().reshape(
            num_heads, head_dim, -1
        )
        if group.get("rope_pairing", "llama") == "llama":
            midpoint = head_dim // 2
            x = data_heads[:, :midpoint, :]
            y = data_heads[:, midpoint:, :]
            gx = direction_heads[:, :midpoint, :]
            gy = direction_heads[:, midpoint:, :]
        else:
            x = data_heads[:, 0::2, :]
            y = data_heads[:, 1::2, :]
            gx = direction_heads[:, 0::2, :]
            gy = direction_heads[:, 1::2, :]

        lambda_sq = self._lambda_sq(
            num_pairs=x.shape[1],
            device=x.device,
            dtype=x.dtype,
            group=group,
        ).view(1, -1, 1)
        radius_sq_unclamped = x.square() + y.square()
        radius_sq = radius_sq_unclamped.clamp_min(float(group["radius_eps"]))
        radial_numerator = x * gx + y * gy
        phase_numerator = y * gx - x * gy
        precondition_scope = group.get("pa_precondition_scope", "angular")
        if precondition_scope == "angular":
            radial_denominator = radius_sq
            phase_denominator = lambda_sq * radius_sq
        elif precondition_scope == "radial":
            radial_denominator = lambda_sq * radius_sq
            phase_denominator = radius_sq
        elif precondition_scope == "both":
            radial_denominator = lambda_sq * radius_sq
            phase_denominator = lambda_sq * radius_sq
        else:
            return {
                "supported": False,
                "reason": f"unknown pa_precondition_scope={precondition_scope!r}",
            }

        radial_step_raw = radial_numerator / radial_denominator
        phase_step_raw = phase_numerator / phase_denominator
        radial_step_before_clip = float(lr) * radial_step_raw
        phase_step_before_clip = float(lr) * phase_step_raw
        radial_step = radial_step_before_clip
        phase_step = phase_step_before_clip
        scale_clip = float(group.get("scale_clip") or 0.0)
        theta_clip = float(group.get("theta_clip") or 0.0)
        if scale_clip > 0.0:
            radial_step = radial_step.clamp(-scale_clip, scale_clip)
        if theta_clip > 0.0:
            phase_step = phase_step.clamp(-theta_clip, theta_clip)
        scale = 1.0 - radial_step
        cos_theta = torch.cos(phase_step)
        sin_theta = torch.sin(phase_step)
        new_x = scale * (x * cos_theta - y * sin_theta)
        new_y = scale * (x * sin_theta + y * cos_theta)
        displacement_x = x - new_x
        displacement_y = y - new_y
        effective_x = displacement_x / float(lr)
        effective_y = displacement_y / float(lr)

        ordered_stages = {
            "parameter_x": x,
            "parameter_y": y,
            "raw_update_x": gx,
            "raw_update_y": gy,
            "lambda_sq": lambda_sq,
            "radius_sq_unclamped": radius_sq_unclamped,
            "radius_sq_clamped": radius_sq,
            "radial_numerator": radial_numerator,
            "phase_numerator": phase_numerator,
            "radial_denominator": radial_denominator,
            "phase_denominator": phase_denominator,
            "radial_step_raw": radial_step_raw,
            "phase_step_raw": phase_step_raw,
            "radial_step_before_clip": radial_step_before_clip,
            "phase_step_before_clip": phase_step_before_clip,
            "radial_step_after_clip": radial_step,
            "phase_step_after_clip": phase_step,
            "scale": scale,
            "cos_theta": cos_theta,
            "sin_theta": sin_theta,
            "retracted_x": new_x,
            "retracted_y": new_y,
            "displacement_x": displacement_x,
            "displacement_y": displacement_y,
            "effective_direction_x": effective_x,
            "effective_direction_y": effective_y,
        }
        summaries = {
            name: _tensor_numerical_summary(tensor)
            for name, tensor in ordered_stages.items()
        }
        earliest_observed_nonfinite_stage = next(
            (
                name
                for name in ordered_stages
                if not summaries[name]["finite"]
            ),
            None,
        )
        return {
            "supported": True,
            # Keep the old key for the standalone Slurm parser while making it
            # explicit that the first observed Inf/NaN is not automatically a
            # proof of the upstream causal mechanism.
            "first_nonfinite_stage": earliest_observed_nonfinite_stage,
            "earliest_observed_nonfinite_stage": (
                earliest_observed_nonfinite_stage
            ),
            "first_nonfinite_index": (
                summaries[earliest_observed_nonfinite_stage].get(
                    "first_bad_index"
                )
                if earliest_observed_nonfinite_stage is not None
                else None
            ),
            "stages": summaries,
        }

    @staticmethod
    def _shadow_pa_variant(
        *,
        parameter: torch.Tensor,
        raw_update: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
        theta_clip: float,
        scale_clip: float,
    ) -> dict[str, Any]:
        variant_group = dict(group)
        variant_group["theta_clip"] = float(theta_clip)
        variant_group["scale_clip"] = float(scale_clip)
        try:
            direction = apply_pa_transform(
                parameter,
                raw_update,
                lr,
                variant_group,
                state,
                stats_engine=None,
            )
        except Exception as exc:  # pragma: no cover - diagnostic-only fallback
            return {
                "raised": f"{type(exc).__name__}:{exc}",
                "direction": None,
            }
        return {
            "raised": None,
            "direction": _tensor_numerical_summary(direction),
        }

    def _build_ns_failure_diagnostic(
        self,
        *,
        parameter_name: str,
        parameter: torch.Tensor,
        grad: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
        exception: BaseException,
    ) -> dict[str, Any]:
        """Trace both NS precisions when the live NS path raises directly."""

        old_momentum_buffer = state["momentum_buffer"]
        momentum = float(group["momentum"])
        candidate_momentum = old_momentum_buffer.lerp(grad, 1.0 - momentum)
        momentum_input = (
            grad.lerp(candidate_momentum, momentum)
            if bool(group["nesterov"])
            else candidate_momentum
        )
        scale = muon_update_scale(
            grad.shape[0], grad.shape[1], group["adjust_lr_fn"]
        )
        traces: dict[str, Any] = {}
        for compute_dtype in ("bfloat16", "float32"):
            try:
                ns_output, trace = _trace_newton_schulz(
                    momentum_input,
                    steps=int(group["ns_steps"]),
                    coefficients=tuple(group["ns_coefficients"]),
                    eps=float(group["muon_eps"]),
                    compute_dtype=compute_dtype,
                    output_dtype=grad.dtype,
                )
                scaled_direction = ns_output.mul(scale)
                trace["muon_update_scale"] = float(scale)
                trace["direction_after_shape_scale"] = (
                    _tensor_numerical_summary(scaled_direction)
                )
                if (
                    trace["earliest_observed_nonfinite_stage"] is None
                    and not trace["direction_after_shape_scale"]["finite"]
                ):
                    trace["earliest_observed_nonfinite_stage"] = (
                        "direction_after_shape_scale"
                    )
                traces[compute_dtype] = trace
            except Exception as trace_exc:  # pragma: no cover - fallback only
                traces[compute_dtype] = {
                    "replay_error": f"{type(trace_exc).__name__}:{trace_exc}"
                }
        return {
            "schema_version": 2,
            "failure_site": "newton_schulz",
            "exception": f"{type(exception).__name__}:{exception}",
            "rank": int(os.environ.get("RANK", "0")),
            "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
            "parameter_name": parameter_name,
            "group_name": group.get("group_name"),
            "rope_qk_kind": group.get("rope_qk_kind"),
            "optimizer_step": int(state.get("step", 0)) + 1,
            "lr": float(lr),
            "ns_compute_dtype": group.get("ns_compute_dtype", "bfloat16"),
            "theta_clip": float(group.get("theta_clip") or 0.0),
            "scale_clip": float(group.get("scale_clip") or 0.0),
            "parameter": _tensor_numerical_summary(parameter),
            "gradient": _tensor_numerical_summary(grad),
            "old_momentum_buffer": _tensor_numerical_summary(
                old_momentum_buffer
            ),
            "candidate_momentum_buffer": _tensor_numerical_summary(
                candidate_momentum
            ),
            "momentum_input": _tensor_numerical_summary(momentum_input),
            "newton_schulz_traces": traces,
            "scale_rotate": None,
            "shadow_variants": {},
        }

    def _build_numerical_failure_diagnostic(
        self,
        *,
        parameter_name: str,
        parameter: torch.Tensor,
        grad: torch.Tensor,
        raw_update: torch.Tensor,
        pa_base: torch.Tensor,
        pa_update: torch.Tensor,
        lr: float,
        group: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        momentum_buffer = state["momentum_buffer"]
        momentum_input = (
            grad.lerp(momentum_buffer, float(group["momentum"]))
            if bool(group["nesterov"])
            else momentum_buffer
        )
        scale = muon_update_scale(
            grad.shape[0], grad.shape[1], group["adjust_lr_fn"]
        )
        diagnostic: dict[str, Any] = {
            "schema_version": 2,
            "failure_site": "pa_transform_output",
            "rank": int(os.environ.get("RANK", "0")),
            "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
            "parameter_name": parameter_name,
            "group_name": group.get("group_name"),
            "rope_qk_kind": group.get("rope_qk_kind"),
            "optimizer_step": int(state.get("step", -1)),
            "lr": float(lr),
            "ns_compute_dtype": group.get("ns_compute_dtype", "bfloat16"),
            "theta_clip": float(group.get("theta_clip") or 0.0),
            "scale_clip": float(group.get("scale_clip") or 0.0),
            "parameter": _tensor_numerical_summary(parameter),
            "gradient": _tensor_numerical_summary(grad),
            "committed_momentum_buffer": _tensor_numerical_summary(
                momentum_buffer
            ),
            "momentum_input": _tensor_numerical_summary(momentum_input),
            "raw_update": _tensor_numerical_summary(raw_update),
            "pa_update": _tensor_numerical_summary(pa_update),
            "scale_rotate": self._scale_rotate_failure_stages(
                parameter=pa_base,
                raw_update=raw_update,
                lr=lr,
                group=group,
            ),
        }
        variants: dict[str, Any] = {
            "current_ns_clips_0p25": self._shadow_pa_variant(
                parameter=pa_base,
                raw_update=raw_update,
                lr=lr,
                group=group,
                state=state,
                theta_clip=0.25,
                scale_clip=0.25,
            ),
        }

        ns_traces: dict[str, Any] = {}
        replayed_directions: dict[str, torch.Tensor] = {}
        for compute_dtype in ("bfloat16", "float32"):
            try:
                ns_output, ns_trace = _trace_newton_schulz(
                    momentum_input,
                    steps=int(group["ns_steps"]),
                    coefficients=tuple(group["ns_coefficients"]),
                    eps=float(group["muon_eps"]),
                    compute_dtype=compute_dtype,
                    output_dtype=grad.dtype,
                )
                replayed_direction = ns_output.mul(scale)
                ns_trace["muon_update_scale"] = float(scale)
                ns_trace["direction_after_shape_scale"] = (
                    _tensor_numerical_summary(replayed_direction)
                )
                if (
                    ns_trace["earliest_observed_nonfinite_stage"] is None
                    and not ns_trace["direction_after_shape_scale"]["finite"]
                ):
                    ns_trace["earliest_observed_nonfinite_stage"] = (
                        "direction_after_shape_scale"
                    )
                ns_traces[compute_dtype] = ns_trace
                replayed_directions[compute_dtype] = replayed_direction
                diagnostic[f"{compute_dtype}_ns_vs_current"] = (
                    _direction_comparison(raw_update, replayed_direction)
                )
            except Exception as exc:  # pragma: no cover - diagnostic fallback
                ns_traces[compute_dtype] = {
                    "replay_error": f"{type(exc).__name__}:{exc}"
                }

        diagnostic["newton_schulz_traces"] = ns_traces
        raw_float32 = replayed_directions.get("float32")
        if raw_float32 is not None:
            variants["float32_ns_current_clips"] = self._shadow_pa_variant(
                parameter=pa_base,
                raw_update=raw_float32,
                lr=lr,
                group=group,
                state=state,
                theta_clip=float(group.get("theta_clip") or 0.0),
                scale_clip=float(group.get("scale_clip") or 0.0),
            )
            variants["float32_ns_clips_0p25"] = self._shadow_pa_variant(
                parameter=pa_base,
                raw_update=raw_float32,
                lr=lr,
                group=group,
                state=state,
                theta_clip=0.25,
                scale_clip=0.25,
            )

        diagnostic["shadow_variants"] = variants
        return diagnostic

    @staticmethod
    def _emit_numerical_failure_diagnostic(
        diagnostic: dict[str, Any],
    ) -> None:
        """Persist one diagnostic atomically when a path is configured."""

        payload = json.dumps(diagnostic, sort_keys=True, allow_nan=False)
        configured_path = os.environ.get(
            "PA_MUON_NUMERICAL_DIAGNOSTIC_PATH", ""
        ).strip()
        if not configured_path:
            print("PA_MUON_NUMERICAL_DIAGNOSTIC=" + payload, flush=True)
            return

        diagnostic_path = os.path.abspath(os.path.expanduser(configured_path))
        diagnostic_directory = os.path.dirname(diagnostic_path)
        if diagnostic_directory:
            os.makedirs(diagnostic_directory, exist_ok=True)
        temporary_path = (
            f"{diagnostic_path}.tmp.{os.getpid()}."
            f"{os.environ.get('RANK', '0')}"
        )
        with open(temporary_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, diagnostic_path)
        print(
            "PA_MUON_NUMERICAL_DIAGNOSTIC_PATH=" + diagnostic_path,
            flush=True,
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.pa_log_stats:
            self._pa_stats_parts = []
            self._muon_stats_parts = []

        if self.numerical_diagnostics:
            # Retain full-step checks for explicit failure investigations.
            named_gradients: list[tuple[str, torch.Tensor]] = []
            for group in self.param_groups:
                kind = group["optimizer_kind"]
                parameter_names = group.get("param_names") or ()
                for parameter_index, parameter in enumerate(group["params"]):
                    if parameter.grad is None:
                        continue
                    if parameter.grad.is_sparse:
                        raise RuntimeError("PA-Muon does not support sparse gradients")
                    parameter_name = (
                        str(parameter_names[parameter_index])
                        if parameter_index < len(parameter_names)
                        else f"{group.get('group_name', kind)}[{parameter_index}]"
                    )
                    named_gradients.append((parameter_name, parameter.grad))
            if not _tensors_all_finite(tensor for _, tensor in named_gradients):
                bad_name = _first_nonfinite_name(named_gradients) or "unknown"
                raise FloatingPointError(
                    "PA-Muon optimizer step received a non-finite gradient; "
                    f"first_parameter={bad_name!r}"
                )

        rank, world_size = _distributed_rank_world()

        for group in self.param_groups:
            kind = group["optimizer_kind"]
            lr = float(group["lr"])
            parameter_names = group.get("param_names") or ()
            for parameter_index, parameter in enumerate(group["params"]):
                parameter_name = (
                    str(parameter_names[parameter_index])
                    if parameter_index < len(parameter_names)
                    else f"{group.get('group_name', kind)}[{parameter_index}]"
                )
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise RuntimeError("PA-Muon does not support sparse gradients")

                grad = parameter.grad.detach()
                if group.get("maximize", False):
                    grad = -grad

                if kind == "adamw_fallback":
                    state = self.state[parameter]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(
                            parameter, memory_format=torch.preserve_format
                        )
                        state["exp_avg_sq"] = torch.zeros_like(
                            parameter, memory_format=torch.preserve_format
                        )
                    state["step"] += 1
                    beta1, beta2 = group["betas"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    denom = exp_avg_sq.sqrt().div(math.sqrt(bias_correction2)).add_(group["eps"])
                    update = exp_avg.div(denom).div_(bias_correction1)
                    if group["weight_decay"] != 0.0:
                        parameter.mul_(1.0 - lr * group["weight_decay"])
                    parameter.add_(update, alpha=-lr)
                    continue

                if parameter.ndim != 2:
                    raise ValueError(
                        f"PA-Muon group {group['group_name']!r} contains non-2D parameter "
                        f"with shape {tuple(parameter.shape)}"
                    )
                if not self._owns_matrix_parameter(
                    parameter_index, rank, world_size
                ):
                    continue
                state = self.state[parameter]
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum_buffer"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )

                # Validate and compute before incrementing the committed step.
                diagnostic_bucket = (
                    kind,
                    group.get("rope_qk_kind") if kind == "pa_muon_qk" else None,
                )
                bucket_sample_count = sum(
                    1
                    for part in self._muon_stats_parts
                    if part.get("diagnostic_bucket") == diagnostic_bucket
                )
                compute_diagnostics = self.pa_log_stats and (
                    bucket_sample_count < int(self.muon_diagnostic_max_matrices_per_kind)
                )
                try:
                    muon_result = compute_muon_direction(
                        grad,
                        state["momentum_buffer"],
                        momentum=float(group["momentum"]),
                        nesterov=bool(group["nesterov"]),
                        ns_steps=int(group["ns_steps"]),
                        ns_coefficients=tuple(group["ns_coefficients"]),
                        eps=float(group["muon_eps"]),
                        ns_compute_dtype=group.get(
                            "ns_compute_dtype", "bfloat16"
                        ),
                        adjust_lr_fn=group["adjust_lr_fn"],
                        return_stats=compute_diagnostics,
                        compute_orthogonality=compute_diagnostics,
                        check_finite=self.numerical_diagnostics,
                    )
                except FloatingPointError as ns_exc:
                    if self.numerical_diagnostics:
                        try:
                            diagnostic = self._build_ns_failure_diagnostic(
                                parameter_name=parameter_name,
                                parameter=parameter,
                                grad=grad,
                                lr=lr,
                                group=group,
                                state=state,
                                exception=ns_exc,
                            )
                            self._emit_numerical_failure_diagnostic(diagnostic)
                        except Exception as diagnostic_exc:
                            print(
                                "PA_MUON_NUMERICAL_DIAGNOSTIC_ERROR="
                                f"{type(diagnostic_exc).__name__}:{diagnostic_exc}",
                                flush=True,
                            )
                    raise FloatingPointError(
                        f"{ns_exc}; parameter={parameter_name!r}; "
                        f"optimizer_step={int(state.get('step', 0)) + 1}; "
                        f"lr={lr:.17g}; "
                        f"ns_compute_dtype={group.get('ns_compute_dtype', 'bfloat16')}"
                    ) from ns_exc
                if compute_diagnostics:
                    raw_update, ns_stats = muon_result
                else:
                    raw_update = muon_result
                    ns_stats = {}
                state["step"] += 1

                decay_factor = 1.0 - lr * float(group["weight_decay"])
                pa_update = None
                if kind == "pa_muon_qk":
                    if lr != 0.0:
                        pa_base = parameter
                        if group.get("pa_transform_enabled", True):
                            decay_order = group.get(
                                "pa_muon_decay_order", "pa_then_decay"
                            )
                            if decay_order == "decay_then_pa" and group["weight_decay"] != 0.0:
                                # Match PA-AdamW's geometric base point without
                                # mutating the live parameter before PA validation.
                                # The clone and in-place multiply preserve the
                                # parameter dtype's historical decay rounding.
                                pa_base = parameter.detach().clone(
                                    memory_format=torch.preserve_format
                                )
                                pa_base.mul_(decay_factor)
                            previous_qk_kind = getattr(self, "_pa_active_qk_kind", None)
                            self._pa_active_qk_kind = group.get("rope_qk_kind")
                            try:
                                pa_update = apply_pa_transform(
                                    pa_base,
                                    raw_update,
                                    lr,
                                    group,
                                    state,
                                    stats_engine=self,
                                )
                            finally:
                                self._pa_active_qk_kind = previous_qk_kind
                        else:
                            pa_update = raw_update
                        if (
                            self.numerical_diagnostics
                            and not torch.isfinite(pa_update).all()
                        ):
                            first_nonfinite_stage = "unknown"
                            if self.numerical_diagnostics:
                                try:
                                    diagnostic = self._build_numerical_failure_diagnostic(
                                        parameter_name=parameter_name,
                                        parameter=parameter,
                                        grad=grad,
                                        raw_update=raw_update,
                                        pa_base=pa_base,
                                        pa_update=pa_update,
                                        lr=lr,
                                        group=group,
                                        state=state,
                                    )
                                    first_nonfinite_stage = str(
                                        diagnostic.get("scale_rotate", {}).get(
                                            "first_nonfinite_stage", "unknown"
                                        )
                                    )
                                    self._emit_numerical_failure_diagnostic(
                                        diagnostic
                                    )
                                except Exception as diagnostic_exc:
                                    print(
                                        "PA_MUON_NUMERICAL_DIAGNOSTIC_ERROR="
                                        f"{type(diagnostic_exc).__name__}:{diagnostic_exc}",
                                        flush=True,
                                    )
                            raise FloatingPointError(
                                "PA transform produced a non-finite PA-Muon direction; "
                                f"parameter={parameter_name!r}; "
                                f"optimizer_step={state['step']}; "
                                f"lr={lr:.17g}; "
                                f"ns_compute_dtype={group.get('ns_compute_dtype', 'bfloat16')}; "
                                f"first_nonfinite_stage={first_nonfinite_stage}"
                            )
                    else:
                        pa_update = raw_update

                if compute_diagnostics:
                    self._append_muon_diagnostics(
                        group=group,
                        raw_update=raw_update,
                        ns_stats=ns_stats,
                        pa_update=pa_update,
                    )

                if group["weight_decay"] != 0.0:
                    parameter.mul_(decay_factor)
                parameter.add_(pa_update if pa_update is not None else raw_update, alpha=-lr)

            if kind in {"pa_muon_qk", "muon_matrix"}:
                self._synchronize_parameter_chunks(group["params"])

        if self.numerical_diagnostics:
            named_parameters = [
                (
                    str((group.get("param_names") or ())[parameter_index])
                    if parameter_index < len(group.get("param_names") or ())
                    else f"{group.get('group_name', group['optimizer_kind'])}[{parameter_index}]",
                    parameter,
                )
                for group in self.param_groups
                for parameter_index, parameter in enumerate(group["params"])
            ]
            if not _tensors_all_finite(tensor for _, tensor in named_parameters):
                bad_name = _first_nonfinite_name(named_parameters) or "unknown"
                raise FloatingPointError(
                    "PA-Muon optimizer step produced a non-finite parameter; "
                    f"first_parameter={bad_name!r}; rank={rank}"
                )

        if self.pa_log_stats:
            self._pa_latest_stats = self._merge_pa_stats()
            self._muon_latest_stats = self._merge_muon_stats()
        return loss
