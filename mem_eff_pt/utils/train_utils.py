import os

import torch
import torch.nn as nn
import torch.distributed as dist
from mem_eff_pt.pt_scale import (
    MuonWithAuxAdam_V1,
    PositionAwareAdam,
    build_position_aware_param_groups,
    resolve_tangent_multiplier_endpoints,
)
from mem_eff_pt.pt_scale.pa_muon_optimizer import PAMuon, build_pa_muon_param_groups
from mem_eff_pt.pt_scale.rope_layout import resolve_rope_projection_layout


def _is_rank_zero():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def _log_position_aware_mode(args):
    if not _is_rank_zero():
        return
    print(f"PA update mode: {args.pa_update_mode}")
    print(f"PA apply to: {getattr(args, 'pa_apply_to', 'qk')}")
    print(f"PA lambda map: {args.pa_lambda_map}")
    if str(getattr(args, "optimizer", "")).lower() in {
        "position_adamw",
        "pa_adamw",
        "position_aware_adamw",
    }:
        print(f"PA-AdamW decay order: {args.pa_adamw_decay_order}")
    print(
        "PA lambda permutation: "
        f"{getattr(args, 'pa_lambda_permutation', 'original')}"
    )
    if getattr(args, "pa_lambda_permutation", "original") == "random":
        print(
            "PA lambda permutation seed: "
            f"{getattr(args, 'pa_lambda_permutation_seed', 0)}"
        )
    print(
        "PA precondition scope: "
        f"{getattr(args, 'pa_precondition_scope', 'angular')}"
    )
    if getattr(args, "pa_score_metric", False):
        print("PA score-sensitivity metric: enabled")
        print(f"PA score metric interval: {args.pa_score_metric_interval}")
        print(f"PA score metric sampled token pairs: {args.pa_score_metric_num_pairs}")
    if getattr(args, "pa_lambda_metric", False):
        print("PA lambda-based polar metric: enabled")
        print("PA lambda metric definition: a_i = lambda(theta_i)^2")
    if args.pa_update_mode in {"polar_riemannian", "polar_riemannian_adamw"}:
        polar_warmup_steps = _resolve_polar_warmup_steps(args)
        print(f"PA polar warmup steps: {polar_warmup_steps}")
        print(f"PA polar trust region: {args.pa_trust_region}")
        print(f"PA polar preserve direction: {args.pa_preserve_direction}")
    if args.pa_update_mode in {"first_order", "first_order_regularized"}:
        print(
            "pa_scale_clip and pa_theta_clip are inactive for "
            f"pa_update_mode={args.pa_update_mode}"
        )
    if args.pa_update_mode == "first_order_regularized":
        print(f"pa_tau_ratio: {args.pa_tau_ratio}")
    if args.pa_lambda_map == "rope_theta_raw":
        print("PA raw RoPE mapping: lambda_i = theta_i")
        print("pa_lambda_min and pa_lambda_max are inactive for this map")
        print(
            "Warning: rope_theta_raw has lambda_i <= 1 and can strongly amplify "
            "low-frequency angular updates before pa_theta_clip."
        )
    elif args.pa_lambda_map.startswith("position_energy_"):
        print(f"PA position kappa: {args.pa_position_kappa}")
        print(f"PA position offsets: {args.pa_position_offsets}")
        print(
            "PA position weights (configured; profile-normalized): "
            f"{args.pa_position_weights}"
        )
        print(f"PA position LogComp match: {args.pa_position_logcomp_match}")
        if args.pa_lambda_map.endswith("_raw"):
            print("PA raw mapping: lambda_sq = 1 + kappa * position_energy")
            print("pa_lambda_min and pa_lambda_max are inactive for this map")
    elif args.pa_lambda_map == "constant_matched":
        print(
            "PA constant mapping: dynamically match the mean angular multiplier "
            f"of {args.pa_position_mean_reference_map}"
        )
    elif args.pa_lambda_map == "tangent_log_interp":
        high, low = resolve_tangent_multiplier_endpoints(
            args.pa_frequency_objective,
            args.pa_frequency_strength,
            args.pa_tangent_multiplier_high,
            args.pa_tangent_multiplier_low,
        )
        print(f"PA frequency objective: {args.pa_frequency_objective}")
        print(f"PA frequency strength: {args.pa_frequency_strength}")
        print(f"resolved tangent multiplier high: {high}")
        print(f"resolved tangent multiplier low: {low}")
        print("pa_lambda_min and pa_lambda_max are inactive for this map")
        if args.continue_from is not None and not getattr(args, "resume_model_only", False):
            print(
                "Warning: The optimizer parameter-group configuration is restored from the "
                "checkpoint. For a fair A/B comparison, start both runs from the "
                "same fresh model initialization rather than switching frequency "
                "objectives in the middle of training."
            )


def log_pa_muon_partition(param_groups, args):
    if not _is_rank_zero():
        return

    kind_order = ("pa_muon_qk", "muon_matrix", "adamw_fallback")
    configured_lrs = {
        "pa_muon_qk": float(args.pa_muon_qk_lr),
        "muon_matrix": float(args.pa_muon_matrix_lr),
        "adamw_fallback": float(args.pa_muon_nonmatrix_lr),
    }
    summary = {
        kind: {
            "tensors": 0,
            "parameters": 0,
            "lrs": [],
            "names": [],
            "group_names": [],
            "group_samples": [],
        }
        for kind in kind_order
    }

    for group in param_groups:
        kind = group.get("optimizer_kind")
        if kind not in summary:
            continue
        params = list(group["params"])
        group["params"] = params
        names = list(group.get("param_names", ()))
        summary[kind]["tensors"] += len(params)
        summary[kind]["parameters"] += sum(param.numel() for param in params)
        summary[kind]["lrs"].append(
            float(group.get("base_lr", group.get("lr", configured_lrs[kind])))
        )
        summary[kind]["names"].extend(names)
        group_name = group.get("group_name", kind)
        if group_name not in summary[kind]["group_names"]:
            summary[kind]["group_names"].append(group_name)
        summary[kind]["group_samples"].append((group_name, names[:4]))

    qk_decay_orders = {
        group.get("pa_muon_decay_order", "pa_then_decay")
        for group in param_groups
        if group.get("optimizer_kind") == "pa_muon_qk"
    }
    if len(qk_decay_orders) > 1:
        raise ValueError(
            "PA-Muon Q/K groups have inconsistent decay orders: "
            f"{sorted(qk_decay_orders)}"
        )

    print("PA-Muon parameter partition:")
    print(
        "  pa_muon_decay_order = "
        f"{next(iter(qk_decay_orders), args.pa_muon_decay_order)}"
    )
    for kind in kind_order:
        values = summary[kind]
        unique_lrs = sorted(set(values["lrs"]))
        if len(unique_lrs) > 1:
            raise ValueError(
                f"PA-Muon optimizer_kind={kind!r} has inconsistent base learning rates: "
                f"{unique_lrs}"
            )
        base_lr = unique_lrs[0] if unique_lrs else configured_lrs[kind]
        sample_names = values["names"][:8]
        print(f"  {kind}:")
        print(f"    tensors = {values['tensors']}")
        print(f"    parameters = {values['parameters']}")
        print(f"    lr = {base_lr}")
        print(f"    groups = {values['group_names']}")
        if sample_names:
            print(f"    sample_names = {sample_names}")
            for group_name, group_sample_names in values["group_samples"]:
                print(f"    {group_name}.sample_names = {group_sample_names}")
        else:
            print("    sample_names = [] (category is empty)")


def sync_pa_muon_args_from_optimizer(optimizer, args, saved_config=None):
    """Reflect restored Muon-family group metadata into run/logging config."""
    optimizer_name = str(getattr(args, "optimizer", "")).lower()
    saved_config = saved_config if isinstance(saved_config, dict) else {}

    if optimizer_name == "muon":
        if getattr(args, "muon_implementation_resolved", None) != "local":
            return
        saved_implementation = saved_config.get("muon_implementation_resolved")
        if saved_implementation is not None and saved_implementation != "local":
            raise ValueError(
                "Muon checkpoint resolved implementation does not match the "
                "current local implementation: "
                f"checkpoint={saved_implementation!r}, current='local'."
            )
        restored_dtypes = {
            str(group.get("ns_compute_dtype", "bfloat16"))
            for group in optimizer.param_groups
            if group.get("use_muon", False)
        }
        if len(restored_dtypes) != 1:
            raise ValueError(
                "Restored local Muon groups must have one Newton--Schulz "
                f"compute dtype, got {sorted(restored_dtypes)}"
            )
        restored_dtype = next(iter(restored_dtypes))
        saved_dtype = saved_config.get("muon_ns_compute_dtype")
        if saved_dtype is not None and str(saved_dtype) != restored_dtype:
            raise ValueError(
                "Muon checkpoint config and optimizer groups disagree on "
                "Newton--Schulz compute dtype: "
                f"config={saved_dtype!r}, groups={restored_dtype!r}."
            )
        args.muon_ns_compute_dtype = restored_dtype
        return

    if optimizer_name != "pa_muon":
        return
    lr_attrs = {
        "muon_matrix": "pa_muon_matrix_lr",
        "pa_muon_qk": "pa_muon_qk_lr",
        "adamw_fallback": "pa_muon_nonmatrix_lr",
    }
    for kind, attr in lr_attrs.items():
        base_lrs = {
            float(group.get("base_lr", group.get("initial_lr", group["lr"])))
            for group in optimizer.param_groups
            if group.get("optimizer_kind") == kind
        }
        if len(base_lrs) > 1:
            raise ValueError(
                f"Restored PA-Muon groups for {kind!r} have inconsistent base LRs: "
                f"{sorted(base_lrs)}"
            )
        if base_lrs:
            setattr(args, attr, next(iter(base_lrs)))
        elif attr in saved_config:
            setattr(args, attr, float(saved_config[attr]))

    matrix_group = next(
        (
            group
            for group in optimizer.param_groups
            if group.get("optimizer_kind") in {"pa_muon_qk", "muon_matrix"}
        ),
        None,
    )
    restored_dtypes = {
        str(group.get("ns_compute_dtype", "bfloat16"))
        for group in optimizer.param_groups
        if group.get("optimizer_kind") in {"pa_muon_qk", "muon_matrix"}
    }
    if len(restored_dtypes) != 1:
        raise ValueError(
            "Restored PA-Muon matrix groups must have one Newton--Schulz "
            f"compute dtype, got {sorted(restored_dtypes)}"
        )
    restored_dtype = next(iter(restored_dtypes))
    saved_dtype = saved_config.get("pa_muon_ns_compute_dtype")
    if saved_dtype is not None and str(saved_dtype) != restored_dtype:
        raise ValueError(
            "PA-Muon checkpoint config and optimizer groups disagree on "
            "Newton--Schulz compute dtype: "
            f"config={saved_dtype!r}, groups={restored_dtype!r}."
        )
    args.pa_muon_ns_compute_dtype = restored_dtype

    restored_fields = {
        "pa_muon_momentum": "momentum",
        "pa_muon_nesterov": "nesterov",
        "pa_muon_ns_steps": "ns_steps",
        "pa_muon_adjust_lr_fn": "adjust_lr_fn",
        "pa_muon_eps": "muon_eps",
        "pa_muon_adamw_eps": "eps",
    }
    for attr, group_key in restored_fields.items():
        if matrix_group is not None and group_key in matrix_group:
            setattr(args, attr, matrix_group[group_key])
        elif attr in saved_config:
            setattr(args, attr, saved_config[attr])

    qk_group = next(
        (
            group
            for group in optimizer.param_groups
            if group.get("optimizer_kind") == "pa_muon_qk"
        ),
        None,
    )
    pa_group_fields = {
        "pa_rope_base": "rope_base",
        "pa_rope_pairing": "rope_pairing",
        "pa_apply_to": "pa_apply_to",
        "pa_muon_decay_order": "pa_muon_decay_order",
        "pa_lambda_map": "lambda_map",
        "pa_lambda_min": "lambda_min",
        "pa_lambda_max": "lambda_max",
        "pa_lambda_permutation": "lambda_permutation",
        "pa_lambda_permutation_seed": "lambda_permutation_seed",
        "pa_position_kappa": "position_kappa",
        "pa_position_offsets": "position_offsets",
        "pa_position_weights": "position_weights",
        "pa_position_logcomp_match": "position_logcomp_match",
        "pa_position_mean_reference_map": "position_mean_reference_map",
        "pa_position_mean_tolerance": "position_mean_tolerance",
        "pa_precondition_scope": "pa_precondition_scope",
        "pa_theta_clip": "theta_clip",
        "pa_scale_clip": "scale_clip",
        "pa_radius_eps": "radius_eps",
        "pa_update_mode": "pa_update_mode",
        "pa_tau_ratio": "pa_tau_ratio",
        "pa_frequency_objective": "frequency_objective",
        "pa_frequency_strength": "frequency_strength",
        "pa_tangent_multiplier_high": "tangent_multiplier_high",
        "pa_tangent_multiplier_low": "tangent_multiplier_low",
        "pa_r_floor": "pa_r_floor",
        "pa_r_hard_min": "pa_r_hard_min",
        "pa_r_sqrt_eps": "pa_r_sqrt_eps",
        "pa_radial_lr_mult": "pa_radial_lr_mult",
        "pa_angular_lr_mult": "pa_angular_lr_mult",
        "pa_polar_warmup_steps": "pa_polar_warmup_steps",
        "pa_trust_region": "pa_trust_region",
        "pa_preserve_direction": "pa_preserve_direction",
        "pa_trust_radial_relative": "pa_trust_radial_relative",
        "pa_trust_angular_max": "pa_trust_angular_max",
        "pa_independent_phi_clip": "pa_independent_phi_clip",
        "pa_independent_radial_clip": "pa_independent_radial_clip",
        "pa_transport_momentum": "pa_transport_momentum",
        "pa_transport_second_moment": "pa_transport_second_moment",
        "pa_score_metric": "pa_score_metric",
        "pa_lambda_metric": "pa_lambda_metric",
    }
    if qk_group is not None:
        for attr, group_key in pa_group_fields.items():
            if group_key in qk_group:
                setattr(args, attr, qk_group[group_key])

    # These fields control model-side score sampling and metric construction,
    # not the optimizer transform itself, so they live in the run config rather
    # than param groups. Restore them together with the optimizer to prevent a
    # resumed polar/score run from silently disabling or changing its EMA.
    score_runtime_fields = (
        "pa_score_metric_interval",
        "pa_score_metric_num_pairs",
        "pa_score_metric_beta",
        "pa_score_metric_power",
        "pa_score_metric_a_min",
        "pa_score_metric_a_max",
        "pa_score_metric_eps",
        "pa_score_metric_warmup_steps",
        "pa_score_metric_share_qk",
    )
    for attr in score_runtime_fields:
        if attr in saved_config:
            setattr(args, attr, saved_config[attr])

    if _is_rank_zero():
        print("Restored PA-Muon parameter-group configuration:")
    log_pa_muon_partition(optimizer.param_groups, args)


def _resolve_polar_warmup_steps(args):
    return int(args.warmup_steps) if int(args.pa_polar_warmup_steps) < 0 else int(args.pa_polar_warmup_steps)


def _position_aware_kwargs(args):
    position_offsets = tuple(
        getattr(args, "pa_position_offsets", (1, 2, 4, 8, 16, 32, 64, 128))
    )
    configured_weights = getattr(args, "pa_position_weights", None)
    position_weights = (
        (1.0,) * len(position_offsets)
        if configured_weights is None
        else tuple(configured_weights)
    )
    return {
        "lambda_permutation": getattr(args, "pa_lambda_permutation", "original"),
        "lambda_permutation_seed": getattr(
            args, "pa_lambda_permutation_seed", 0
        ),
        "position_kappa": getattr(args, "pa_position_kappa", 15.0),
        "position_offsets": position_offsets,
        "position_weights": position_weights,
        "position_logcomp_match": getattr(
            args, "pa_position_logcomp_match", "range"
        ),
        "position_mean_reference_map": getattr(
            args, "pa_position_mean_reference_map", "log_clip"
        ),
        "position_mean_tolerance": getattr(
            args, "pa_position_mean_tolerance", 1e-12
        ),
        "position_sequence_length": getattr(args, "max_length", None),
        "pa_precondition_scope": getattr(args, "pa_precondition_scope", "angular"),
        "pa_r_floor": args.pa_r_floor,
        "pa_r_hard_min": args.pa_r_hard_min,
        "pa_r_sqrt_eps": args.pa_r_sqrt_eps,
        "pa_radial_lr_mult": args.pa_radial_lr_mult,
        "pa_angular_lr_mult": args.pa_angular_lr_mult,
        "pa_polar_warmup_steps": _resolve_polar_warmup_steps(args),
        "pa_trust_region": args.pa_trust_region,
        "pa_preserve_direction": args.pa_preserve_direction,
        "pa_trust_radial_relative": args.pa_trust_radial_relative,
        "pa_trust_angular_max": args.pa_trust_angular_max,
        "pa_independent_phi_clip": args.pa_independent_phi_clip,
        "pa_independent_radial_clip": args.pa_independent_radial_clip,
        "pa_transport_momentum": args.pa_transport_momentum,
        "pa_transport_second_moment": args.pa_transport_second_moment,
    }


def configure_rope_score_metric(model, args, forward_id: int) -> None:
    module = getattr(model, "module", model)
    optimizer_name = str(getattr(args, "optimizer", "")).lower()
    enabled = (
        bool(getattr(args, "pa_score_metric", False))
        and optimizer_name in {"position_adamw", "pa_adamw", "position_aware_adamw", "pa_muon"}
        and getattr(args, "pa_update_mode", None) == "polar_riemannian_adamw"
        and (int(forward_id) % int(args.pa_score_metric_interval) == 0)
    )

    for submodule in module.modules():
        if hasattr(submodule, "rope_score_S_q") and hasattr(submodule, "rope_score_S_k"):
            submodule.rope_score_metric_enabled = enabled
            submodule.rope_score_metric_num_pairs = int(args.pa_score_metric_num_pairs)
            submodule.rope_score_metric_beta = float(args.pa_score_metric_beta)
            submodule.rope_score_metric_forward_id = int(forward_id)


@torch.no_grad()
def collect_rope_score_metric_a(
    model,
    args,
    step: int,
    device,
    *,
    return_state: bool = False,
):
    module = getattr(model, "module", model)

    S_q_list = []
    S_k_list = []
    for submodule in module.modules():
        if not (hasattr(submodule, "rope_score_S_q") and hasattr(submodule, "rope_score_S_k")):
            continue
        if int(submodule.rope_score_num_updates.item()) > 0:
            S_q_list.append(submodule.rope_score_S_q.detach().float())
            S_k_list.append(submodule.rope_score_S_k.detach().float())

    if S_q_list:
        S_q = torch.stack(S_q_list, dim=0).mean(dim=0).to(device=device)
        S_k = torch.stack(S_k_list, dim=0).mean(dim=0).to(device=device)
    else:
        config = module.config
        head_dim = resolve_rope_projection_layout(config).head_dim
        num_pairs = head_dim // 2
        S_q = torch.zeros(num_pairs, device=device, dtype=torch.float32)
        S_k = torch.zeros(num_pairs, device=device, dtype=torch.float32)

    if dist.is_available() and dist.is_initialized():
        has_stats = torch.tensor(1.0 if S_q_list else 0.0, device=device)
        dist.all_reduce(S_q, op=dist.ReduceOp.SUM)
        dist.all_reduce(S_k, op=dist.ReduceOp.SUM)
        dist.all_reduce(has_stats, op=dist.ReduceOp.SUM)
        if float(has_stats.item()) == 0.0:
            a_q = torch.ones_like(S_q)
            a_k = torch.ones_like(S_k)
            if return_state:
                return a_q, a_k, {}, None, None
            return a_q, a_k, {}
        S_q.div_(has_stats)
        S_k.div_(has_stats)
    elif not S_q_list:
        a_q = torch.ones_like(S_q)
        a_k = torch.ones_like(S_k)
        if return_state:
            return a_q, a_k, {}, None, None
        return a_q, a_k, {}

    if getattr(args, "pa_score_metric_share_qk", False):
        S = 0.5 * (S_q + S_k)
        S_q = S
        S_k = S

    def build_a(S):
        S_mean = S.mean().clamp_min(float(args.pa_score_metric_eps))
        S_norm = S / S_mean
        a = S_norm.pow(float(args.pa_score_metric_power))
        a = a.clamp(
            min=float(args.pa_score_metric_a_min),
            max=float(args.pa_score_metric_a_max),
        )
        warmup_steps = int(args.pa_score_metric_warmup_steps)
        if warmup_steps > 0:
            alpha = min(1.0, float(step) / float(max(1, warmup_steps)))
            a = torch.exp(alpha * torch.log(a.clamp_min(float(args.pa_score_metric_eps))))
        return a

    a_q = build_a(S_q)
    a_k = build_a(S_k)
    stats = {
        "rope_metric/S_q_mean": float(S_q.mean().item()),
        "rope_metric/S_k_mean": float(S_k.mean().item()),
        "rope_metric/S_q_max": float(S_q.max().item()),
        "rope_metric/S_k_max": float(S_k.max().item()),
        "rope_metric/a_q_mean": float(a_q.mean().item()),
        "rope_metric/a_k_mean": float(a_k.mean().item()),
        "rope_metric/a_q_min": float(a_q.min().item()),
        "rope_metric/a_q_max": float(a_q.max().item()),
        "rope_metric/a_k_min": float(a_k.min().item()),
        "rope_metric/a_k_max": float(a_k.max().item()),
    }
    if return_state:
        return a_q, a_k, stats, S_q.detach(), S_k.detach()
    return a_q, a_k, stats


@torch.no_grad()
def restore_rope_score_metric_state(model, optimizer) -> bool:
    """Seed non-persistent per-layer score buffers from PA-Muon checkpoint state.

    Only the globally averaged per-frequency EMA affects the optimizer metric.
    Seeding every layer/rank with that average preserves the future global EMA
    recurrence while keeping model checkpoints backward-compatible.
    """

    s_q = getattr(optimizer, "score_metric_s_q", None)
    s_k = getattr(optimizer, "score_metric_s_k", None)
    if s_q is None or s_k is None:
        return False

    module = getattr(model, "module", model)
    restored = 0
    for submodule in module.modules():
        if not (
            hasattr(submodule, "rope_score_S_q")
            and hasattr(submodule, "rope_score_S_k")
            and hasattr(submodule, "rope_score_num_updates")
        ):
            continue
        if submodule.rope_score_S_q.numel() != s_q.numel() or submodule.rope_score_S_k.numel() != s_k.numel():
            raise ValueError(
                "PA score-metric checkpoint shape does not match the model's RoPE pairs: "
                f"checkpoint Q/K={s_q.numel()}/{s_k.numel()}, model Q/K="
                f"{submodule.rope_score_S_q.numel()}/{submodule.rope_score_S_k.numel()}"
            )
        submodule.rope_score_S_q.copy_(
            s_q.to(
                device=submodule.rope_score_S_q.device,
                dtype=submodule.rope_score_S_q.dtype,
            )
        )
        submodule.rope_score_S_k.copy_(
            s_k.to(
                device=submodule.rope_score_S_k.device,
                dtype=submodule.rope_score_S_k.dtype,
            )
        )
        submodule.rope_score_num_updates.fill_(1)
        submodule.rope_score_metric_last_forward_id = None
        restored += 1
    if restored == 0:
        raise ValueError(
            "PA-Muon checkpoint contains score-sensitivity EMA state, but the model "
            "has no compatible RoPE score buffers."
        )
    return True


def build_model(model, args):
    return model


def build_optimizer(model, trainable_params, args):   
            
    if args.optimizer.lower() == "adamw":
        optimizer = torch.optim.AdamW(
            trainable_params, lr=args.lr, betas=(args.adam_beta_1, args.adam_beta_2), weight_decay=args.weight_decay
        )


    elif args.optimizer.lower() in {"position_adamw", "pa_adamw", "position_aware_adamw"}:
        _log_position_aware_mode(args)
        param_groups = build_position_aware_param_groups(
            model,
            rope_base=args.pa_rope_base,
            rope_pairing=args.pa_rope_pairing,
            pa_apply_to=getattr(args, "pa_apply_to", "qk"),
            pa_adamw_decay_order=args.pa_adamw_decay_order,
            lambda_map=args.pa_lambda_map,
            lambda_min=args.pa_lambda_min,
            lambda_max=args.pa_lambda_max,
            theta_clip=args.pa_theta_clip,
            scale_clip=args.pa_scale_clip,
            radius_eps=args.pa_radius_eps,
            pa_update_mode=args.pa_update_mode,
            pa_tau_ratio=args.pa_tau_ratio,
            pa_frequency_objective=args.pa_frequency_objective,
            pa_frequency_strength=args.pa_frequency_strength,
            pa_tangent_multiplier_high=args.pa_tangent_multiplier_high,
            pa_tangent_multiplier_low=args.pa_tangent_multiplier_low,
            pa_score_metric=getattr(args, "pa_score_metric", False),
            pa_lambda_metric=getattr(args, "pa_lambda_metric", False),
            **_position_aware_kwargs(args),
        )
        optimizer = PositionAwareAdam(
            param_groups,
            lr=args.lr,
            betas=(args.adam_beta_1, args.adam_beta_2),
            weight_decay=args.weight_decay,
            decoupled_weight_decay=True,
            pa_adamw_decay_order=args.pa_adamw_decay_order,
            rope_base=args.pa_rope_base,
            rope_pairing=args.pa_rope_pairing,
            lambda_map=args.pa_lambda_map,
            lambda_min=args.pa_lambda_min,
            lambda_max=args.pa_lambda_max,
            theta_clip=args.pa_theta_clip,
            scale_clip=args.pa_scale_clip,
            radius_eps=args.pa_radius_eps,
            pa_update_mode=args.pa_update_mode,
            pa_tau_ratio=args.pa_tau_ratio,
            frequency_objective=args.pa_frequency_objective,
            frequency_strength=args.pa_frequency_strength,
            tangent_multiplier_high=args.pa_tangent_multiplier_high,
            tangent_multiplier_low=args.pa_tangent_multiplier_low,
            pa_score_metric=getattr(args, "pa_score_metric", False),
            pa_lambda_metric=getattr(args, "pa_lambda_metric", False),
            **_position_aware_kwargs(args),
        )

    elif args.optimizer.lower() == "pa_muon":
        _log_position_aware_mode(args)
        param_groups = build_pa_muon_param_groups(
            model,
            matrix_lr=args.pa_muon_matrix_lr,
            qk_lr=args.pa_muon_qk_lr,
            nonmatrix_lr=args.pa_muon_nonmatrix_lr,
            weight_decay=args.weight_decay,
            pa_muon_decay_order=args.pa_muon_decay_order,
            rope_base=args.pa_rope_base,
            rope_pairing=args.pa_rope_pairing,
            pa_apply_to=getattr(args, "pa_apply_to", "qk"),
            lambda_map=args.pa_lambda_map,
            lambda_min=args.pa_lambda_min,
            lambda_max=args.pa_lambda_max,
            theta_clip=args.pa_theta_clip,
            scale_clip=args.pa_scale_clip,
            radius_eps=args.pa_radius_eps,
            pa_update_mode=args.pa_update_mode,
            pa_tau_ratio=args.pa_tau_ratio,
            pa_frequency_objective=args.pa_frequency_objective,
            pa_frequency_strength=args.pa_frequency_strength,
            pa_tangent_multiplier_high=args.pa_tangent_multiplier_high,
            pa_tangent_multiplier_low=args.pa_tangent_multiplier_low,
            pa_score_metric=getattr(args, "pa_score_metric", False),
            pa_lambda_metric=getattr(args, "pa_lambda_metric", False),
            **_position_aware_kwargs(args),
        )
        log_pa_muon_partition(param_groups, args)
        optimizer = PAMuon(
            param_groups,
            betas=(args.adam_beta_1, args.adam_beta_2),
            momentum=args.pa_muon_momentum,
            nesterov=args.pa_muon_nesterov,
            ns_steps=args.pa_muon_ns_steps,
            adjust_lr_fn=args.pa_muon_adjust_lr_fn,
            muon_eps=args.pa_muon_eps,
            decay_order=args.pa_muon_decay_order,
            adamw_eps=getattr(args, "pa_muon_adamw_eps", 1e-8),
            weight_decay=args.weight_decay,
            rope_base=args.pa_rope_base,
            rope_pairing=args.pa_rope_pairing,
            lambda_map=args.pa_lambda_map,
            lambda_min=args.pa_lambda_min,
            lambda_max=args.pa_lambda_max,
            theta_clip=args.pa_theta_clip,
            scale_clip=args.pa_scale_clip,
            radius_eps=args.pa_radius_eps,
            pa_update_mode=args.pa_update_mode,
            pa_tau_ratio=args.pa_tau_ratio,
            frequency_objective=args.pa_frequency_objective,
            frequency_strength=args.pa_frequency_strength,
            tangent_multiplier_high=args.pa_tangent_multiplier_high,
            tangent_multiplier_low=args.pa_tangent_multiplier_low,
            pa_score_metric=getattr(args, "pa_score_metric", False),
            pa_lambda_metric=getattr(args, "pa_lambda_metric", False),
            **_position_aware_kwargs(args),
        )
        args.pa_muon_ns_compute_dtype = optimizer.ns_compute_dtype_name
        if _is_rank_zero():
            print(
                "PA-Muon Newton--Schulz compute dtype: "
                f"{args.pa_muon_ns_compute_dtype}"
            )
        
   
        
    elif args.optimizer.lower() == "muon":
        muon_implementation = getattr(args, "muon_implementation", "auto")
        if muon_implementation == "local":
            MuonWithAuxAdam = MuonWithAuxAdam_V1
            resolved_muon_implementation = "local"
        elif muon_implementation == "external":
            if "MUON_NS_COMPUTE_DTYPE" in os.environ:
                raise ValueError(
                    "MUON_NS_COMPUTE_DTYPE controls only the repository's local "
                    "Muon implementation. Use --muon_implementation local or unset "
                    "MUON_NS_COMPUTE_DTYPE before selecting external Muon."
                )
            from muon import MuonWithAuxAdam
            resolved_muon_implementation = "external"
        elif "MUON_NS_COMPUTE_DTYPE" in os.environ:
            MuonWithAuxAdam = MuonWithAuxAdam_V1
            resolved_muon_implementation = "local"
        else:
            try:
                from muon import MuonWithAuxAdam
                resolved_muon_implementation = "external"
            except ModuleNotFoundError:
                MuonWithAuxAdam = MuonWithAuxAdam_V1
                resolved_muon_implementation = "local"

        hidden_weights = [p for n, p in model.named_parameters() if p.ndim >= 2 and "model.embed_tokens.weight" not in n and "lm_head.weight" not in n]
        hidden_gains_biases = [p for p in model.parameters() if p.ndim < 2]
        nonhidden_params = [p for n, p in model.named_parameters() if ("model.embed_tokens.weight" in n or "lm_head.weight" in n)]
        param_groups = [
            dict(params=hidden_weights, use_muon=True, momentum = args.momentum,
                lr=args.lr, weight_decay=args.weight_decay),
            dict(params=hidden_gains_biases+nonhidden_params, use_muon=False,
                lr=args.adam_lr, betas=(args.adam_beta_1, args.adam_beta_2),
                eps=getattr(args, "muon_adamw_eps", 1e-8),
                weight_decay=args.weight_decay),
        ]
        optimizer = MuonWithAuxAdam(param_groups)
        args.muon_implementation_resolved = resolved_muon_implementation
        if resolved_muon_implementation == "local":
            args.muon_ns_compute_dtype = optimizer.ns_compute_dtype_name
        else:
            args.muon_ns_compute_dtype = "external_uncontrolled"
        if _is_rank_zero():
            print(
                "Muon implementation: "
                f"{args.muon_implementation_resolved}; "
                "Newton--Schulz compute dtype: "
                f"{args.muon_ns_compute_dtype}"
            )

    else:
        raise ValueError(f"Optimizer {args.optimizer} not supported")

    return optimizer
