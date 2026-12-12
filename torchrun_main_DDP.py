import os
import sys
import signal
import time
import json
import csv
import hashlib
import math
import random
import gzip
import urllib.request

# Hugging Face libraries read endpoint-related environment variables during
# import. Keep this before importing transformers/datasets/huggingface_hub.
_EARLY_HF_ENDPOINT = (
    os.environ.get("HF_ENDPOINT")
    or os.environ.get("HUGGINGFACE_HUB_BASE_URL")
    or "https://hf-mirror.com"
)
if _EARLY_HF_ENDPOINT:
    _EARLY_HF_ENDPOINT = _EARLY_HF_ENDPOINT.rstrip("/")
    os.environ["HF_ENDPOINT"] = _EARLY_HF_ENDPOINT
    os.environ["HUGGINGFACE_HUB_BASE_URL"] = _EARLY_HF_ENDPOINT

try:
    from hf_mirror_patch import configure_hf_mirror

    configure_hf_mirror(_EARLY_HF_ENDPOINT, verbose=False)
except Exception as exc:
    _EARLY_HF_MIRROR_PATCH_ERROR = exc
else:
    _EARLY_HF_MIRROR_PATCH_ERROR = None

import torch
import torch.nn as nn
import torch.utils.data
import torch.distributed as dist
from safetensors.torch import load_file

import transformers
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers import LlamaForCausalLM as HF_LlamaForCausalLM
import datasets
import datasets.distributed

import wandb
from tqdm import tqdm
from loguru import logger

from mem_eff_pt.eff_pretraining import training_utils
from mem_eff_pt.eff_pretraining.c4_data import (
    C4_PINNED_REVISION,
    load_local_c4_split,
    resolve_local_tokenizer_snapshot,
)
from mem_eff_pt.eff_pretraining.dataloader import PreprocessedIterableDataset, PreprocessedIterableDataset_noslice
from mem_eff_pt.eff_pretraining.dataloader_v2 import PreprocessedIterableDataset_v2

from mem_eff_pt.eff_pretraining.modeling_llama import LlamaForCausalLM
from mem_eff_pt.pt_scale.pa_frequency_profile import (
    PROFILE_MAPS,
    get_pa_frequency_profile,
)
from mem_eff_pt.pt_scale.rope_layout import resolve_rope_projection_layout

from mem_eff_pt.utils.train_utils import *
from mem_eff_pt.utils.args import parse_args
 
import numpy as np

os.environ["HF_HUB_ETAG_TIMEOUT"] = "500" 

# DOWNLOAD 超时：控制实际下载文件内容的超时时间 (建议这个也加上，专门应对 ReadTimeout)
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "500"

transformers.logging.set_verbosity_error()
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)

import matplotlib.pyplot as plt
import io
from PIL import Image


class _DisabledWandbRun:
    dir = ""
    id = "disabled"


class _DisabledWandbConfig:
    def update(self, *args, **kwargs):
        return None


class _DisabledWandb:
    run = _DisabledWandbRun()
    config = _DisabledWandbConfig()

    def init(self, *args, **kwargs):
        return self.run

    def log(self, *args, **kwargs):
        return None

    def define_metric(self, *args, **kwargs):
        return None

    def save(self, *args, **kwargs):
        return None

    def Image(self, img):
        return img

    def Histogram(self, values):
        return values


if os.environ.get("WANDB_MODE", "").lower() == "disabled" or os.environ.get("WANDB_DISABLED", "").lower() in {"1", "true", "yes"}:
    wandb = _DisabledWandb()


def _atomic_json_dump(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary_path = f"{path}.tmp.{os.getpid()}"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary_path, path)


def _json_scalar(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None


def _canonical_json_sha256(value):
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint_model_parameters(model):
    """Hash a model's complete initialized parameter state deterministically.

    The digest includes each parameter's name, dtype, shape, and raw bytes in
    named-parameter order. Parameters are copied one at a time so the gate
    does not require a second full model-sized host allocation.
    """

    digest = hashlib.sha256()
    digest.update(b"model-parameter-fingerprint-v1\0")
    parameter_count = 0
    scalar_count = 0
    for name, parameter in model.named_parameters():
        detached = parameter.detach().contiguous()
        metadata = {
            "name": name,
            "dtype": str(detached.dtype),
            "shape": list(detached.shape),
        }
        digest.update(
            json.dumps(
                metadata,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\0")
        raw_bytes = detached.view(torch.uint8).reshape(-1).cpu().numpy()
        digest.update(memoryview(raw_bytes))
        digest.update(b"\0")
        parameter_count += 1
        scalar_count += parameter.numel()
        del raw_bytes, detached
    return {
        "sha256": digest.hexdigest(),
        "parameter_tensors": parameter_count,
        "parameters": scalar_count,
        "format": "model-parameter-fingerprint-v1",
    }


class _TrainingMetricsWriter:
    """Flush one JSON object per rank-zero training/evaluation event."""

    def __init__(self, path, *, append):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._handle = open(path, "a" if append else "w", encoding="utf-8")

    def write(self, event, payload):
        record = {"event": str(event), "recorded_at_unix": time.time()}
        for key, value in payload.items():
            scalar = _json_scalar(value)
            if scalar is not None or value is None:
                record[str(key)] = scalar
        self._handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        self._handle.flush()

    def close(self):
        if not self._handle.closed:
            self._handle.close()


def _build_pa_frequency_profile_for_run(args, model_config):
    lambda_map = getattr(args, "pa_lambda_map", None)
    if lambda_map not in PROFILE_MAPS:
        return None
    optimizer_name = str(getattr(args, "optimizer", "")).lower()
    if optimizer_name not in {
        "position_adam",
        "pa_adam",
        "position_aware_adam",
        "position_adamw",
        "pa_adamw",
        "position_aware_adamw",
        "pa_muon",
    }:
        return None

    layout = resolve_rope_projection_layout(model_config)
    head_dim = layout.head_dim

    # The local LLaMA implementation intentionally retains its historical
    # fixed default base. HF LLaMA reads rope_theta from the model config.
    actual_model_rope_base = (
        float(getattr(model_config, "rope_theta", 10000.0))
        if args.use_hf_model
        else 10000.0
    )
    if lambda_map != "none" and not math.isclose(
        float(args.pa_rope_base), actual_model_rope_base, rel_tol=0.0, abs_tol=0.0
    ):
        raise ValueError(
            "Position-aware optimization must use the model's actual RoPE base: "
            f"optimizer={args.pa_rope_base}, model={actual_model_rope_base}"
        )

    return get_pa_frequency_profile(
        lambda_map,
        head_dim=head_dim,
        rope_base=float(args.pa_rope_base),
        max_length=int(args.max_length),
        rope_pairing=args.pa_rope_pairing,
        position_kappa=float(args.pa_position_kappa),
        position_offsets=tuple(args.pa_position_offsets),
        position_weights=tuple(args.pa_position_weights),
        position_logcomp_match=args.pa_position_logcomp_match,
        lambda_min=float(args.pa_lambda_min),
        lambda_max=float(args.pa_lambda_max),
        position_mean_reference_map=args.pa_position_mean_reference_map,
        position_mean_tolerance=float(args.pa_position_mean_tolerance),
        lambda_permutation=args.pa_lambda_permutation,
        lambda_permutation_seed=int(args.pa_lambda_permutation_seed),
    )


def _write_pa_frequency_profile(profile, args):
    profile_payload = profile.to_dict(include_pairs=True)
    fingerprint_payload = json.dumps(
        profile_payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    profile_fingerprint = hashlib.sha256(fingerprint_payload).hexdigest()
    profile_payload["profile_fingerprint"] = profile_fingerprint
    profile_payload["run"] = {
        "model_name": args.model_name,
        "optimizer": args.optimizer,
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "learning_rate": args.lr,
        "num_training_steps": args.num_training_steps,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "total_batch_size": args.total_batch_size,
        "training_entrypoint": os.path.abspath(__file__),
        "ablation_stage": args.ablation_stage,
        "ablation_case": args.ablation_case,
        "ablation_run_id": args.ablation_run_id,
        "ablation_code_fingerprint": args.ablation_code_fingerprint,
        "ablation_runtime_fingerprint": args.ablation_runtime_fingerprint,
        "ablation_fairness_fingerprint": args.ablation_fairness_fingerprint,
        "ablation_expected_cases": args.ablation_expected_cases,
        "ablation_expected_seeds": args.ablation_expected_seeds,
        "ablation_expected_lrs": args.ablation_expected_lrs,
    }

    json_path = os.path.join(args.save_dir, "pa_frequency_profile.json")
    csv_path = os.path.join(args.save_dir, "pa_frequency_profile.csv")
    _atomic_json_dump(json_path, profile_payload)

    rows = profile.csv_rows()
    fieldnames = [
        "pair_index",
        "theta",
        "position_energy",
        "lambda",
        "lambda_sq",
        "angular_multiplier",
        "damping_mass",
    ]
    if profile.normalized_log_energy is not None:
        fieldnames.insert(3, "normalized_log_energy")
    temporary_csv_path = f"{csv_path}.tmp.{os.getpid()}"
    with open(temporary_csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_csv_path, csv_path)

    profile_config = dict(profile.statistics)
    profile_config["pa_profile_fingerprint"] = profile_fingerprint
    return profile_config, json_path, csv_path


def _tensor_distribution_summary(values):
    if values is None or values.numel() == 0:
        return {}
    values = values.float()
    abs_values = values.abs()
    return {
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "abs_mean": abs_values.mean().item(),
        "abs_max": abs_values.max().item(),
        "abs_p95": torch.quantile(abs_values, 0.95).item(),
    }


def _wandb_histogram_chart(values, title):
    if values is None or values.numel() == 0:
        return None
    if not hasattr(wandb, "Table") or not hasattr(wandb, "plot"):
        return None

    table = wandb.Table(
        data=[[float(value)] for value in values.detach().float().cpu().tolist()],
        columns=["value"],
    )
    return wandb.plot.histogram(table, value="value", title=title)


def _wandb_histogram_image(values, title):
    if values is None or values.numel() == 0:
        return None

    values_np = values.detach().float().cpu().numpy()
    bin_count = min(80, max(10, int(np.sqrt(values_np.size))))

    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=140)
    ax.hist(values_np, bins=bin_count, color="#4C78A8", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel("value")
    ax.set_ylabel("count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    buffer.seek(0)
    image = Image.open(buffer).copy()
    return wandb.Image(image)


def build_pa_wandb_stats(pa_stats):
    if not pa_stats:
        return {}

    log_dict = {}
    for stats_key, wandb_key in {
        "rho_clip_fraction": "pa/rho_clip_fraction",
        "phi_clip_fraction": "pa/phi_clip_fraction",
        "preconditioned_to_adam_ratio_mean": "pa/preconditioned_to_adam_ratio_mean",
        "preconditioned_to_adam_ratio_max": "pa/preconditioned_to_adam_ratio_max",
        "radius_sq_mean": "pa/radius_sq_mean",
        "radius_sq_min": "pa/radius_sq_min",
        "radius_sq_p01": "pa/radius_sq_p01",
        "radius_sq_p05": "pa/radius_sq_p05",
        "radius_sq_p25": "pa/radius_sq_p25",
        "radius_sq_p50": "pa/radius_sq_p50",
        "radius_sq_p75": "pa/radius_sq_p75",
        "radius_sq_p95": "pa/radius_sq_p95",
        "radius_sq_p99": "pa/radius_sq_p99",
        "tau_sq_mean": "pa/tau_sq_mean",
        "tau_sq_min": "pa/tau_sq_min",
        "tau_sq_max": "pa/tau_sq_max",
        "tangent_multiplier_mean": "pa/tangent_multiplier_mean",
        "tangent_multiplier_min": "pa/tangent_multiplier_min",
        "tangent_multiplier_max": "pa/tangent_multiplier_max",
        "polar_metric_a_mean": "pa/polar_metric_a_mean",
        "polar_metric_a_min": "pa/polar_metric_a_min",
        "polar_metric_a_max": "pa/polar_metric_a_max",
        "polar_radius_sq_mean": "pa/polar_radius_sq_mean",
        "polar_radius_sq_min": "pa/polar_radius_sq_min",
        "polar_radius_sq_max": "pa/polar_radius_sq_max",
        "polar_radius_sq_p01": "pa/polar_radius_sq_p01",
        "polar_radius_sq_p05": "pa/polar_radius_sq_p05",
        "polar_radius_sq_p25": "pa/polar_radius_sq_p25",
        "polar_radius_sq_p50": "pa/polar_radius_sq_p50",
        "polar_radius_sq_p75": "pa/polar_radius_sq_p75",
        "polar_radius_sq_p95": "pa/polar_radius_sq_p95",
        "polar_radius_sq_p99": "pa/polar_radius_sq_p99",
        "polar_angle_step_abs_mean": "pa/polar_angle_step_abs_mean",
        "polar_angle_step_abs_p95": "pa/polar_angle_step_abs_p95",
        "polar_angle_step_abs_p99": "pa/polar_angle_step_abs_p99",
        "polar_angle_step_abs_max": "pa/polar_angle_step_abs_max",
        "polar_radial_step_abs_mean": "pa/polar_radial_step_abs_mean",
        "polar_radial_step_rel_p95": "pa/polar_radial_step_rel_p95",
        "polar_radial_step_rel_p99": "pa/polar_radial_step_rel_p99",
        "polar_radial_step_rel_max": "pa/polar_radial_step_rel_max",
        "polar_trust_alpha_mean": "pa/polar_trust_alpha_mean",
        "polar_trust_alpha_min": "pa/polar_trust_alpha_min",
        "polar_trust_region_active_fraction": "pa/polar_trust_region_active_fraction",
        "polar_v_r_mean": "pa/polar_v_r_mean",
        "polar_v_tau_mean": "pa/polar_v_tau_mean",
        "polar_v_tau_over_v_r_mean": "pa/polar_v_tau_over_v_r_mean",
        "polar_preconditioned_to_adam_ratio_mean": "pa/polar_preconditioned_to_adam_ratio_mean",
        "polar_preconditioned_to_adam_ratio_max": "pa/polar_preconditioned_to_adam_ratio_max",
        "update_cosine_vs_adamw": "pa/update_cosine_vs_adamw",
        "update_norm_ratio_vs_adamw": "pa/update_norm_ratio_vs_adamw",
        "update_relative_diff_vs_adamw": "pa/update_relative_diff_vs_adamw",
        "update_parallel_ratio_vs_adamw": "pa/update_parallel_ratio_vs_adamw",
        "update_orthogonal_ratio_vs_adamw": "pa/update_orthogonal_ratio_vs_adamw",
    }.items():
        if stats_key in pa_stats:
            log_dict[wandb_key] = pa_stats[stats_key]

    # Extra PA diagnostics are intentionally muted to keep wandb focused on
    # the requested distributions and compact tuning signals.
    # "pa/rho_raw_abs_max": pa_stats.get("rho_raw_abs_max", 0.0),
    # "pa/phi_raw_abs_max": pa_stats.get("phi_raw_abs_max", 0.0),
    # "pa/sampled_pair_cells": pa_stats.get("sampled_pair_cells", 0),
    # "pa/lambda_unique_count": pa_stats.get("lambda_unique_count", 0),
    for stats_key in [
        "lambda_sq_clip_fraction",
        "lambda_sq_lower_clip_fraction",
        "lambda_sq_upper_clip_fraction",
        # Count-style diagnostics are muted; the fractions above are the useful
        # tuning signals.
        # "lambda_sq_clip_count",
        # "lambda_sq_clip_hits",
    ]:
        if stats_key in pa_stats:
            log_dict[f"pa/{stats_key}"] = pa_stats[stats_key]

    histogram_keys = {
        # Keep the requested PA distribution plots.
        "lambda_sq_raw": "pa/lambda_sq_raw_hist",
        "lambda": "pa/lambda_hist",
        "lambda_sq": "pa/lambda_sq_hist",
        "tangent_multiplier": "pa/tangent_multiplier_hist",
        "rho_raw": "pa/rho_raw_hist",
        "phi_raw": "pa/phi_raw_hist",
        # Muted distribution variants:
        # "rho_clipped": "pa/rho_clipped_hist",
        # "phi_clipped": "pa/phi_clipped_hist",
    }
    if "lambda_sq" in pa_stats and "lambda" not in pa_stats:
        pa_stats["lambda"] = pa_stats["lambda_sq"].clamp_min(0.0).sqrt()

    for stats_key, wandb_key in histogram_keys.items():
        values = pa_stats.get(stats_key)
        if values is not None and values.numel() > 0:
            # The raw wandb.Histogram object is muted because the W&B custom
            # chart UI expects a Table-backed plot for the value dropdown.
            # log_dict[wandb_key] = wandb.Histogram(values.numpy())
            chart = _wandb_histogram_chart(values, title=wandb_key)
            if chart is not None:
                log_dict[f"{wandb_key}_plot"] = chart

    for stats_key, wandb_key in {
        "rho_raw": "pa/rho_raw_hist_by_step",
        "phi_raw": "pa/phi_raw_hist_by_step",
    }.items():
        image = _wandb_histogram_image(pa_stats.get(stats_key), title=wandb_key)
        if image is not None:
            log_dict[wandb_key] = image

    # Muted scalar summaries to avoid creating many extra wandb panels.
    # for stats_key in ["lambda", "lambda_sq", "lambda_sq_raw", "rho_raw", "rho_clipped", "phi_raw", "phi_clipped"]:
    #     summary = _tensor_distribution_summary(pa_stats.get(stats_key))
    #     for metric_name, metric_value in summary.items():
    #         log_dict[f"pa/{stats_key}_{metric_name}"] = metric_value

    return log_dict


_PA_MUON_WANDB_KEY_MAP = {
    "qk_raw_update_rms": "pa_muon/qk/raw_update_rms",
    "qk_raw_update_fro_norm": "pa_muon/qk/raw_update_fro_norm",
    "qk_raw_update_spectral_estimate": "pa_muon/qk/raw_update_spectral_estimate",
    "matrix_update_rms": "pa_muon/matrix/update_rms",
    "matrix_update_fro_norm": "pa_muon/matrix/update_fro_norm",
    "matrix_update_spectral_estimate": "pa_muon/matrix/update_spectral_estimate",
    "ns_input_fro_norm_mean": "pa_muon/ns/input_fro_norm_mean",
    "ns_output_fro_norm_mean": "pa_muon/ns/output_fro_norm_mean",
    "ns_nonfinite_count": "pa_muon/ns/nonfinite_count",
    "ns_orthogonality_defect_mean": "pa_muon/ns/orthogonality_defect_mean",
    "qk_pa_to_raw_norm_ratio_mean": "pa_muon/qk/pa_to_raw_norm_ratio_mean",
    "qk_pa_to_raw_norm_ratio_max": "pa_muon/qk/pa_to_raw_norm_ratio_max",
    "qk_pa_raw_cosine_mean": "pa_muon/qk/pa_raw_cosine_mean",
    "qk_update_delta_relative_norm": "pa_muon/qk/update_delta_relative_norm",
}


def build_pa_muon_wandb_stats(optimizer_stats):
    """Map compact PA-Muon diagnostics to their stable W&B names."""
    if not optimizer_stats:
        return {}

    log_dict = {
        wandb_key: optimizer_stats[stats_key]
        for stats_key, wandb_key in _PA_MUON_WANDB_KEY_MAP.items()
        if stats_key in optimizer_stats
    }
    for key, value in optimizer_stats.items():
        if isinstance(key, str) and key.startswith("pa_muon/"):
            log_dict[key] = value
    return log_dict


def build_optimizer_lr_wandb_stats(optimizer, args):
    """Return scheduled PA-Muon learning rates, grouped by update kind."""
    if str(args.optimizer).lower() != "pa_muon":
        return {}

    kind_to_key = {
        "muon_matrix": "lr/pa_muon_matrix",
        "pa_muon_qk": "lr/pa_muon_qk",
        "adamw_fallback": "lr/pa_muon_nonmatrix",
    }
    configured_base_lrs = {
        "muon_matrix": float(args.pa_muon_matrix_lr),
        "pa_muon_qk": float(args.pa_muon_qk_lr),
        "adamw_fallback": float(args.pa_muon_nonmatrix_lr),
    }
    current_lrs = {kind: [] for kind in kind_to_key}
    scheduler_multiplier = None

    for group in optimizer.param_groups:
        kind = group.get("optimizer_kind")
        if kind not in current_lrs:
            continue
        current_lr = float(group["lr"])
        current_lrs[kind].append(current_lr)
        base_lr = float(group.get("base_lr", group.get("initial_lr", 0.0)))
        if scheduler_multiplier is None and base_lr != 0.0:
            scheduler_multiplier = current_lr / base_lr

    if scheduler_multiplier is None:
        scheduler_multiplier = 1.0

    log_dict = {}
    for kind, wandb_key in kind_to_key.items():
        kind_lrs = current_lrs[kind]
        if kind_lrs:
            if any(lr != kind_lrs[0] for lr in kind_lrs[1:]):
                raise RuntimeError(
                    f"PA-Muon groups for optimizer_kind={kind!r} have inconsistent learning rates: "
                    f"{kind_lrs}"
                )
            log_dict[wandb_key] = kind_lrs[0]
        else:
            # Keep the configured category visible even when this model has no
            # parameters of that kind.
            log_dict[wandb_key] = configured_base_lrs[kind] * scheduler_multiplier
    return log_dict


def _is_rope_qk_param_for_stats(name, param, num_heads, head_dim):
    is_qk_name = (
        name.endswith(".q_proj.weight")
        or name.endswith(".k_proj.weight")
        or name.endswith(".q_proj_weight")
        or name.endswith(".k_proj_weight")
    )
    if not is_qk_name:
        return False
    if param.ndim == 2:
        return param.shape[0] == num_heads * head_dim
    if param.ndim == 3:
        return param.shape[0] == num_heads and param.shape[1] == head_dim
    return False


def _rope_qk_kind_for_stats(name):
    if name.endswith((".q_proj.weight", ".q_proj_weight")):
        return "q"
    if name.endswith((".k_proj.weight", ".k_proj_weight")):
        return "k"
    return None


def _sample_flat_cpu_for_stats(tensor, max_samples):
    flat = tensor.detach().flatten()
    if flat.numel() == 0:
        return flat.float().cpu()
    if flat.numel() > max_samples:
        indices = torch.linspace(
            0,
            flat.numel() - 1,
            steps=max_samples,
            device=flat.device,
        ).long()
        flat = flat.index_select(0, indices)
    return flat.float().cpu()


@torch.no_grad()
def build_rope_radius_wandb_stats(model, args):
    module = getattr(model, "module", model)
    config = getattr(module, "config", None)
    if config is None:
        return {}

    layout = resolve_rope_projection_layout(config)
    head_dim = layout.head_dim
    max_samples_per_tensor = max(1, int(args.pa_log_stats_samples) // 32)
    radius_samples = []
    radius_samples_by_kind = {"q": [], "k": []}

    for name, param in module.named_parameters():
        qk_kind = _rope_qk_kind_for_stats(name)
        if qk_kind is None:
            continue
        num_heads = layout.heads_for(qk_kind)
        if not _is_rope_qk_param_for_stats(name, param, num_heads, head_dim):
            continue

        data = param.detach().float()
        if param.ndim == 2:
            data_heads = data.reshape(num_heads, head_dim, -1)
        else:
            data_heads = data.reshape(num_heads, head_dim, -1)

        if args.pa_rope_pairing == "llama":
            x = data_heads[:, : head_dim // 2, :]
            y = data_heads[:, head_dim // 2 :, :]
        else:
            x = data_heads[:, 0::2, :]
            y = data_heads[:, 1::2, :]

        radius_sq = x.square() + y.square()
        sample = _sample_flat_cpu_for_stats(radius_sq, max_samples_per_tensor)
        radius_samples.append(sample)
        if qk_kind == "q":
            radius_samples_by_kind["q"].append(sample)
        elif qk_kind == "k":
            radius_samples_by_kind["k"].append(sample)

    radius_samples = [sample for sample in radius_samples if sample.numel() > 0]
    if not radius_samples:
        return {}

    radius_sq = torch.cat(radius_samples).float()
    quantile_probs = torch.tensor([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    quantiles = torch.quantile(radius_sq, quantile_probs)
    stats = {
        "pa/radius_sq_mean": radius_sq.mean().item(),
        "pa/radius_sq_min": radius_sq.min().item(),
        "pa/radius_sq_max": radius_sq.max().item(),
    }
    for suffix, value in zip(["p01", "p05", "p25", "p50", "p75", "p95", "p99"], quantiles):
        stats[f"pa/radius_sq_{suffix}"] = value.item()

    for kind, samples in radius_samples_by_kind.items():
        samples = [sample for sample in samples if sample.numel() > 0]
        if not samples:
            continue
        kind_radius_sq = torch.cat(samples).float()
        kind_quantiles = torch.quantile(kind_radius_sq, quantile_probs)
        prefixes = [f"pa/{kind}"]
        if str(getattr(args, "optimizer", "")).lower() == "pa_muon":
            prefixes.append(f"pa_muon/{kind}")
        for prefix in prefixes:
            stats[f"{prefix}/radius_sq_mean"] = kind_radius_sq.mean().item()
            stats[f"{prefix}/radius_sq_min"] = kind_radius_sq.min().item()
            stats[f"{prefix}/radius_sq_max"] = kind_radius_sq.max().item()
            for suffix, value in zip(
                ["p01", "p05", "p25", "p50", "p75", "p95", "p99"],
                kind_quantiles,
            ):
                stats[f"{prefix}/radius_sq_{suffix}"] = value.item()
    return stats


def configure_hf_endpoint(endpoint=None):
    try:
        endpoint = configure_hf_mirror(endpoint, verbose=False)
    except Exception as exc:
        logger.warning(f"Could not configure Hugging Face mirror endpoint: {exc}")
        endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or "").rstrip("/")
        if not endpoint:
            return None
        os.environ["HF_ENDPOINT"] = endpoint
        os.environ["HUGGINGFACE_HUB_BASE_URL"] = endpoint

    if endpoint is None:
        return None
    try:
        if hasattr(datasets.config, "HF_ENDPOINT"):
            datasets.config.HF_ENDPOINT = endpoint
    except Exception as exc:
        logger.warning(f"Could not update datasets endpoint: {exc}")

    return endpoint


def hf_download_config(endpoint=None):
    download_config = datasets.DownloadConfig()
    configure_hf_endpoint(endpoint)
    return download_config


def mirror_c4_urls(split, endpoint, revision=C4_PINNED_REVISION):
    if not endpoint:
        return None

    shard_info = {
        "train": ("c4-train", 1024),
        "validation": ("c4-validation", 8),
    }
    file_prefix, shard_count = shard_info[split]
    logger.info(
        f"Using deterministic allenai/c4 {split} shard URLs from mirror endpoint: {endpoint}"
    )
    return [
        f"{endpoint}/datasets/allenai/c4/resolve/{revision}/en/"
        f"{file_prefix}.{str(index).zfill(5)}-of-{str(shard_count).zfill(5)}.json.gz"
        for index in range(shard_count)
    ]


def load_c4_split(split, endpoint=None, revision=C4_PINNED_REVISION):
    endpoint = configure_hf_endpoint(endpoint)
    if endpoint:
        logger.info(
            "Using Hugging Face datasets streaming loader for allenai/c4 "
            f"revision={revision} via endpoint={endpoint}"
        )
    else:
        logger.info(
            f"Loading allenai/c4 {split} split at revision={revision} "
            "from the default Hugging Face endpoint"
        )

    return datasets.load_dataset(
        "allenai/c4",
        "en",
        split=split,
        streaming=True,
        revision=revision,
        download_config=hf_download_config(endpoint),
    )


def c4_remove_columns(dataset):
    default_columns = ["text", "timestamp", "url"]
    column_names = getattr(dataset, "column_names", None)
    if isinstance(column_names, dict):
        column_names = column_names.get("train") or column_names.get("validation")
    if column_names:
        return [name for name in default_columns if name in column_names]
    return default_columns


def prepare_causal_lm_labels(batch, pad_idx=None):
    """Build labels without confusing a real EOS token with padding.

    Qwen3 uses the same token ID for EOS and padding.  ``attention_mask`` is
    therefore authoritative whenever it is present; the token-ID fallback is
    retained only for older callers that do not provide a mask.
    """

    labels = batch["input_ids"].clone()
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        valid_input_mask = attention_mask.to(dtype=torch.bool)
        labels.masked_fill_(~valid_input_mask, -100)
        input_token_count = valid_input_mask.sum()
    elif pad_idx is not None:
        valid_input_mask = batch["input_ids"].ne(pad_idx)
        labels.masked_fill_(~valid_input_mask, -100)
        input_token_count = valid_input_mask.sum()
    else:
        input_token_count = torch.tensor(
            batch["input_ids"].numel(),
            device=batch["input_ids"].device,
            dtype=torch.long,
        )

    target_token_count = labels[..., 1:].ne(-100).sum()
    return labels, input_token_count, target_token_count




class SyntheticTokenDataset(torch.utils.data.IterableDataset):
    """Random token batches for offline DDP smoke tests."""

    def __init__(self, batch_size, max_length, vocab_size, pad_token_id, seed):
        super().__init__()
        self.batch_size = batch_size
        self.max_length = max_length
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.seed = seed

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        generator = torch.Generator()
        generator.manual_seed(self.seed + worker_id)

        low = 2 if self.vocab_size > 2 else 0
        while True:
            input_ids = torch.randint(
                low=low,
                high=self.vocab_size,
                size=(self.batch_size, self.max_length),
                generator=generator,
                dtype=torch.long,
            )
            attention_mask = torch.ones_like(input_ids)
            yield {"input_ids": input_ids, "attention_mask": attention_mask}


class RemoteJsonGzipTextIterable:
    def __init__(
        self,
        urls,
        rank=0,
        world_size=1,
        timeout=300,
        max_retries=10,
        shuffle_buffer_size=0,
        shuffle_seed=42,
        shard_shuffle=False,
        shard_offset=0,
    ):
        urls = list(urls)
        if shard_shuffle:
            rng = random.Random(shuffle_seed)
            rng.shuffle(urls)
        if urls and shard_offset:
            offset = shard_offset % len(urls)
            urls = urls[offset:] + urls[:offset]

        self.urls = urls[rank::world_size]
        self.timeout = timeout
        self.max_retries = max_retries
        self.shuffle_buffer_size = int(shuffle_buffer_size)
        self.shuffle_seed = int(shuffle_seed)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            urls = self.urls
            worker_id = 0
        else:
            worker_id = worker_info.id
            urls = self.urls[worker_info.id::worker_info.num_workers]

        records = self._iter_records(urls)
        if self.shuffle_buffer_size and self.shuffle_buffer_size > 1:
            yield from self._buffer_shuffle(records, self.shuffle_seed + worker_id)
        else:
            yield from records

    def _iter_records(self, urls):
        for url in urls:
            for attempt in range(1, self.max_retries + 1):
                yielded_records = 0
                try:
                    logger.info(
                        f"Streaming C4 shard directly: {url}"
                        f" (attempt {attempt}/{self.max_retries})"
                    )
                    request = urllib.request.Request(
                        url,
                        headers={"User-Agent": "pa-adam-c4-stream/1.0"},
                    )
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        with gzip.GzipFile(fileobj=response) as gz_file:
                            for raw_line in gz_file:
                                if not raw_line:
                                    continue
                                record = json.loads(raw_line.decode("utf-8"))
                                text = record.get("text", "")
                                if text:
                                    yielded_records += 1
                                    yield {
                                        "text": text,
                                        "timestamp": record.get("timestamp", ""),
                                        "url": record.get("url", ""),
                                    }
                    if yielded_records == 0:
                        raise RuntimeError(
                            "C4 shard stream completed without any non-empty text "
                            f"records: {url}"
                        )
                    break
                except Exception as exc:
                    if yielded_records:
                        raise RuntimeError(
                            "Direct C4 mirror stream failed after records had already "
                            f"been yielded from a shard; refusing to restart it and "
                            f"duplicate data: shard={url}, yielded={yielded_records}"
                        ) from exc
                    if attempt == self.max_retries:
                        raise RuntimeError(
                            f"C4 shard stream failed before yielding data after "
                            f"{self.max_retries} attempts; refusing to skip shard: {url}"
                        ) from exc
                    sleep_seconds = min(60, 2 ** (attempt - 1))
                    logger.warning(
                        f"C4 shard stream failed: {exc}. "
                        f"Retrying in {sleep_seconds}s."
                    )
                    time.sleep(sleep_seconds)

    def _buffer_shuffle(self, records, seed):
        rng = random.Random(seed)
        buffer = []
        for record in records:
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(record)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = record

        rng.shuffle(buffer)
        yield from buffer



@torch.no_grad()
def evaluate_model(
    model, preprocess_batched, pad_idx, global_rank, world_size, device, batch_size, args
):
    _time = time.time()
    was_training = model.training
    model.eval()

    if not args.hf_dataset:
        logger.info("Using manifest-backed local C4 stream for validation")
        val_data, local_metadata = load_local_c4_split(
            datasets,
            dataset_root=args.dataset_path,
            manifest_path=args.dataset_manifest,
            split="validation",
            expected_revision=args.dataset_revision,
        )
        for key, value in local_metadata.items():
            setattr(args, key, value)
    else:
        val_data = load_c4_split(
            "validation", args.hf_endpoint, revision=args.dataset_revision
        )
    val_data = val_data.shuffle(
        seed=args.eval_seed,
        buffer_size=args.shuffle_buffer_size,
    )
    logger.info(f"Loaded validation dataset in {time.time() - _time:.2f} seconds")

    if not args.single_gpu:
        val_data = datasets.distributed.split_dataset_by_node(
            val_data, rank=global_rank, world_size=world_size
        )

    val_data_mapped = val_data.map(
        preprocess_batched,
        batched=True,
        remove_columns=c4_remove_columns(val_data),
    )
    val_data_mapped.batch = lambda batch_size: training_utils.batch_fn(
        val_data_mapped, batch_size
    )

    target_eval_tokens = args.target_eval_tokens
    evaluated_on_tokens = 0
    total_loss = torch.tensor(0.0, device=device)
    total_tokens = torch.tensor(0.0, device=device)
    logger.info(f"Eval set prepared in {time.time() - _time:.2f} seconds")

    for batch in val_data_mapped.batch(batch_size=batch_size):
        batch = {k: v.to(device) for k, v in batch.items()}
        labels, _, target_token_count = prepare_causal_lm_labels(batch, pad_idx)
        token_count = int(target_token_count.item())
        if token_count == 0:
            continue

        loss = model(**batch, labels=labels).loss
        total_loss += loss.detach() * token_count
        total_tokens += token_count

        evaluated_on_tokens += token_count * world_size
        if evaluated_on_tokens >= target_eval_tokens:
            break

    if world_size > 1:
        gathered_losses = [torch.zeros_like(total_loss) for _ in range(world_size)]
        gathered_tokens = [torch.zeros_like(total_tokens) for _ in range(world_size)]
        dist.all_gather(gathered_losses, total_loss)
        dist.all_gather(gathered_tokens, total_tokens)
        total_loss = sum(gathered_losses)
        total_tokens = sum(gathered_tokens)

    eval_loss = (total_loss / total_tokens.clamp_min(1.0)).item()
    evaluated_on_tokens = int(total_tokens.item())

    logger.info(
        f"C4 datasets validation eval finished in {time.time() - _time:.2f}s, "
        f"tokens={evaluated_on_tokens}, loss={eval_loss:.6f}"
    )

    if was_training:
        model.train()

    return eval_loss, evaluated_on_tokens


@torch.no_grad()
def evaluate_text_stream_model(
    model,
    text_stream,
    tokenizer,
    pad_idx,
    global_rank,
    world_size,
    device,
    batch_size,
    max_length,
    target_eval_tokens,
):
    _time = time.time()
    was_training = model.training
    model.eval()

    dataset = PreprocessedIterableDataset(
        text_stream,
        tokenizer,
        batch_size=batch_size,
        max_length=max_length,
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=0)

    total_loss = torch.tensor(0.0, device=device)
    total_tokens = torch.tensor(0.0, device=device)
    evaluated_on_tokens = 0

    logger.info(
        f"Direct C4 validation eval started: batch_size={batch_size}, "
        f"target_eval_tokens={target_eval_tokens}"
    )

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels, _, target_token_count = prepare_causal_lm_labels(batch, pad_idx)
        token_count = int(target_token_count.item())
        if token_count == 0:
            continue

        loss = model(**batch, labels=labels).loss
        total_loss += loss.detach() * token_count
        total_tokens += token_count
        evaluated_on_tokens += token_count * world_size

        if evaluated_on_tokens >= target_eval_tokens:
            break

    if world_size > 1:
        gathered_losses = [torch.zeros_like(total_loss) for _ in range(world_size)]
        gathered_tokens = [torch.zeros_like(total_tokens) for _ in range(world_size)]
        dist.all_gather(gathered_losses, total_loss)
        dist.all_gather(gathered_tokens, total_tokens)
        total_loss = sum(gathered_losses)
        total_tokens = sum(gathered_tokens)

    eval_loss = (total_loss / total_tokens.clamp_min(1.0)).item()
    evaluated_on_tokens = int(total_tokens.item())
    logger.info(
        f"Direct C4 validation eval finished in {time.time() - _time:.2f}s, "
        f"tokens={evaluated_on_tokens}, loss={eval_loss:.6f}"
    )

    if was_training:
        model.train()

    return eval_loss, evaluated_on_tokens


def evaluate_current_model(
    *,
    model,
    tokenizer,
    preprocess_batched,
    pad_idx,
    global_rank,
    world_size,
    device,
    args,
    direct_mirror_c4,
):
    eval_batch_size = args.eval_batch_size or min(args.batch_size, 8)
    if direct_mirror_c4:
        val_urls = mirror_c4_urls(
            "validation", args.hf_endpoint, revision=args.dataset_revision
        )
        val_data = RemoteJsonGzipTextIterable(
            val_urls,
            rank=global_rank,
            world_size=world_size,
            shuffle_buffer_size=args.shuffle_buffer_size,
            shuffle_seed=args.eval_seed,
            shard_shuffle=False,
            shard_offset=0,
        )
        return evaluate_text_stream_model(
            model,
            val_data,
            tokenizer,
            pad_idx,
            global_rank,
            world_size,
            device,
            eval_batch_size,
            args.max_length,
            args.target_eval_tokens,
        )

    return evaluate_model(
        model,
        preprocess_batched,
        pad_idx,
        global_rank,
        world_size,
        device,
        eval_batch_size,
        args,
    )


def _canonical_optimizer_name(name):
    normalized = str(name).lower()
    aliases = {
        "position_adam": "pa_adam",
        "position_aware_adam": "pa_adam",
        "position_adamw": "pa_adamw",
        "position_aware_adamw": "pa_adamw",
    }
    return aliases.get(normalized, normalized)


def _optimizer_checkpoint_version(optimizer):
    for attribute in (
        "CHECKPOINT_VERSION",
        "OPTIMIZER_VERSION",
        "STATE_VERSION",
        "optimizer_state_version",
        "checkpoint_version",
    ):
        if hasattr(optimizer, attribute):
            version = getattr(optimizer, attribute)
            return version() if callable(version) else version
    return 1


def _optimizer_state_is_rank_sharded(optimizer):
    marker = getattr(optimizer, "distributed_state_dict_is_sharded", False)
    return bool(marker() if callable(marker) else marker)


def _optimizer_state_shard_name(rank):
    return f"optimizer_state_rank_{int(rank)}.pt"


def _load_rank_sharded_optimizer_state(
    checkpoint_directory,
    optimizer_checkpoint,
    *,
    global_rank,
    world_size,
):
    if not optimizer_checkpoint.get("optimizer_state_sharded", False):
        saved_name = _canonical_optimizer_name(
            optimizer_checkpoint.get("optimizer_name", "")
        )
        saved_config = optimizer_checkpoint.get("config") or {}
        if (
            int(world_size) > 1
            and saved_name == "muon"
            and isinstance(saved_config, dict)
            and saved_config.get("muon_implementation", "local") == "local"
        ):
            raise ValueError(
                "Legacy multi-rank local-Muon checkpoints contain only rank "
                "0's owned matrix momentum in optimizer.pt. A faithful full "
                "resume is impossible without rank shards; use "
                "--resume_model_only or a rank_sharded_optimizer_v1 checkpoint."
            )
        return optimizer_checkpoint["optimizer"]
    checkpoint_world_size = int(
        optimizer_checkpoint.get("optimizer_state_world_size", 0)
    )
    if checkpoint_world_size != int(world_size):
        raise ValueError(
            "Rank-sharded optimizer state requires the same world size on "
            "resume: checkpoint="
            f"{checkpoint_world_size}, current={world_size}. Use "
            "--resume_model_only to change world size."
        )
    shard_name = _optimizer_state_shard_name(global_rank)
    declared_files = optimizer_checkpoint.get("optimizer_state_files") or []
    if shard_name not in declared_files:
        raise ValueError(
            f"Rank {global_rank} optimizer shard is not declared by optimizer.pt: "
            f"{shard_name}"
        )
    shard_path = os.path.join(checkpoint_directory, shard_name)
    if not os.path.isfile(shard_path):
        raise ValueError(f"Missing rank-sharded optimizer state: {shard_path}")
    shard = torch.load(shard_path, map_location="cpu")
    if (
        not isinstance(shard, dict)
        or shard.get("format") != "rank_sharded_optimizer_v1"
        or int(shard.get("rank", -1)) != int(global_rank)
        or int(shard.get("world_size", -1)) != int(world_size)
        or shard.get("optimizer_name") != optimizer_checkpoint.get("optimizer_name")
        or shard.get("optimizer_version")
        != optimizer_checkpoint.get("optimizer_version")
        or int(shard.get("update_step", -1))
        != int(optimizer_checkpoint.get("update_step", -2))
        or int(shard.get("global_step", -1))
        != int(optimizer_checkpoint.get("global_step", -2))
        or "optimizer" not in shard
    ):
        raise ValueError(f"Invalid or mixed-generation optimizer shard: {shard_path}")
    return shard["optimizer"]


def _capture_rng_state():
    numpy_state = np.random.get_state()
    state = {
        "torch_cpu": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            # Keep NumPy's uint32 MT19937 state independent of PyTorch storage
            # serialization.  Some HIP vendor builds can construct
            # torch.uint32 tensors but cannot serialize that dtype with
            # torch.save().  A short list of Python ints is portable and exact.
            "state": numpy_state[1].tolist(),
            "state_dtype": str(numpy_state[1].dtype),
            "format_version": 2,
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
    }
    if torch.cuda.is_available():
        state["torch_cuda_current_device"] = torch.cuda.get_rng_state()
    return state


def _restore_rng_state(state):
    if not isinstance(state, dict):
        return False
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and "torch_cuda_current_device" in state:
        torch.cuda.set_rng_state(state["torch_cuda_current_device"].cpu())
    if "python" in state:
        random.setstate(state["python"])
    numpy_state = state.get("numpy")
    if isinstance(numpy_state, dict):
        raw_numpy_state = numpy_state["state"]
        if torch.is_tensor(raw_numpy_state):
            # Backward compatibility with checkpoints written before the
            # portable list representation was introduced.
            raw_numpy_state = raw_numpy_state.cpu().numpy()
        numpy_rng_array = np.asarray(raw_numpy_state, dtype=np.uint32)
        np.random.set_state(
            (
                numpy_state["bit_generator"],
                numpy_rng_array,
                int(numpy_state["position"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            )
        )
    return True


def _load_checkpoint_rng_state(
    checkpoint_directory,
    optimizer_checkpoint,
    *,
    global_rank,
    world_size,
):
    """Load this rank's RNG stream when a synchronized DDP snapshot exists."""

    checkpoint_world_size = int(optimizer_checkpoint.get("rng_world_size", 0))
    if checkpoint_world_size and checkpoint_world_size != int(world_size):
        raise ValueError(
            "Exact RNG restoration requires the checkpoint world size to match: "
            f"checkpoint={checkpoint_world_size}, current={world_size}. Use "
            "--resume_model_only when changing world size."
        )
    if optimizer_checkpoint.get("rng_state_per_rank", False):
        rank_rng_path = os.path.join(
            checkpoint_directory,
            f"rng_state_rank_{global_rank}.pt",
        )
        if not os.path.isfile(rank_rng_path):
            raise FileNotFoundError(
                f"Checkpoint declares per-rank RNG state, but {rank_rng_path} is missing. "
                "Use --resume_model_only or a complete update-boundary checkpoint."
            )
        return torch.load(rank_rng_path, map_location="cpu")
    rng_state = optimizer_checkpoint.get("rng_state")
    if int(world_size) > 1 and rng_state is not None:
        logger.warning(
            "This legacy checkpoint has only rank-0 RNG state; DDP stochastic "
            "streams cannot be restored exactly on every rank."
        )
    return rng_state


def _read_checkpoint_completion(checkpoint_directory):
    incomplete_path = os.path.join(checkpoint_directory, "checkpoint_incomplete.json")
    if os.path.isfile(incomplete_path):
        raise ValueError(
            f"Checkpoint save did not finish; incomplete marker exists: {incomplete_path}"
        )
    completion_path = os.path.join(checkpoint_directory, "checkpoint_complete.json")
    if not os.path.isfile(completion_path):
        return None
    try:
        with open(completion_path) as handle:
            metadata = json.load(handle)
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid checkpoint completion marker {completion_path}: {exc}") from exc
    if (
        not isinstance(metadata, dict)
        or metadata.get("complete") is not True
        or metadata.get("format_version") not in {1, 2}
    ):
        raise ValueError(f"Invalid checkpoint completion marker {completion_path}")
    if metadata.get("optimizer_state_sharded", False):
        world_size = int(metadata.get("optimizer_state_world_size", 0))
        expected = [
            _optimizer_state_shard_name(rank) for rank in range(world_size)
        ]
        if (
            metadata.get("format_version") != 2
            or world_size <= 1
            or metadata.get("optimizer_state_format")
            != "rank_sharded_optimizer_v1"
            or metadata.get("optimizer_state_files") != expected
        ):
            raise ValueError(
                f"Invalid rank-sharded optimizer metadata in {completion_path}"
            )
        missing = [
            name
            for name in expected
            if not os.path.isfile(os.path.join(checkpoint_directory, name))
        ]
        if missing:
            raise ValueError(
                "Checkpoint completion marker references missing optimizer "
                f"shards: {missing}"
            )
    return metadata


def _validate_checkpoint_file_consistency(
    optimizer_checkpoint,
    training_state,
    completion_metadata,
):
    """Reject mixed-generation or partially published checkpoint files."""

    comparable_keys = (
        "global_step",
        "update_step",
        "tokens_seen",
        "tokens_seen_before",
        "resume_safe",
        "gradient_accumulation_phase",
        "optimizer_state_sharded",
        "optimizer_state_format",
        "optimizer_state_world_size",
        "optimizer_state_files",
    )
    mismatches = []
    for key in comparable_keys:
        if key in optimizer_checkpoint and key in training_state:
            if optimizer_checkpoint[key] != training_state[key]:
                mismatches.append(
                    f"{key}: optimizer.pt={optimizer_checkpoint[key]!r}, "
                    f"training_state.json={training_state[key]!r}"
                )
    training_optimizer = training_state.get("optimizer_name")
    saved_optimizer = optimizer_checkpoint.get("optimizer_name")
    if training_optimizer is not None and training_optimizer != saved_optimizer:
        mismatches.append(
            f"optimizer_name: training_state.json={training_optimizer!r}, "
            f"optimizer.pt={saved_optimizer!r}"
        )
    if completion_metadata is not None:
        for key in comparable_keys:
            if key in completion_metadata and key in optimizer_checkpoint:
                if completion_metadata[key] != optimizer_checkpoint[key]:
                    mismatches.append(
                        f"{key}: marker={completion_metadata[key]!r}, "
                        f"optimizer.pt={optimizer_checkpoint[key]!r}"
                    )
        marker_optimizer = completion_metadata.get("optimizer_name")
        if marker_optimizer is not None and marker_optimizer != saved_optimizer:
            mismatches.append(
                f"optimizer_name: marker={marker_optimizer!r}, "
                f"optimizer.pt={saved_optimizer!r}"
            )
    if mismatches:
        raise ValueError(
            "Checkpoint files are from different or incomplete save generations: "
            + "; ".join(mismatches)
        )


def _wandb_resume_kwargs(args):
    if args.continue_from is None or getattr(args, "resume_model_only", False):
        return {}
    candidates = [
        os.path.join(args.continue_from, "wandb.json"),
        os.path.join(os.path.dirname(os.path.abspath(args.continue_from)), "wandb.json"),
    ]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path) as handle:
                metadata = json.load(handle)
            if not isinstance(metadata, dict):
                logger.warning(f"Ignoring non-object W&B resume metadata in {path}")
                continue
            wandb_id = metadata.get("wandb_id")
            wandb_step_metric = metadata.get("wandb_step_metric")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logger.warning(f"Could not read W&B resume metadata from {path}: {exc}")
            continue
        if wandb_id:
            if wandb_step_metric != "update_step":
                logger.warning(
                    "Checkpoint W&B history used the legacy microstep axis; starting a "
                    "new W&B run so optimizer-update steps remain monotonic."
                )
                return {}
            return {"id": str(wandb_id), "resume": "allow"}
    return {}


def _validate_optimizer_checkpoint(optimizer_checkpoint, optimizer, args):
    saved_config = optimizer_checkpoint.get("config") or {}
    saved_config = saved_config if isinstance(saved_config, dict) else {}
    saved_name = optimizer_checkpoint.get("optimizer_name")
    if saved_name is None:
        saved_name = saved_config.get("optimizer")

    current_name = _canonical_optimizer_name(args.optimizer)
    saved_name = None if saved_name is None else _canonical_optimizer_name(saved_name)
    pa_optimizer_names = {"pa_adam", "pa_adamw", "pa_muon"}
    if current_name in pa_optimizer_names and saved_name != current_name:
        raise ValueError(
            f"Cannot restore {current_name!r} optimizer state from checkpoint optimizer "
            f"{saved_name or 'unknown'!r}. Use --resume_model_only to load model weights only."
        )
    if saved_name in pa_optimizer_names and current_name != saved_name:
        raise ValueError(
            f"Cannot restore checkpoint optimizer {saved_name!r} into {current_name!r}. "
            "Use --resume_model_only to load model weights only."
        )
    if (
        current_name not in pa_optimizer_names
        and saved_name is not None
        and saved_name != current_name
    ):
        raise ValueError(
            f"Cannot restore checkpoint optimizer {saved_name!r} into {current_name!r}. "
            "Use --resume_model_only to load model weights only."
        )

    if current_name in pa_optimizer_names and saved_name == current_name:
        saved_apply_to = saved_config.get("pa_apply_to", "qk")
        if saved_apply_to != args.pa_apply_to:
            raise ValueError(
                "Full resume cannot change the PA application target: "
                f"checkpoint={saved_apply_to!r}, current={args.pa_apply_to!r}. "
                "Use the saved setting or --resume_model_only."
            )
        saved_optimizer_state = optimizer_checkpoint.get("optimizer") or {}
        saved_param_groups = (
            saved_optimizer_state.get("param_groups", [])
            if isinstance(saved_optimizer_state, dict)
            else []
        )
        state_apply_targets = {
            group["pa_apply_to"]
            for group in saved_param_groups
            if (
                isinstance(group, dict)
                and "pa_apply_to" in group
                and (
                    current_name != "pa_muon"
                    or group.get("optimizer_kind") == "pa_muon_qk"
                )
            )
        }
        if state_apply_targets and state_apply_targets != {saved_apply_to}:
            raise ValueError(
                "Checkpoint run config and optimizer groups disagree on pa_apply_to: "
                f"config={saved_apply_to!r}, groups={sorted(state_apply_targets)}."
            )
        if current_name == "pa_muon":
            saved_decay_order = saved_config.get(
                "pa_muon_decay_order", "pa_then_decay"
            )
            if saved_decay_order != args.pa_muon_decay_order:
                raise ValueError(
                    "Full resume cannot change the PA-Muon decay order: "
                    f"checkpoint={saved_decay_order!r}, "
                    f"current={args.pa_muon_decay_order!r}. "
                    "Use the saved setting or --resume_model_only."
                )
            state_decay_orders = {
                group["pa_muon_decay_order"]
                for group in saved_param_groups
                if (
                    isinstance(group, dict)
                    and group.get("optimizer_kind") == "pa_muon_qk"
                    and "pa_muon_decay_order" in group
                )
            }
            if state_decay_orders and state_decay_orders != {saved_decay_order}:
                raise ValueError(
                    "Checkpoint run config and optimizer groups disagree on "
                    "pa_muon_decay_order: "
                    f"config={saved_decay_order!r}, "
                    f"groups={sorted(state_decay_orders)}."
                )

            # Newton--Schulz precision changes the actual Muon kernel.  Older
            # PA-Muon checkpoints predate this metadata and therefore used the
            # historical BF16 default.  Never allow load_state_dict() to
            # silently replace an explicitly requested FP32 kernel with that
            # saved BF16 behavior.
            requested_ns_compute_dtype = getattr(
                args,
                "pa_muon_ns_compute_dtype",
                getattr(optimizer, "ns_compute_dtype_name", "bfloat16"),
            )
            requested_ns_compute_dtype = str(requested_ns_compute_dtype).lower()
            state_ns_compute_dtypes = {
                str(group.get("ns_compute_dtype", "bfloat16")).lower()
                for group in saved_param_groups
                if (
                    isinstance(group, dict)
                    and group.get("optimizer_kind")
                    in {"pa_muon_qk", "muon_matrix"}
                )
            }
            if len(state_ns_compute_dtypes) > 1:
                raise ValueError(
                    "Checkpoint PA-Muon matrix groups disagree on Newton--Schulz "
                    f"compute dtype: {sorted(state_ns_compute_dtypes)}."
                )
            saved_ns_compute_dtype = str(
                saved_config.get(
                    "pa_muon_ns_compute_dtype",
                    next(iter(state_ns_compute_dtypes), "bfloat16"),
                )
            ).lower()
            if state_ns_compute_dtypes and state_ns_compute_dtypes != {
                saved_ns_compute_dtype
            }:
                raise ValueError(
                    "Checkpoint run config and optimizer groups disagree on "
                    "pa_muon_ns_compute_dtype: "
                    f"config={saved_ns_compute_dtype!r}, "
                    f"groups={sorted(state_ns_compute_dtypes)}."
                )
            if saved_ns_compute_dtype != requested_ns_compute_dtype:
                raise ValueError(
                    "Full resume cannot change PA-Muon Newton--Schulz compute "
                    f"dtype: checkpoint={saved_ns_compute_dtype!r}, "
                    f"current={requested_ns_compute_dtype!r}. Use the saved "
                    "setting or --resume_model_only."
                )
        if current_name == "pa_adamw":
            saved_decay_order = saved_config.get(
                "pa_adamw_decay_order", "decay_then_pa"
            )
            if saved_decay_order != args.pa_adamw_decay_order:
                raise ValueError(
                    "Full resume cannot change the PA-AdamW decay order: "
                    f"checkpoint={saved_decay_order!r}, "
                    f"current={args.pa_adamw_decay_order!r}. "
                    "Use the saved setting or --resume_model_only."
                )
            eligible_state_groups = [
                group
                for group in saved_param_groups
                if isinstance(group, dict)
                and group.get("position_aware", False)
            ]
            if "pa_adamw_decay_order" in saved_config:
                missing_order_groups = [
                    index
                    for index, group in enumerate(eligible_state_groups)
                    if "pa_adamw_decay_order" not in group
                ]
                if missing_order_groups:
                    raise ValueError(
                        "PA-AdamW checkpoint config records a decay order but "
                        "position-aware optimizer groups are missing "
                        "pa_adamw_decay_order metadata at indices "
                        f"{missing_order_groups}. Refusing an ambiguous resume."
                    )
            state_decay_orders = {
                group["pa_adamw_decay_order"]
                for group in eligible_state_groups
                if "pa_adamw_decay_order" in group
            }
            if state_decay_orders and state_decay_orders != {saved_decay_order}:
                raise ValueError(
                    "Checkpoint run config and optimizer groups disagree on "
                    "pa_adamw_decay_order: "
                    f"config={saved_decay_order!r}, "
                    f"groups={sorted(state_decay_orders)}."
                )

        # Optimizer.load_state_dict() restores the saved param-group math.  If
        # the CLI differs, training would silently use the old optimizer
        # settings while W&B/run_config advertises the new ones.  Score-metric
        # fields also control model-side instrumentation outside the optimizer,
        # so require an exact semantic match for full resume.
        pa_semantic_fields = (
            "lr",
            "adam_beta_1",
            "adam_beta_2",
            "weight_decay",
            "pa_rope_base",
            "pa_rope_pairing",
            "pa_lambda_map",
            "pa_lambda_min",
            "pa_lambda_max",
            "pa_lambda_permutation",
            "pa_lambda_permutation_seed",
            "pa_position_kappa",
            "pa_position_offsets",
            "pa_position_weights",
            "pa_position_logcomp_match",
            "pa_position_mean_reference_map",
            "pa_position_mean_tolerance",
            "pa_precondition_scope",
            "pa_update_mode",
            "pa_tau_ratio",
            "pa_frequency_objective",
            "pa_frequency_strength",
            "pa_tangent_multiplier_high",
            "pa_tangent_multiplier_low",
            "pa_theta_clip",
            "pa_scale_clip",
            "pa_radius_eps",
            "pa_r_floor",
            "pa_r_hard_min",
            "pa_r_sqrt_eps",
            "pa_radial_lr_mult",
            "pa_angular_lr_mult",
            "pa_polar_warmup_steps",
            "pa_trust_region",
            "pa_preserve_direction",
            "pa_trust_radial_relative",
            "pa_trust_angular_max",
            "pa_independent_phi_clip",
            "pa_independent_radial_clip",
            "pa_transport_momentum",
            "pa_transport_second_moment",
            "pa_score_metric",
            "pa_lambda_metric",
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
        if current_name == "pa_muon":
            pa_semantic_fields += (
                "pa_muon_matrix_lr",
                "pa_muon_qk_lr",
                "pa_muon_nonmatrix_lr",
                "pa_muon_momentum",
                "pa_muon_nesterov",
                "pa_muon_ns_steps",
                "pa_muon_adjust_lr_fn",
                "pa_muon_eps",
                "pa_muon_adamw_eps",
                "pa_muon_decay_order",
            )
        if current_name == "pa_adamw":
            pa_semantic_fields += ("pa_adamw_decay_order",)
        # Preserve the historical semantics of checkpoints written before
        # permutation/scope metadata existed.
        pa_semantic_defaults = {
            "pa_lambda_permutation": "original",
            "pa_lambda_permutation_seed": 0,
            "pa_position_kappa": 16.0,
            "pa_position_offsets": [1, 2, 4, 8, 16, 32, 64, 128],
            "pa_position_weights": [0.125] * 8,
            "pa_position_logcomp_match": "range",
            "pa_position_mean_reference_map": "log_clip",
            "pa_position_mean_tolerance": 1e-12,
            "pa_precondition_scope": "angular",
            "pa_adamw_decay_order": "decay_then_pa",
        }
        semantic_mismatches = []
        for field in pa_semantic_fields:
            saved_field = "max_lr" if field == "lr" else field
            if not hasattr(args, field):
                continue
            if saved_field in saved_config:
                saved_value = saved_config[saved_field]
            elif field in pa_semantic_defaults:
                saved_value = pa_semantic_defaults[field]
            else:
                continue
            current_value = getattr(args, field)
            if field == "pa_position_offsets":
                saved_value = list(saved_value)
                current_value = list(current_value)
            elif field == "pa_position_weights":
                saved_weights = list(saved_value)
                current_weights = list(current_value)
                saved_weight_sum = math.fsum(float(value) for value in saved_weights)
                current_weight_sum = math.fsum(
                    float(value) for value in current_weights
                )
                if (
                    len(saved_weights) == len(current_weights)
                    and math.isfinite(saved_weight_sum)
                    and math.isfinite(current_weight_sum)
                    and saved_weight_sum > 0.0
                    and current_weight_sum > 0.0
                    and all(
                        math.isclose(
                            float(saved_weight) / saved_weight_sum,
                            float(current_weight) / current_weight_sum,
                            rel_tol=0.0,
                            abs_tol=1e-15,
                        )
                        for saved_weight, current_weight in zip(
                            saved_weights, current_weights
                        )
                    )
                ):
                    continue
                saved_value = saved_weights
                current_value = current_weights
            if saved_value != current_value:
                semantic_mismatches.append(
                    f"{field}: checkpoint={saved_value!r}, current={current_value!r}"
                )
        if semantic_mismatches:
            raise ValueError(
                "Full resume requires matching PA optimizer semantics: "
                + "; ".join(semantic_mismatches)
                + ". Use the saved settings or --resume_model_only."
            )
    elif current_name in {"adamw", "muon"} and saved_name == current_name:
        baseline_semantic_fields = (
            "lr",
            "adam_beta_1",
            "adam_beta_2",
            "weight_decay",
        )
        if current_name == "muon":
            baseline_semantic_fields += (
                "momentum",
                "adam_lr",
                "muon_adamw_eps",
                "muon_implementation",
            )
        semantic_mismatches = []
        for field in baseline_semantic_fields:
            saved_field = "max_lr" if field == "lr" else field
            if saved_field not in saved_config or not hasattr(args, field):
                continue
            saved_value = saved_config[saved_field]
            current_value = getattr(args, field)
            if saved_value != current_value:
                semantic_mismatches.append(
                    f"{field}: checkpoint={saved_value!r}, current={current_value!r}"
                )
        if semantic_mismatches:
            raise ValueError(
                "Full resume requires matching baseline optimizer semantics: "
                + "; ".join(semantic_mismatches)
                + ". Use the saved settings or --resume_model_only."
            )
    if optimizer_checkpoint.get("resume_safe", True) is False:
        phase = optimizer_checkpoint.get("gradient_accumulation_phase", "unknown")
        reason = str(optimizer_checkpoint.get("reason", ""))
        audited_data_error = (
            getattr(args, "allow_audited_data_error_resume", False)
            and phase == 0
            and reason.startswith("uncaught_exception:")
            and (
                "HfHubHTTPError:429 Client Error: Too Many Requests" in reason
                or "ChunkedEncodingError:Response ended prematurely" in reason
            )
        )
        if not audited_data_error:
            raise ValueError(
                "This checkpoint is not a consistent optimizer-update-boundary snapshot "
                f"(gradient_accumulation_phase={phase!r}). A signal may have interrupted a "
                "partially applied optimizer step, so neither full resume nor "
                "--resume_model_only is safe. Resume from the latest regular/update-boundary "
                "checkpoint instead."
            )
        logger.warning(
            "Using an audited emergency checkpoint saved after a remote-data "
            f"failure at gradient_accumulation_phase={phase}."
        )
    phase = optimizer_checkpoint.get("gradient_accumulation_phase")
    if optimizer_checkpoint.get("resume_safe", True) and phase not in (None, 0):
        raise ValueError(
            "Checkpoint metadata is inconsistent: resume_safe=True but "
            f"gradient_accumulation_phase={phase!r}."
        )
    if current_name == "pa_muon":
        saved_version = optimizer_checkpoint.get("optimizer_version")
        current_version = _optimizer_checkpoint_version(optimizer)
        if saved_version is None:
            raise ValueError(
                "PA-Muon checkpoint is missing optimizer_version. Use "
                "--resume_model_only to reinitialize optimizer state."
            )
        compatible_versions = getattr(
            optimizer,
            "COMPATIBLE_CHECKPOINT_VERSIONS",
            (current_version,),
        )
        compatible_versions = {str(version) for version in compatible_versions}
        if str(saved_version) not in compatible_versions:
            raise ValueError(
                "Incompatible PA-Muon optimizer checkpoint version: "
                f"checkpoint={saved_version!r}, current={current_version!r}. "
                "Use --resume_model_only to reinitialize optimizer state."
            )

    # Param-group math is restored from optimizer.state_dict(). These settings
    # control the scheduler, data stream, precision, or clipping outside the
    # optimizer and must match for a faithful full continuation.
    exact_resume_fields = (
        "scheduler",
        "num_training_steps",
        "warmup_steps",
        "min_lr_ratio",
        "gradient_accumulation",
        "batch_size",
        "total_batch_size",
        "max_length",
        "seed",
        "eval_seed",
        "dtype",
        "workers",
        "synthetic_dataset",
        "hf_dataset",
        "hf_streaming_loader",
        "require_hf_mirror",
        "dataset_revision",
        "dataset_resolved_revision",
        "dataset_manifest_sha256",
        "tokenizer_revision",
        "tokenizer_repo_id",
        "tokenizer_resolved_revision",
        "tokenizer_manifest_sha256",
        "tokenizer_vocab_size",
        "tokenizer_max_token_id",
        "tokenizer_pad_token_id",
        "tokenizer_eos_token_id",
        "tokenizer_padding_side",
        "tokenizer_truncation_side",
        "model_config_file_sha256",
        "model_config_resolved_sha256",
        "training_model_config_sha256",
        "model_type_resolved",
        "model_query_heads",
        "model_key_value_heads",
        "model_head_dim",
        "use_hf_model",
        "shuffle_buffer_size",
        "stream_shuffle_buffer_size",
        "stream_shuffle_seed",
        "stream_shard_shuffle",
        "stream_shard_offset",
        "no_slice",
        "grad_clipping",
    )
    config_mismatches = []
    for field in exact_resume_fields:
        if field not in saved_config or not hasattr(args, field):
            continue
        current_value = getattr(args, field)
        saved_value = saved_config[field]
        if current_value != saved_value:
            config_mismatches.append(
                f"{field}: checkpoint={saved_value!r}, current={current_value!r}"
            )
    if config_mismatches:
        raise ValueError(
            "Full resume requires matching scheduler/data/runtime settings: "
            + "; ".join(config_mismatches)
            + ". Use the saved configuration or --resume_model_only."
        )


def save_training_checkpoint(
    *,
    model,
    tokenizer,
    optimizer,
    scheduler,
    args,
    run_config,
    global_rank,
    global_step,
    update_step,
    tokens_seen,
    tokens_seen_before,
    update_time,
    directory_name,
    reason=None,
    resume_safe=True,
):
    current_model_directory = f"{args.save_dir}/{directory_name}"
    os.makedirs(current_model_directory, exist_ok=True)
    distributed_checkpoint = (
        reason is None
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() > 1
    )
    checkpoint_world_size = dist.get_world_size() if distributed_checkpoint else 1
    optimizer_state_sharded = (
        distributed_checkpoint and _optimizer_state_is_rank_sharded(optimizer)
    )
    optimizer_state_files = (
        [
            _optimizer_state_shard_name(rank)
            for rank in range(checkpoint_world_size)
        ]
        if optimizer_state_sharded
        else []
    )
    completion_path = os.path.join(current_model_directory, "checkpoint_complete.json")
    completion_tmp_path = completion_path + ".tmp"
    incomplete_path = os.path.join(current_model_directory, "checkpoint_incomplete.json")
    if global_rank == 0:
        # Invalidate a previous model_last generation before overwriting any
        # component. A crash can then leave an incomplete checkpoint, but never
        # one that is falsely advertised as complete.
        with open(incomplete_path, "w") as handle:
            json.dump(
                {
                    "optimizer_name": _canonical_optimizer_name(args.optimizer),
                    "global_step": global_step,
                    "update_step": update_step,
                },
                handle,
                indent=4,
            )
        for marker_path in (completion_path, completion_tmp_path):
            if os.path.isfile(marker_path):
                os.remove(marker_path)
    if distributed_checkpoint:
        dist.barrier()

    local_rng_state = _capture_rng_state()
    if distributed_checkpoint:
        torch.save(
            local_rng_state,
            os.path.join(current_model_directory, f"rng_state_rank_{global_rank}.pt"),
        )
        # Every rank enters regular checkpointing at the same completed update.
        # Wait until all RNG sidecars exist before publishing optimizer state.
        dist.barrier()

    if optimizer_state_sharded:
        shard_name = _optimizer_state_shard_name(global_rank)
        shard_path = os.path.join(current_model_directory, shard_name)
        shard_tmp_path = shard_path + f".tmp.{os.getpid()}"
        torch.save(
            {
                "format": "rank_sharded_optimizer_v1",
                "optimizer": optimizer.state_dict(),
                "optimizer_name": _canonical_optimizer_name(args.optimizer),
                "optimizer_version": _optimizer_checkpoint_version(optimizer),
                "rank": int(global_rank),
                "world_size": int(checkpoint_world_size),
                "update_step": int(update_step),
                "global_step": int(global_step),
            },
            shard_tmp_path,
        )
        os.replace(shard_tmp_path, shard_path)
        # Rank 0 must not advertise a complete checkpoint until every owner has
        # durably published its local matrix-momentum shard.
        dist.barrier()

    if global_rank != 0:
        if distributed_checkpoint:
            # Do not let other ranks continue until rank 0 publishes the
            # completion marker for this generation.
            dist.barrier()
        return current_model_directory

    reason_suffix = f", reason: {reason}" if reason else ""
    logger.info(
        f"Saving model and optimizer to {current_model_directory}, "
        f"update step {update_step}{reason_suffix}"
    )
    model_to_save = getattr(model, "module", model)
    # The resume path consumes pytorch_model.bin. Fix the serialization format
    # so a reused model_last directory cannot retain a stale bin beside a newer
    # safetensors file.
    model_to_save.save_pretrained(
        current_model_directory,
        max_shard_size="100GB",
        safe_serialization=False,
    )
    if tokenizer is not None:
        tokenizer.save_pretrained(current_model_directory)

    optimizer_checkpoint = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "optimizer_name": _canonical_optimizer_name(args.optimizer),
        "optimizer_version": _optimizer_checkpoint_version(optimizer),
        "update_step": update_step,
        "global_step": global_step,
        "config": run_config,
        "wandb": wandb.run.dir,
        "wandb_id": wandb.run.id,
        "dtype": args.dtype,
        "tokens_seen": tokens_seen,
        "tokens_seen_before": tokens_seen_before,
        "resume_safe": bool(resume_safe),
        "gradient_accumulation_phase": int(global_step) % int(args.gradient_accumulation),
        "rng_state": local_rng_state,
        "rng_state_per_rank": distributed_checkpoint,
        "rng_world_size": checkpoint_world_size,
        "optimizer_state_sharded": optimizer_state_sharded,
        "optimizer_state_format": (
            "rank_sharded_optimizer_v1" if optimizer_state_sharded else None
        ),
        "optimizer_state_world_size": (
            checkpoint_world_size if optimizer_state_sharded else 1
        ),
        "optimizer_state_files": optimizer_state_files,
    }
    if reason:
        optimizer_checkpoint["reason"] = reason
    torch.save(optimizer_checkpoint, f"{current_model_directory}/optimizer.pt")

    training_state_checkpoint = {
        "optimizer_name": _canonical_optimizer_name(args.optimizer),
        "global_step": global_step,
        "update_step": update_step,
        "tokens_seen": tokens_seen,
        "tokens_seen_before": tokens_seen_before,
        "update_time": update_time,
        "resume_safe": bool(resume_safe),
        "gradient_accumulation_phase": int(global_step) % int(args.gradient_accumulation),
    }
    if reason:
        training_state_checkpoint["reason"] = reason
    with open(f"{current_model_directory}/training_state.json", "w") as f:
        json.dump(training_state_checkpoint, f, indent=4)

    wandb_info = {
        "wandb_id": wandb.run.id,
        "wandb_step_metric": "update_step",
    }
    for wandb_path in (
        os.path.join(current_model_directory, "wandb.json"),
        os.path.join(args.save_dir, "wandb.json"),
    ):
        with open(wandb_path, "w") as handle:
            json.dump(wandb_info, handle, indent=4)

    completion_metadata = {
        "complete": True,
        "format_version": 2 if optimizer_state_sharded else 1,
        "optimizer_name": _canonical_optimizer_name(args.optimizer),
        "optimizer_version": _optimizer_checkpoint_version(optimizer),
        "global_step": global_step,
        "update_step": update_step,
        "tokens_seen": tokens_seen,
        "tokens_seen_before": tokens_seen_before,
        "resume_safe": bool(resume_safe),
        "gradient_accumulation_phase": int(global_step)
        % int(args.gradient_accumulation),
        "rng_state_per_rank": distributed_checkpoint,
        "rng_world_size": checkpoint_world_size,
        "optimizer_state_sharded": optimizer_state_sharded,
        "optimizer_state_format": (
            "rank_sharded_optimizer_v1" if optimizer_state_sharded else None
        ),
        "optimizer_state_world_size": (
            checkpoint_world_size if optimizer_state_sharded else 1
        ),
        "optimizer_state_files": optimizer_state_files,
    }
    with open(completion_tmp_path, "w") as handle:
        json.dump(completion_metadata, handle, indent=4)
    os.replace(completion_tmp_path, completion_path)
    os.remove(incomplete_path)

    if distributed_checkpoint:
        dist.barrier()

    return current_model_directory


def main(args):
    pa_frequency_profile = None
    pa_profile_config = {}
    metrics_writer = None
    if _EARLY_HF_MIRROR_PATCH_ERROR is not None and args.hf_dataset:
        logger.warning(
            f"Early Hugging Face mirror patch failed before importing datasets: "
            f"{_EARLY_HF_MIRROR_PATCH_ERROR}"
        )

    if not args.synthetic_dataset:
        if args.hf_dataset:
            if args.dataset_manifest is not None:
                raise ValueError(
                    "--dataset_manifest is only valid with local --dataset_path; "
                    "omit --hf_dataset for local streaming."
                )
        elif args.dataset_path is None or args.dataset_manifest is None:
            raise ValueError(
                "Local C4 streaming requires both --dataset_path and "
                "--dataset_manifest."
            )

    hf_endpoint = configure_hf_endpoint(args.hf_endpoint)
    if hf_endpoint:
        args.hf_endpoint = hf_endpoint
    if args.require_hf_mirror:
        required_endpoint = "https://hf-mirror.com"
        if not args.hf_dataset:
            raise ValueError("--require_hf_mirror requires --hf_dataset.")
        if (args.hf_endpoint or "").rstrip("/") != required_endpoint:
            raise ValueError(
                "--require_hf_mirror requires --hf_endpoint "
                f"{required_endpoint}, got {args.hf_endpoint!r}."
            )
        if args.hf_streaming_loader != "direct":
            raise ValueError(
                "--require_hf_mirror requires --hf_streaming_loader direct so C4 "
                "shard origins are explicit and auditable."
            )
        if args.workers != 0:
            raise ValueError(
                "--require_hf_mirror requires --workers 0 because the direct C4 "
                "stream and the preprocessing wrapper both implement worker "
                "partitioning; nested worker sharding would drop samples."
            )
        enabled_offline_flags = [
            name
            for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")
            if os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
        ]
        if enabled_offline_flags:
            raise ValueError(
                "Mirror streaming is incompatible with enabled offline flags: "
                + ", ".join(enabled_offline_flags)
            )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.single_gpu:
        global_rank = 0
        local_rank = 0
        world_size = 1
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        logger.info(f"Single GPU mode, device: {torch.cuda.current_device()}")
    else:
        assert "LOCAL_RANK" in os.environ, "torchrun should set LOCAL_RANK"
        global_rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)

        logger.info(
            f"Global rank {global_rank}, local rank {local_rank}, device: {torch.cuda.current_device()}"
        )

        dist.init_process_group(backend="nccl")
        logger.info("Process group initialized")
        device = f"cuda:{local_rank}"

    if args.total_batch_size is not None:
        if args.gradient_accumulation is None:
            assert (
                args.total_batch_size % world_size == 0
            ), "total_batch_size must be divisible by world_size"
            args.gradient_accumulation = args.total_batch_size // (
                args.batch_size * world_size
            )
            # logger.info(f"{args.gradient_accumulation}-{world_size}-{args.total_batch_size}-{args.batch_size}")
            assert (
                args.gradient_accumulation > 0
            ), "gradient_accumulation must be greater than 0"

    assert (
        args.gradient_accumulation * args.batch_size * world_size
        == args.total_batch_size
    ), "gradient_accumulation * batch_size * world_size must be equal to total_batch_size"

    # turn off logger
    if global_rank != 0:
        logger.remove()

    if global_rank == 0:
        wandb_resume_kwargs = _wandb_resume_kwargs(args)
        wandb.init(
            project=args.wandb_project_name,
            name=args.model_name,
            **wandb_resume_kwargs,
        )
        # Use optimizer updates, rather than dataloader microsteps, as the
        # canonical W&B x-axis. Every payload also carries update_step so this
        # remains explicit when charts are exported or runs are resumed.
        wandb.define_metric("update_step")
        wandb.define_metric("*", step_metric="update_step")
        if wandb_resume_kwargs:
            logger.info(f"Resuming W&B run id={wandb_resume_kwargs['id']}")

        logger.info(f"Using dist with rank {global_rank} (only rank 0 will log)")
        logger.info("*" * 40)
        logger.info(f"Starting training with the arguments")
        for k, v in vars(args).items():
            logger.info(f"{k:30} {v}")
        logger.info("*" * 40)

    # Load the local/model configuration before touching datasets so PA
    # frequency profiles can be audited even when data/tokenizer setup fails.
    model_config = AutoConfig.from_pretrained(args.model_config)
    expanded_model_config = os.path.abspath(os.path.expanduser(args.model_config))
    args.model_config_source = (
        expanded_model_config if os.path.isfile(expanded_model_config) else args.model_config
    )
    args.model_config_file_sha256 = (
        _sha256_file(expanded_model_config)
        if os.path.isfile(expanded_model_config)
        else None
    )
    args.model_config_resolved_sha256 = _canonical_json_sha256(model_config.to_dict())
    args.model_type_resolved = str(getattr(model_config, "model_type", ""))
    model_rope_layout = resolve_rope_projection_layout(model_config)
    args.model_query_heads = model_rope_layout.query_heads
    args.model_key_value_heads = model_rope_layout.key_value_heads
    args.model_head_dim = model_rope_layout.head_dim
    args.transformers_version = transformers.__version__
    args.datasets_version = datasets.__version__
    if args.model_type_resolved == "qwen3" and not args.use_hf_model:
        raise ValueError("Qwen3 training requires --use_hf_model.")
    # KV caching is an inference feature and is incompatible with activation
    # checkpointing in several Transformers releases. Disable it symmetrically
    # for every training optimizer while retaining the source-config hash above.
    model_config.use_cache = False
    if args.synthetic_dataset and getattr(model_config, "pad_token_id", None) is None:
        synthetic_pad_token_id = getattr(model_config, "eos_token_id", None)
        if synthetic_pad_token_id is None:
            synthetic_pad_token_id = 0
        model_config.pad_token_id = int(synthetic_pad_token_id)
        args.synthetic_pad_token_id = int(synthetic_pad_token_id)
    pa_frequency_profile = _build_pa_frequency_profile_for_run(args, model_config)
    if pa_frequency_profile is not None:
        pa_profile_config = dict(pa_frequency_profile.statistics)
        if global_rank == 0:
            preliminary_run_config = dict(vars(args))
            preliminary_run_config["max_lr"] = preliminary_run_config.pop("lr")
            preliminary_run_config.update(
                {
                    "model": model_config.to_dict(),
                    "world_size": world_size,
                    "device": str(device),
                    "training_entrypoint": os.path.abspath(__file__),
                    **pa_profile_config,
                }
            )
            if args.save_dir is not None:
                os.makedirs(args.save_dir, exist_ok=True)
                pa_profile_config, profile_json_path, profile_csv_path = (
                    _write_pa_frequency_profile(pa_frequency_profile, args)
                )
                preliminary_run_config.update(pa_profile_config)
                _atomic_json_dump(
                    os.path.join(args.save_dir, "run_config.json"),
                    preliminary_run_config,
                )
                wandb.save(profile_json_path, policy="now")
                wandb.save(profile_csv_path, policy="now")
            else:
                logger.warning(
                    "No --save_dir was provided; PA profile artifacts and local "
                    "structured metrics will not be written."
                )
            wandb.config.update(preliminary_run_config, allow_val_change=True)
            print(
                "PA_FREQUENCY_PROFILE "
                + json.dumps(pa_profile_config, sort_keys=True, allow_nan=False)
            )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    # data
    direct_mirror_c4 = bool(
        args.hf_dataset
        and args.hf_endpoint
        and args.hf_streaming_loader == "direct"
    )
    if args.synthetic_dataset:
        logger.info("Using synthetic random-token dataset for offline smoke test")
        data = None
        tokenizer = None
        preprocess_batched = None
    elif not args.hf_dataset:
        logger.info("Using manifest-backed local C4 stream for training")
        data, local_metadata = load_local_c4_split(
            datasets,
            dataset_root=args.dataset_path,
            manifest_path=args.dataset_manifest,
            split="train",
            expected_revision=args.dataset_revision,
            allow_partial_train=args.allow_partial_c4_train,
        )
        for key, value in local_metadata.items():
            setattr(args, key, value)
        logger.info(
            "Loaded manifest-backed local C4 training stream: "
            f"revision={args.dataset_resolved_revision}, "
            f"shards={args.dataset_train_shards}, "
            f"scope={args.dataset_train_scope}, "
            f"manifest_sha256={args.dataset_manifest_sha256}"
        )
    elif direct_mirror_c4:
        logger.info(
            f"Using direct C4 shard streaming loader via endpoint={args.hf_endpoint}"
        )
        urls = mirror_c4_urls(
            "train", args.hf_endpoint, revision=args.dataset_revision
        )
        data = RemoteJsonGzipTextIterable(
            urls,
            rank=global_rank,
            world_size=world_size,
            shuffle_buffer_size=args.stream_shuffle_buffer_size,
            shuffle_seed=args.stream_shuffle_seed,
            shard_shuffle=args.stream_shard_shuffle,
            shard_offset=args.stream_shard_offset,
        )
        args.dataset_resolved_revision = args.dataset_revision
    else:
        data = load_c4_split(
            "train", args.hf_endpoint, revision=args.dataset_revision
        )
        args.dataset_resolved_revision = args.dataset_revision


    if not args.synthetic_dataset:
        if direct_mirror_c4:
            logger.info(
                "Using direct mirror C4 stream; skipping datasets.shuffle and Hub dataset sharding. "
                f"stream_shuffle_buffer_size={args.stream_shuffle_buffer_size}, "
                f"stream_shard_shuffle={args.stream_shard_shuffle}, "
                f"stream_shard_offset={args.stream_shard_offset}"
            )
        else:
            logger.info(
                f"C4 datasets streaming: seed={args.seed}, "
                f"shuffle_buffer_size={args.shuffle_buffer_size}, "
                f"rank={global_rank}, world_size={world_size}, "
                f"num_workers={args.workers}, "
                f"loader={args.hf_streaming_loader}, "
                f"endpoint={args.hf_endpoint}"
            )
            logger.info(
                "For streaming IterableDataset, this code guarantees deterministic "
                "fresh-run ordering under fixed seed/world_size/num_workers/"
                "shuffle_buffer_size, but it does not guarantee exact sample-position "
                "restoration after checkpoint resume unless dataloader/iterator state "
                "is explicitly saved."
            )
            data: datasets.Dataset = data.shuffle(
                seed=args.seed,
                buffer_size=args.shuffle_buffer_size,
            )
            if not args.single_gpu:
                data = datasets.distributed.split_dataset_by_node(
                    data,
                    rank=global_rank,
                    world_size=world_size,
                )

        tokenizer_source = args.tokenizer_name_or_path
        tokenizer_kwargs = {
            "model_max_length": args.max_length,
            "use_fast": True,
        }
        if os.path.isdir(os.path.expanduser(tokenizer_source)):
            if args.tokenizer_manifest is None:
                raise ValueError(
                    "A local --tokenizer_name_or_path requires --tokenizer_manifest."
                )
            tokenizer_source, tokenizer_metadata = resolve_local_tokenizer_snapshot(
                tokenizer_source,
                args.tokenizer_manifest,
                expected_repo_id=args.tokenizer_repo_id,
                expected_revision=args.tokenizer_revision,
            )
            tokenizer_kwargs["local_files_only"] = True
            for key, value in tokenizer_metadata.items():
                setattr(args, key, value)
        else:
            if args.tokenizer_manifest is not None:
                raise ValueError(
                    "--tokenizer_manifest requires a local tokenizer directory."
                )
            tokenizer_kwargs["revision"] = args.tokenizer_revision
            if tokenizer_source != args.tokenizer_repo_id:
                raise ValueError(
                    "Remote tokenizer source must match --tokenizer_repo_id: "
                    f"source={tokenizer_source!r}, expected={args.tokenizer_repo_id!r}."
                )
            args.tokenizer_resolved_revision = args.tokenizer_revision

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            **tokenizer_kwargs,
        )
        if not getattr(tokenizer, "is_fast", False):
            raise RuntimeError("The pinned C4 pipeline requires a fast tokenizer.")
        if tokenizer.pad_token_id is None:
            raise ValueError("Training tokenizer must define pad_token_id.")
        if getattr(tokenizer, "padding_side", None) != "right":
            raise ValueError(
                "Causal pretraining requires tokenizer.padding_side='right'; "
                f"got {getattr(tokenizer, 'padding_side', None)!r}."
            )
        if args.model_type_resolved == "qwen3":
            expected_eos_token_id = getattr(model_config, "eos_token_id", None)
            if (
                tokenizer.eos_token_id != expected_eos_token_id
                or tokenizer.pad_token_id != expected_eos_token_id
            ):
                raise ValueError(
                    "Qwen3 tokenizer/model EOS-pad contract mismatch: "
                    f"tokenizer_eos={tokenizer.eos_token_id}, "
                    f"tokenizer_pad={tokenizer.pad_token_id}, "
                    f"model_eos={expected_eos_token_id}."
                )
        tokenizer_vocab = tokenizer.get_vocab()
        max_token_id = max(tokenizer_vocab.values())
        if (
            args.model_type_resolved == "qwen3"
            and max_token_id >= int(model_config.vocab_size)
        ):
            raise ValueError(
                "Tokenizer IDs exceed the model vocabulary: "
                f"max_token_id={max_token_id}, model_vocab_size={model_config.vocab_size}."
            )
        if (
            args.model_type_resolved != "qwen3"
            and max_token_id >= int(model_config.vocab_size)
            and global_rank == 0
        ):
            logger.warning(
                "Tokenizer vocabulary contains IDs outside the legacy model "
                "vocabulary; preserving the historical LLaMA/T5 model shape. "
                f"max_token_id={max_token_id}, "
                f"model_vocab_size={model_config.vocab_size}."
            )
        model_config.pad_token_id = int(tokenizer.pad_token_id)
        args.tokenizer_vocab_size = len(tokenizer)
        args.tokenizer_max_token_id = int(max_token_id)
        args.tokenizer_pad_token_id = int(tokenizer.pad_token_id)
        args.tokenizer_eos_token_id = int(tokenizer.eos_token_id)
        args.tokenizer_padding_side = str(tokenizer.padding_side)
        args.tokenizer_truncation_side = str(tokenizer.truncation_side)

        def preprocess_batched(batch):
            batch = tokenizer(
                batch["text"],
                max_length=args.max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            return batch

    args.training_model_config_sha256 = _canonical_json_sha256(model_config.to_dict())

 
    if args.synthetic_dataset:
        dataset = None
    elif args.continue_from is not None and not args.resume_model_only:
 
        dataset = PreprocessedIterableDataset_v2(
            data, tokenizer, batch_size=args.batch_size, max_length=args.max_length, start_tokenizing_idx = args.start_tokenizing_idx
        )
    else:
        if args.no_slice:
            if args.workers > 0:
                logger.warning(
                    "--no_slice with DataLoader workers > 0 can duplicate streaming "
                    "samples within a rank because worker-level islice sharding is "
                    "disabled. Use --workers 0 or unset --no_slice for C4 streaming "
                    "experiments that require non-overlapping worker reads."
                )
            logger.info(f"Using PreprocessedIterableDataset_noslice !!")
            dataset = PreprocessedIterableDataset_noslice(
                data, tokenizer, batch_size=args.batch_size, max_length=args.max_length
            )
        else:
             dataset = PreprocessedIterableDataset(
                data, tokenizer, batch_size=args.batch_size, max_length=args.max_length
            )           



    # model
    if args.synthetic_dataset:
        dataset = SyntheticTokenDataset(
            batch_size=args.batch_size,
            max_length=args.max_length,
            vocab_size=model_config.vocab_size,
            pad_token_id=model_config.pad_token_id,
            seed=args.seed + global_rank * 100000,
        )

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=None, num_workers=args.workers
    )
 

    if args.use_hf_model:
        model: HF_LlamaForCausalLM = AutoModelForCausalLM.from_config(model_config)
    else:
        model = LlamaForCausalLM(model_config)

    if args.activation_checkpointing:
        model.gradient_checkpointing_enable()

    global_step = 0
    update_step = 0
    tokens_seen = 0
    tokens_seen_before = 0
    resume_rng_state = None

    # ====== starting config ======= #
    target_modules_list = ["attn", "mlp", "attention"]
    args.target_modules = target_modules_list

    # build model
    if args.dtype in ["bf16", "bfloat16"]:
        model = build_model(model.to(device=device, dtype=torch.bfloat16), args)
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = build_model(model.to(device=device), args)
        model = model.to(device=device)
        

    n_total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    device_total_memory = int(torch.cuda.get_device_properties(device).total_memory)
    args.device_total_memory = device_total_memory

    args.model_initial_sha256 = None
    args.model_initial_parameter_tensors = None
    args.model_initial_parameters = None
    args.model_initial_fingerprint_format = None
    if args.model_init_fingerprint == "full" and global_rank == 0:
        initial_fingerprint = _fingerprint_model_parameters(model)
        args.model_initial_sha256 = initial_fingerprint["sha256"]
        args.model_initial_parameter_tensors = initial_fingerprint[
            "parameter_tensors"
        ]
        args.model_initial_parameters = initial_fingerprint["parameters"]
        args.model_initial_fingerprint_format = initial_fingerprint["format"]
        logger.info(
            "Full initialized-model fingerprint: "
            f"sha256={args.model_initial_sha256}, "
            f"parameter_tensors={args.model_initial_parameter_tensors}, "
            f"parameters={args.model_initial_parameters}"
        )
        print(
            "MODEL_INITIAL_FINGERPRINT "
            + json.dumps(initial_fingerprint, sort_keys=True, allow_nan=False)
        )


    # build optimizer
    optimizer = build_optimizer(model, trainable_params, args)
    if hasattr(optimizer, "pa_log_stats"):
        optimizer.pa_log_stats = False
        optimizer.pa_log_stats_samples = args.pa_log_stats_samples
    layer_wise_flag = True if "per_layer" in args.optimizer.lower() else False
    if layer_wise_flag:
        if not isinstance(optimizer, dict):
            raise ValueError("Layer-wise optimizer is not properly constructed.")

    if not layer_wise_flag:
        scheduler = training_utils.get_scheculer(
            optimizer=optimizer,
            scheduler_type=args.scheduler,
            num_training_steps=args.num_training_steps,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio,
        )

    if args.continue_from is not None:

        logger.info("*" * 40)
        logger.info(f"Loading model from {args.continue_from}")
        completion_metadata = _read_checkpoint_completion(args.continue_from)
        training_state_path = os.path.join(args.continue_from, "training_state.json")
        if args.resume_model_only:
            resume_metadata = completion_metadata
            if resume_metadata is None and os.path.isfile(training_state_path):
                with open(training_state_path) as handle:
                    resume_metadata = json.load(handle)
                if not isinstance(resume_metadata, dict):
                    raise ValueError(f"Invalid training state metadata: {training_state_path}")
            if resume_metadata is not None and resume_metadata.get("resume_safe", True) is False:
                raise ValueError(
                    "--resume_model_only cannot use an unsafe/emergency checkpoint: "
                    "the model may contain a partially applied optimizer step. Resume "
                    "model weights from a regular update-boundary checkpoint instead."
                )
        checkpoint_path = os.path.join(args.continue_from, "pytorch_model.bin")
        
        if not os.path.exists(checkpoint_path): #safetensors -> bin  
            safetensors_file = os.path.join(args.continue_from, "model.safetensors")
            state_dict = load_file(safetensors_file)
            torch.save(state_dict, checkpoint_path)
 
            logger.info(f"safetensors {safetensors_file} converted to pytorch bin {checkpoint_path}")
        
        if getattr(args, "peft_model", "").lower() in ["sltrain"]:
            model.wrapped_model.load_state_dict(
                torch.load(checkpoint_path, map_location="cpu"), strict=True
            )
        else:
            model.load_state_dict(
                torch.load(checkpoint_path, map_location="cpu"), strict=True
            )
        logger.info(f"Model successfully loaded (strict=True policy)")

        if args.resume_model_only:
            logger.warning(
                "--resume_model_only is active: optimizer, scheduler, counters, "
                "and data position are initialized as a fresh run."
            )
        else:
            optimizer_checkpoint = torch.load(
                os.path.join(args.continue_from, "optimizer.pt"), map_location="cpu"
            )
            _validate_optimizer_checkpoint(optimizer_checkpoint, optimizer, args)
            if (
                _canonical_optimizer_name(args.optimizer) == "pa_muon"
                and _canonical_optimizer_name(
                    optimizer_checkpoint.get("optimizer_name", "")
                )
                == "pa_muon"
                and completion_metadata is None
            ):
                raise ValueError(
                    "PA-Muon checkpoint is missing checkpoint_complete.json and may be "
                    "partially published. Use a complete checkpoint or "
                    "--resume_model_only."
                )
            optimizer_state = _load_rank_sharded_optimizer_state(
                args.continue_from,
                optimizer_checkpoint,
                global_rank=global_rank,
                world_size=world_size,
            )
            optimizer.load_state_dict(optimizer_state)
            scheduler.load_state_dict(optimizer_checkpoint["scheduler"])
            sync_pa_muon_args_from_optimizer(
                optimizer,
                args,
                optimizer_checkpoint.get("config"),
            )
            if restore_rope_score_metric_state(model, optimizer):
                logger.info("Restored PA score-sensitivity EMA state")
            resume_rng_state = _load_checkpoint_rng_state(
                args.continue_from,
                optimizer_checkpoint,
                global_rank=global_rank,
                world_size=world_size,
            )
            if resume_rng_state is None:
                logger.warning(
                    "Checkpoint has no RNG state; stochastic training components may not "
                    "continue bit-for-bit."
                )
            logger.info(f"Optimizer and scheduler restored from {args.continue_from}")

            if os.path.exists(training_state_path):
                logger.info(
                    f"Loading training state like global_step, update_step, and tokens_seen from {args.continue_from}"
                )
                with open(training_state_path) as f:
                    _old_state = json.load(f)
                if not isinstance(_old_state, dict):
                    raise ValueError(f"Invalid training state metadata: {training_state_path}")
                _validate_checkpoint_file_consistency(
                    optimizer_checkpoint,
                    _old_state,
                    completion_metadata,
                )
                global_step = _old_state["global_step"]
                update_step = _old_state["update_step"]
                tokens_seen = _old_state["tokens_seen"]
                tokens_seen_before = _old_state["tokens_seen_before"]
                if (
                    getattr(args, "allow_audited_data_error_resume", False)
                    and optimizer_checkpoint.get("resume_safe", True) is False
                    and tokens_seen_before != tokens_seen
                ):
                    logger.warning(
                        "Audited data failure occurred after a completed optimizer "
                        "update but before its metrics commit; resetting the "
                        "logging-only tokens_seen_before counter."
                    )
                    tokens_seen_before = tokens_seen
                logger.info(f"global_step       : {global_step}")
                logger.info(f"update_step       : {update_step}")
                logger.info(f"tokens_seen       : {tokens_seen}")
                logger.info(f"tokens_seen_before: {tokens_seen_before}")
                logger.info(
                    f"Will train for {args.num_training_steps - update_step} update steps"
                )
            else:
                if completion_metadata is not None:
                    raise FileNotFoundError(
                        "Checkpoint completion marker exists but training_state.json is missing"
                    )
                global_step = int(optimizer_checkpoint.get("global_step", 0))
                update_step = int(optimizer_checkpoint.get("update_step", 0))
                tokens_seen = int(optimizer_checkpoint.get("tokens_seen", 0))
                tokens_seen_before = int(
                    optimizer_checkpoint.get("tokens_seen_before", tokens_seen)
                )
                logger.warning(
                    "training_state.json is missing; recovered available counters "
                    "from optimizer.pt: global_step={}, update_step={}, tokens_seen={}",
                    global_step,
                    update_step,
                    tokens_seen,
                )
        logger.info("*" * 40)

    scheduler_start_step = update_step
    if False:
        for n, p in model.named_parameters():
            print(f"name: {n}, shape:{p.shape}")

    # print params and trainable params
    if args.synthetic_dataset:
        logger.info("Synthetic smoke test: skipping full model/parameter-name dump")
    else:
        logger.info(f"\n{model}\n")
        logger.info(
            f"All params: \n{[n for n,p in model.named_parameters() if p.requires_grad]}\n"
        )
    logger.info(
        f"Total params: {sum(p.numel() for p in model.parameters()) / 1_000_000:.2f}M"
    )
    logger.info(
        f"Total non-low-rank and non-sparse parameters: "
        f"{sum(p.numel() for n,p in model.named_parameters() if 'lora_' not in n and 'sparse_' not in n) / 1_000_000:.2f}M"
    )

    logger.info(
        f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1_000_000:.2f}M"
    )
    logger.info(f"Saving model to {args.save_dir} every {args.save_every} update steps")

    # Initialize wandb
    run_config = dict(vars(args))
    run_config.update(
        {
            "max_lr": run_config.pop(
                "lr"
            ),  # rename lr to max_lr to avoid conflicts with scheduler
            "total_params_M": n_total_params / 1_000_000,
            "dataset": "allenai/c4",
            "model": model_config.to_dict(),
            "world_size": world_size,
            "device": str(device),
            "training_entrypoint": os.path.abspath(__file__),
            "train_loss_logging": "token_weighted_mean_over_accumulation_window",
            "backward_loss_normalization": "mean_per_microbatch_div_gradient_accumulation",
            "wandb_step_metric": "update_step",
        }
    )
    run_config.update(pa_profile_config)

    if global_rank == 0:
        wandb.config.update(run_config, allow_val_change=True)
        if args.save_dir is not None:
            _atomic_json_dump(os.path.join(args.save_dir, "run_config.json"), run_config)
            metrics_writer = _TrainingMetricsWriter(
                os.path.join(args.save_dir, "training_metrics.jsonl"),
                append=(args.continue_from is not None),
            )
        wandb.save(os.path.abspath(__file__), policy="now")  # save current script
        pbar = tqdm(
            total=args.num_training_steps - update_step, desc="Update steps", ncols=80
        )

    if not args.single_gpu:
        if global_rank == 0:
            logger.info("Wrapping model with DistributedDataParallel")
        model: LlamaForCausalLM = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,    
        )
        if global_rank == 0:
            logger.info("DistributedDataParallel wrapper initialized")

    # global steps and others are defined above
    pad_idx = model_config.pad_token_id if args.synthetic_dataset else tokenizer.pad_token_id
    update_time = time.time()
    local_step = 0  # when continue_from is used, local_step != global_step

    # ##############################
    # TRAINING LOOP
    # ##############################

    grad_norm_prev = None

    # These tensors are logging-only. Backward still uses the historical
    # mean-per-microbatch loss below, so this change does not alter gradients
    # or optimizer trajectories. At each optimizer update we report the mean
    # over every valid shifted target in the full accumulation window.
    train_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    train_loss_target_count = torch.zeros((), device=device, dtype=torch.float32)
    final_evaluation_completed = False

    max_memory = torch.cuda.max_memory_allocated()
    if global_rank == 0:
        logger.info(f"Maximum memory allocated before training: {max_memory} bytes\n")
    torch.cuda.reset_peak_memory_stats()

    emergency_checkpoint_saved = False
    previous_excepthook = sys.excepthook

    def save_emergency_checkpoint(reason):
        nonlocal emergency_checkpoint_saved
        if emergency_checkpoint_saved:
            return
        emergency_checkpoint_saved = True
        if args.disable_emergency_checkpoint:
            logger.warning(
                "Emergency checkpoint disabled for this disposable run; "
                f"reason={reason}"
            )
            return
        try:
            save_training_checkpoint(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                scheduler=scheduler,
                args=args,
                run_config=run_config,
                global_rank=global_rank,
                global_step=global_step,
                update_step=update_step,
                tokens_seen=tokens_seen,
                tokens_seen_before=tokens_seen_before,
                update_time=time.time() - update_time,
                directory_name=f"emergency_model_{update_step}",
                reason=reason,
                # Python signal delivery can occur between two parameter
                # updates inside optimizer.step(). Such a model snapshot is
                # useful for diagnosis, but never a coherent resume point.
                resume_safe=False,
            )
        except Exception as save_exc:
            logger.exception(f"Emergency checkpoint save failed: {save_exc}")

    def emergency_signal_handler(signum, frame):
        signal_name = signal.Signals(signum).name
        logger.warning(f"Received {signal_name}; saving emergency checkpoint before exit")
        save_emergency_checkpoint(f"signal:{signal_name}")
        raise SystemExit(128 + signum)

    def emergency_excepthook(exc_type, exc_value, traceback):
        save_emergency_checkpoint(f"uncaught_exception:{exc_type.__name__}:{exc_value}")
        previous_excepthook(exc_type, exc_value, traceback)

    signal.signal(signal.SIGINT, emergency_signal_handler)
    signal.signal(signal.SIGTERM, emergency_signal_handler)
    sys.excepthook = emergency_excepthook

    completed_checkpoint_eval_only = (
        args.continue_from is not None
        and not args.resume_model_only
        and update_step >= args.num_training_steps
    )
    if completed_checkpoint_eval_only:
        # A completed update-boundary checkpoint needs only the fallback final
        # evaluation below.  Replaying the entire training stream here can
        # tokenize thousands of batches while holding an otherwise idle GPU.
        logger.info(
            "Completed checkpoint resume: skipping training-data position "
            "reconstruction and all training batches"
        )
        training_iterator = iter(())
    else:
        training_iterator = iter(dataloader)
    start_batch_idx = 0
    if (
        args.continue_from is not None
        and not args.resume_model_only
        and not completed_checkpoint_eval_only
    ):
        # Reconstruct the iterator position first. Restore stochastic model
        # state only after skipping, and crucially before requesting the first
        # new batch; this avoids both skip-time RNG consumption and a one-batch
        # prefetch under the wrong main-process RNG stream.
        start_batch_idx = int(global_step)
        for skipped_batch_idx in range(start_batch_idx):
            try:
                next(training_iterator)
            except StopIteration as exc:
                raise RuntimeError(
                    "The reconstructed training iterator ended before the saved "
                    f"global_step={global_step}; exact resume is impossible."
                ) from exc
            if skipped_batch_idx % 1000 == 0:
                logger.info(
                    f"Reconstructing data position: skipped batch {skipped_batch_idx}"
                )
        if resume_rng_state is not None:
            _restore_rng_state(resume_rng_state)
            resume_rng_state = None
            logger.info("Restored Python/NumPy/PyTorch CPU/CUDA RNG state")
        if args.workers > 0:
            logger.warning(
                "DataLoader worker RNG/queues are not serialized; exact stochastic "
                "resume is only guaranteed for the main-process path (--workers 0)."
            )
        logger.info(f"Resuming training at dataloader batch {start_batch_idx}")

    for batch_idx, batch in enumerate(training_iterator, start=start_batch_idx):

        # Stop before advancing any counters or using this fetched batch.  The old
        # ``>`` check lived below the counter increments, which allowed one
        # extra optimizer update after ``num_training_steps`` and made the
        # final evaluation differ from the model_N checkpoint.
        if update_step >= args.num_training_steps:
            logger.info(
                f"Reached max number of update steps ({args.num_training_steps}). "
                "Stopping training."
            )
            print(f"Rank {global_rank} stopping training.")
            break

        if (
            (not args.synthetic_dataset)
            and update_step == 0
            and global_step == 0
            and args.eval_at_begining
        ):
            logger.info(f"Performing evaluation at step {update_step}")
            total_loss, evaluated_on_tokens = evaluate_current_model(
                model=model,
                tokenizer=tokenizer,
                preprocess_batched=preprocess_batched,
                pad_idx=pad_idx,
                global_rank=global_rank,
                world_size=world_size,
                device=device,
                args=args,
                direct_mirror_c4=direct_mirror_c4,
            )
            if global_rank == 0:
                initial_eval_payload = {
                    "eval_loss": total_loss,
                    "eval_perplexity": np.exp(total_loss),
                    "eval_tokens": evaluated_on_tokens,
                    "update_step": update_step,
                    "global_step": global_step,
                }
                wandb.log(initial_eval_payload, step=update_step, commit=True)
                if metrics_writer is not None:
                    metrics_writer.write("eval", initial_eval_payload)
            logger.info(
                f"Eval loss and perplexity at step {update_step}: {total_loss}, {np.exp(total_loss)}"
            )        


        global_step += 1
        local_step += 1

        batch = {k: v.to(device) for k, v in batch.items()}
        labels, input_token_count, target_count = prepare_causal_lm_labels(
            batch, pad_idx
        )
        tokens_seen += int(input_token_count.item()) * world_size


        configure_rope_score_metric(model, args, global_step)
        loss = model(**batch, labels=labels).loss
        train_loss_sum.add_(loss.detach().float() * target_count.float())
        train_loss_target_count.add_(target_count.float())
        scaled_loss = loss / args.gradient_accumulation
        scaled_loss.backward()    
        
        if global_step % args.gradient_accumulation != 0:
            continue

        train_loss_stats = torch.stack((train_loss_sum, train_loss_target_count))
        if world_size > 1:
            dist.all_reduce(train_loss_stats, op=dist.ReduceOp.SUM)
        if train_loss_stats[1].item() <= 0:
            raise RuntimeError("No valid shifted targets in the gradient-accumulation window")
        update_train_loss = (train_loss_stats[0] / train_loss_stats[1]).item()
        update_train_target_tokens = int(train_loss_stats[1].item())
        train_loss_sum.zero_()
        train_loss_target_count.zero_()

        if args.grad_clipping != 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clipping)

        # Preserve the historical "sum of per-parameter norms" metric without
        # cloning every gradient to CPU.  Accumulate device scalars and perform
        # one host synchronization for logging.
        grad_norm = 0.0
        if global_rank == 0:
            grad_norm_device = torch.zeros((), device=device, dtype=torch.float32)
            for parameter in model.parameters():
                if parameter.grad is not None:
                    grad_norm_device.add_(
                        torch.linalg.vector_norm(parameter.grad.detach()).float()
                    )
            grad_norm = float(grad_norm_device.item())
            

        if global_rank == 0:
            pbar.update(1)

        pa_wandb_stats = {}
        if not layer_wise_flag:
            metric_stats = {}
            if getattr(args, "pa_score_metric", False) and hasattr(optimizer, "set_score_sensitivity_metric"):
                a_q, a_k, metric_stats, score_s_q, score_s_k = collect_rope_score_metric_a(
                    model,
                    args,
                    update_step + 1,
                    device,
                    return_state=True,
                )
                optimizer.set_score_sensitivity_metric(
                    a_q,
                    a_k,
                    score_s_q,
                    score_s_k,
                )
            should_log_rope_radius_stats = (
                global_rank == 0
                and args.pa_log_stats_every is not None
                and args.pa_log_stats_every > 0
                and ((update_step + 1) % args.pa_log_stats_every == 0)
            )
            should_log_pa_stats = (
                global_rank == 0
                and args.pa_log_stats_every is not None
                and args.pa_log_stats_every > 0
                and hasattr(optimizer, "pa_log_stats")
                and ((update_step + 1) % args.pa_log_stats_every == 0)
            )
            if hasattr(optimizer, "pa_log_stats"):
                optimizer.pa_log_stats = should_log_pa_stats
            optimizer.step()
            if should_log_pa_stats:
                optimizer_stats = optimizer.get_position_aware_stats()
                pa_wandb_stats = build_pa_wandb_stats(optimizer_stats)
                pa_wandb_stats.update(build_pa_muon_wandb_stats(optimizer_stats))
                optimizer.clear_position_aware_stats()
                optimizer.pa_log_stats = False
            if should_log_rope_radius_stats:
                pa_wandb_stats.update(build_rope_radius_wandb_stats(model, args))
            pa_wandb_stats.update(metric_stats)
            scheduler.step()
            optimizer.zero_grad()
            
        update_step += 1
        update_time = time.time() - update_time


        # save checkpoint by save_every
        if (
            local_step > args.gradient_accumulation
            and update_step % args.save_every == 0
        ):
            if args.keep_only_last_model:
                checkpoint_directory_name = "model_last"
            else:
                checkpoint_directory_name = f"model_{update_step}"
            save_training_checkpoint(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                scheduler=scheduler,
                args=args,
                run_config=run_config,
                global_rank=global_rank,
                global_step=global_step,
                update_step=update_step,
                tokens_seen=tokens_seen,
                tokens_seen_before=tokens_seen_before,
                update_time=update_time,
                directory_name=checkpoint_directory_name,
            )

        # Evaluate before the single W&B commit for this optimizer update so
        # train/eval metrics share one update_step and do not create duplicate
        # history rows. The last update is always evaluated exactly once.
        eval_log_payload = {}
        should_evaluate = (not args.synthetic_dataset) and (
            update_step % args.eval_every == 0
            or update_step == args.num_training_steps
        )
        if should_evaluate:
            logger.info(f"Performing evaluation at step {update_step}")
            total_loss, evaluated_on_tokens = evaluate_current_model(
                model=model,
                tokenizer=tokenizer,
                preprocess_batched=preprocess_batched,
                pad_idx=pad_idx,
                global_rank=global_rank,
                world_size=world_size,
                device=device,
                args=args,
                direct_mirror_c4=direct_mirror_c4,
            )
            eval_log_payload = {
                "eval_loss": total_loss,
                "eval_perplexity": np.exp(total_loss),
                "eval_tokens": evaluated_on_tokens,
            }
            if update_step == args.num_training_steps:
                eval_log_payload.update(
                    {
                        "final_eval_loss": total_loss,
                        "final_eval_perplexity": np.exp(total_loss),
                        "final_eval_tokens": evaluated_on_tokens,
                    }
                )
                final_evaluation_completed = True
            logger.info(
                f"Eval loss and perplexity at step {update_step}: {total_loss}, {np.exp(total_loss)}"
            )
            
   
        if not layer_wise_flag:
            lr = optimizer.param_groups[0]["lr"]
        else:
            lr = list(optimizer.values())[0].param_groups[0]["lr"]
        tokens_in_update = tokens_seen - tokens_seen_before
        tokens_seen_before = tokens_seen
        batches_in_update = args.gradient_accumulation * world_size

        max_memory = torch.cuda.max_memory_allocated()
        max_memory_reserved = torch.cuda.max_memory_reserved()
        memory_reserved_headroom = device_total_memory - max_memory_reserved
        torch.cuda.reset_peak_memory_stats()

        if global_rank == 0:
            log_payload = {
                    # Keep the historical key for dashboard compatibility, but
                    # its value is now the token-weighted mean over all
                    # microbatches participating in this optimizer update.
                    "loss": update_train_loss,
                    "train_loss_update": update_train_loss,
                    "loss_last_microbatch": loss.item(),
                    "train_target_tokens": update_train_target_tokens,
                    "lr": lr,
                    "update_step": update_step,
                    "global_step": global_step,
                    "tokens_seen": tokens_seen,
                    "throughput_tokens": tokens_in_update / update_time,
                    "throughput_examples": args.total_batch_size / update_time,
                    "throughput_batches": batches_in_update / update_time,
                    "gradnorm": grad_norm,
                    "max_memory": max_memory,
                    "max_memory_reserved": max_memory_reserved,
                    "device_total_memory": device_total_memory,
                    "memory_reserved_headroom": memory_reserved_headroom,
            }
            log_payload.update(build_optimizer_lr_wandb_stats(optimizer, args))
            log_payload.update(pa_wandb_stats)
            training_metrics_payload = dict(log_payload)
            log_payload.update(eval_log_payload)
            wandb.log(log_payload, step=update_step, commit=True)
            if metrics_writer is not None:
                metrics_writer.write("train", training_metrics_payload)
                if eval_log_payload:
                    evaluation_metrics_payload = {
                        "update_step": update_step,
                        "global_step": global_step,
                        "tokens_seen": tokens_seen,
                        **eval_log_payload,
                    }
                    metrics_writer.write(
                        "final_eval"
                        if update_step == args.num_training_steps
                        else "eval",
                        evaluation_metrics_payload,
                    )
          

        update_time = time.time()

    # ##############################
    # END of training loop
    # ##############################

    if update_step != args.num_training_steps:
        raise RuntimeError(
            "Training data ended before the requested optimizer-update budget: "
            f"completed={update_step}, requested={args.num_training_steps}."
        )

    logger.info("Training finished")
    if global_rank == 0:
        pbar.close()

    """
    current_model_directory = f"{args.save_dir}/model_{update_step}"
    if global_rank == 0 and not os.path.exists(current_model_directory):
        logger.info(
            f"Saving model and optimizer to {current_model_directory}, update step {update_step}"
        )
        os.makedirs(args.save_dir, exist_ok=True)
        model.module.save_pretrained(current_model_directory)

        optimizer_checkpoint = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "update_step": update_step,
            "global_step": global_step,
            "config": run_config,
            "wandb": wandb.run.dir,
            "dtype": args.dtype,
        }
        torch.save(optimizer_checkpoint, f"{current_model_directory}/optimizer.pt")

        training_state_checkpoint = {
            "global_step": global_step,
            "update_step": update_step,
            "tokens_seen": tokens_seen,
            "tokens_seen_before": tokens_seen_before,
            "update_time": update_time,
        }
        with open(f"{current_model_directory}/training_state.json", "w") as f:
            json.dump(training_state_checkpoint, f, indent=4)
    """

    # The normal path evaluates the final model inside the last optimizer
    # update and merges it into that update's single W&B row. Retain a fallback
    # for completed-checkpoint resumes that enter the loop with no new updates.
    if args.synthetic_dataset:
        logger.info("Skipping final evaluation for synthetic dataset smoke test")
    elif final_evaluation_completed:
        logger.info(f"Final evaluation completed at update step {update_step}")
    else:
        logger.info("Running final evaluation")
        model.eval()
        import gc

        gc.collect()
        torch.cuda.empty_cache()

        total_loss, evaluated_on_tokens = evaluate_current_model(
            model=model,
            tokenizer=tokenizer,
            preprocess_batched=preprocess_batched,
            pad_idx=pad_idx,
            global_rank=global_rank,
            world_size=world_size,
            device=device,
            args=args,
            direct_mirror_c4=direct_mirror_c4,
        )

        if global_rank == 0:
            final_eval_payload = {
                "final_eval_loss": total_loss,
                "final_eval_perplexity": np.exp(total_loss),
                "final_eval_tokens": evaluated_on_tokens,
                "eval_loss": total_loss,
                "eval_perplexity": np.exp(total_loss),
                "eval_tokens": evaluated_on_tokens,
                "update_step": update_step,
                "global_step": global_step,
                "tokens_seen": tokens_seen,
            }
            wandb.log(final_eval_payload, step=update_step, commit=True)
            if metrics_writer is not None:
                metrics_writer.write("final_eval", final_eval_payload)
            logger.info(
                f"Eval loss and perplexity at step {update_step}: {total_loss}, {np.exp(total_loss)}"
            )

    if global_rank == 0 and metrics_writer is not None:
        metrics_writer.close()
    logger.info("Script finished successfully")
    print(f"Rank {global_rank} finished successfully")


if __name__ == "__main__":
    print("Starting script")
    args = parse_args(None)
    main(args)
