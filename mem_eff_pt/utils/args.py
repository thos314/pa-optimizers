import argparse
import math
import warnings
import torch

from mem_eff_pt.eff_pretraining.c4_data import (
    C4_PINNED_REVISION,
    T5_TOKENIZER_PINNED_REVISION,
    T5_TOKENIZER_REPO_ID,
)
from mem_eff_pt.eff_pretraining import args_utils, training_utils


_DEFAULT_PA_POSITION_OFFSETS = (1, 2, 4, 8, 16, 32, 64, 128)


def _parse_pa_position_offsets(value):
    items = value.split(",")
    if not items or any(not item.strip() for item in items):
        raise argparse.ArgumentTypeError(
            "pa_position_offsets must be a comma-separated list without empty items"
        )
    try:
        parsed = tuple(int(item.strip()) for item in items)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "pa_position_offsets must be a comma-separated list of integers"
        ) from exc
    if not parsed:
        raise argparse.ArgumentTypeError("pa_position_offsets must not be empty")
    return parsed


def _parse_pa_position_weights(value):
    items = value.split(",")
    if not items or any(not item.strip() for item in items):
        raise argparse.ArgumentTypeError(
            "pa_position_weights must be a comma-separated list without empty items"
        )
    try:
        parsed = tuple(float(item.strip()) for item in items)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "pa_position_weights must be a comma-separated list of numbers"
        ) from exc
    if not parsed:
        raise argparse.ArgumentTypeError("pa_position_weights must not be empty")
    return parsed


def parse_args(args):
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow_partial_c4_train", action="store_true")

    
    parser.add_argument("--debug", action='store_true')
    
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument(
        "--dataset_manifest",
        type=str,
        default=None,
        help=(
            "Ordered local C4 snapshot manifest. Required with --dataset_path "
            "unless --hf_dataset is used."
        ),
    )
    parser.add_argument(
        "--dataset_revision",
        type=str,
        default=C4_PINNED_REVISION,
        help="Full immutable allenai/c4 commit used by online or local streaming.",
    )
    parser.add_argument(
        "--tokenizer_name_or_path",
        type=str,
        default=T5_TOKENIZER_REPO_ID,
        help="Pinned tokenizer repo ID or a verified local snapshot directory.",
    )
    parser.add_argument(
        "--tokenizer_repo_id",
        type=str,
        default=T5_TOKENIZER_REPO_ID,
        help="Expected Hub repo ID recorded in tokenizer provenance/manifests.",
    )
    parser.add_argument(
        "--tokenizer_manifest",
        type=str,
        default=None,
        help="Tokenizer snapshot manifest; required when tokenizer_name_or_path is local.",
    )
    parser.add_argument(
        "--tokenizer_revision",
        type=str,
        default=T5_TOKENIZER_PINNED_REVISION,
        help="Full immutable tokenizer commit used by online or local loading.",
    )
    
    parser.add_argument("--eval_at_begining", default=False, action="store_true")
    
    parser.add_argument("--start_tokenizing_idx", type=int, default=0)
    
    parser.add_argument("--no_slice", default=False, action="store_true")
    
    parser.add_argument("--adj_lr_muon", action='store_true')

    parser.add_argument("--keep_only_last_model", default=False, action="store_true")
    
    parser.add_argument("--adam_lr", type=float, default=2e-2) 
    parser.add_argument("--momentum", type=float, default=0.9) 
    parser.add_argument("--adam_beta_1", type=float, default=0.9) 
    parser.add_argument("--adam_beta_2", type=float, default=0.999) 
    parser.add_argument("--pa_rope_base", type=float, default=10000.0)
    parser.add_argument(
        "--pa_rope_pairing",
        type=str,
        default="llama",
        choices=["llama", "adjacent"],
        help="RoPE pair layout for PositionAwareAdam. The local LLaMA code uses 'llama'.",
    )
    parser.add_argument(
        "--pa_apply_to",
        type=str,
        default="qk",
        choices=["qk", "q", "k", "none"],
        help=(
            "Select which RoPE projection weights receive the PA transform. "
            "'none' keeps the same custom optimizer family but bypasses PA, "
            "providing an implementation-matched control."
        ),
    )
    parser.add_argument(
        "--pa_adamw_decay_order",
        type=str,
        default="decay_then_pa",
        choices=["pa_then_decay", "decay_then_pa"],
        help=(
            "Composition order for PA-AdamW Q/K weight decay and PA geometry. "
            "'decay_then_pa' preserves the historical PA-AdamW behavior and "
            "computes the PA retraction from the decayed parameter. "
            "'pa_then_decay' computes the PA direction from the pre-decay "
            "parameter, then applies decoupled decay followed by that direction, "
            "matching PA-Muon's ordering semantics."
        ),
    )
    parser.add_argument(
        "--pa_lambda_map",
        type=str,
        default="position_energy_lf_raw",
        choices=[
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
        ],
        help=(
            "Frequency-to-lambda mapping used by PositionAwareAdam. "
            "rope_theta_raw uses the original RoPE inverse frequency directly, "
            "lambda_i=theta_i, without interpolation or range clipping."
        ),
    )
    parser.add_argument("--pa_lambda_min", type=float, default=1.0)
    parser.add_argument("--pa_lambda_max", type=float, default=4.0)
    parser.add_argument(
        "--pa_position_kappa",
        type=float,
        default=15.0,
        help="Raw position-energy strength in lambda_sq = 1 + kappa * S.",
    )
    parser.add_argument(
        "--pa_position_offsets",
        type=_parse_pa_position_offsets,
        default=_DEFAULT_PA_POSITION_OFFSETS,
        help="Comma-separated positive integer offsets for multiscale energy.",
    )
    parser.add_argument(
        "--pa_position_weights",
        type=_parse_pa_position_weights,
        default=None,
        help=(
            "Comma-separated nonnegative multiscale weights. The shared profile "
            "constructor normalizes them once. When omitted, uniform "
            "weights are generated for the configured offsets."
        ),
    )
    parser.add_argument(
        "--pa_position_logcomp_match",
        type=str,
        default="range",
        choices=["range", "mean"],
        help="Use the requested lambda range or mean-match the Current PA profile.",
    )
    parser.add_argument(
        "--pa_position_mean_reference_map",
        type=str,
        default="log_clip",
        choices=["log_clip"],
        help="Reference mapping used by constant/mean-matched profiles.",
    )
    parser.add_argument(
        "--pa_position_mean_tolerance",
        type=float,
        default=1e-12,
        help="Absolute mean-angular-multiplier tolerance for deterministic bisection.",
    )
    parser.add_argument(
        "--pa_lambda_permutation",
        type=str,
        default="original",
        choices=["original", "reverse", "random"],
        help=(
            "Reassign the values produced by pa_lambda_map across RoPE pairs "
            "without changing their multiset."
        ),
    )
    parser.add_argument(
        "--pa_lambda_permutation_seed",
        type=int,
        default=0,
        help=(
            "Dedicated fixed seed for pa_lambda_permutation=random; independent "
            "of the training seed."
        ),
    )
    parser.add_argument(
        "--pa_precondition_scope",
        type=str,
        default="angular",
        choices=["angular", "radial", "both"],
        help=(
            "Select which scale_rotate loss-driven components receive the "
            "RoPE lambda^2 preconditioner. 'angular' preserves the historical behavior."
        ),
    )
    parser.add_argument(
        "--pa_frequency_objective",
        type=str,
        default="custom",
        choices=[
            "effective_position_alignment",
            "low_frequency_favoring",
            "custom",
        ],
        help=(
            "Frequency objective used only by "
            "pa_lambda_map=tangent_log_interp."
        ),
    )
    parser.add_argument(
        "--pa_frequency_strength",
        type=float,
        default=0.1,
        help=(
            "One-sided frequency-prior strength used by objective A/B. "
            "Objective A: high=1, low=1-strength. "
            "Objective B: high=1-strength, low=1."
        ),
    )
    parser.add_argument(
        "--pa_tangent_multiplier_high",
        type=float,
        default=1.0,
        help=(
            "Tangential Adam-direction multiplier at the highest "
            "RoPE frequency. Used only when "
            "pa_frequency_objective=custom."
        ),
    )
    parser.add_argument(
        "--pa_tangent_multiplier_low",
        type=float,
        default=1.0,
        help=(
            "Tangential Adam-direction multiplier at the lowest "
            "RoPE frequency. Used only when "
            "pa_frequency_objective=custom."
        ),
    )
    parser.add_argument(
        "--pa_update_mode",
        type=str,
        default="scale_rotate",
        choices=[
            "scale_rotate",
            "first_order",
            "first_order_regularized",
            "polar_riemannian",
            "polar_riemannian_adamw",
            "score_sensitivity_polar_riemannian_adamw",
            "lambda_metric_polar_riemannian_adamw",
        ],
        help=(
            "PA update discretization. 'scale_rotate' uses the original finite "
            "scale/rotation update; 'first_order' uses its Cartesian first-order "
            "additive approximation; 'first_order_regularized' uses the "
            "small-radius regularized first-order approximation; "
            "'polar_riemannian_adamw' keeps Adam moments in the RoPE pair "
            "polar frame; 'score_sensitivity_polar_riemannian_adamw' enables "
            "the score-sensitivity metric on top of it; "
            "'lambda_metric_polar_riemannian_adamw' enables the deterministic "
            "lambda(theta)^2 metric on top of it."
        ),
    )
    parser.add_argument(
        "--pa_tau_ratio",
        type=float,
        default=0.01,
        help="Per-parameter tau^2 ratio used only by pa_update_mode=first_order_regularized.",
    )
    parser.add_argument(
        "--pa_theta_clip",
        type=float,
        default=0.25,
        help=(
            "Clip the scale_rotate PA rotation angle. Only active when "
            "pa_update_mode=scale_rotate; ignored by first_order and "
            "first_order_regularized."
        ),
    )
    parser.add_argument(
        "--pa_scale_clip",
        type=float,
        default=0.25,
        help=(
            "Clip the scale_rotate PA relative radial step. Only active when "
            "pa_update_mode=scale_rotate; ignored by first_order and "
            "first_order_regularized."
        ),
    )
    parser.add_argument("--pa_radius_eps", type=float, default=1e-8)
    parser.add_argument("--pa_r_floor", type=float, default=1e-2)
    parser.add_argument("--pa_r_hard_min", type=float, default=1e-6)
    parser.add_argument("--pa_r_sqrt_eps", type=float, default=1e-12)
    parser.add_argument("--pa_radial_lr_mult", type=float, default=1.0)
    parser.add_argument("--pa_angular_lr_mult", type=float, default=1.0)
    parser.add_argument(
        "--pa_polar_warmup_steps",
        type=int,
        default=-1,
        help="-1 inherits --warmup_steps, 0 disables polar warmup, >0 uses that many steps.",
    )
    parser.add_argument("--pa_trust_region", default=True, action="store_true")
    parser.add_argument("--no_pa_trust_region", dest="pa_trust_region", action="store_false")
    parser.add_argument("--pa_preserve_direction", default=True, action="store_true")
    parser.add_argument("--no_pa_preserve_direction", dest="pa_preserve_direction", action="store_false")
    parser.add_argument("--pa_trust_radial_relative", type=float, default=5e-2)
    parser.add_argument("--pa_trust_angular_max", type=float, default=2e-2)
    parser.add_argument("--pa_independent_phi_clip", default=False, action="store_true")
    parser.add_argument("--pa_independent_radial_clip", default=False, action="store_true")
    parser.add_argument("--pa_transport_momentum", default=True, action="store_true")
    parser.add_argument("--no_pa_transport_momentum", dest="pa_transport_momentum", action="store_false")
    parser.add_argument("--pa_transport_second_moment", default=True, action="store_true")
    parser.add_argument("--no_pa_transport_second_moment", dest="pa_transport_second_moment", action="store_false")
    parser.add_argument(
        "--pa_log_stats_every",
        type=int,
        default=0,
        help="Log PositionAwareAdam lambda/rho/phi distributions to wandb every N update steps. 0 disables it.",
    )
    parser.add_argument(
        "--pa_log_stats_samples",
        type=int,
        default=4096,
        help="Approximate number of sampled rho/phi values logged per PositionAwareAdam step.",
    )
    parser.add_argument("--pa_score_metric", default=False, action="store_true")
    parser.add_argument("--pa_lambda_metric", default=False, action="store_true")
    parser.add_argument("--pa_score_metric_interval", type=int, default=10)
    parser.add_argument("--pa_score_metric_num_pairs", type=int, default=512)
    parser.add_argument("--pa_score_metric_beta", type=float, default=0.99)
    parser.add_argument("--pa_score_metric_power", type=float, default=0.5)
    parser.add_argument("--pa_score_metric_a_min", type=float, default=0.25)
    parser.add_argument("--pa_score_metric_a_max", type=float, default=4.0)
    parser.add_argument("--pa_score_metric_eps", type=float, default=1e-12)
    parser.add_argument("--pa_score_metric_warmup_steps", type=int, default=200)
    parser.add_argument("--pa_score_metric_share_qk", default=False, action="store_true")
    
    # stream huggingface dataset instead of local
    parser.add_argument("--hf_dataset", default=False, action="store_true")
    parser.add_argument(
        "--hf_endpoint",
        type=str,
        default=None,
        help="Hugging Face Hub endpoint. Use https://hf-mirror.com on servers that need the mirror.",
    )
    parser.add_argument(
        "--hf_streaming_loader",
        type=str,
        default="datasets",
        choices=["datasets", "direct"],
        help=(
            "Loader used when --hf_dataset and --hf_endpoint are set. "
            "'datasets' uses Hugging Face datasets streaming with the mirror endpoint; "
            "'direct' streams C4 shard URLs with the local urllib/gzip reader."
        ),
    )
    parser.add_argument(
        "--require_hf_mirror",
        default=False,
        action="store_true",
        help=(
            "Fail closed unless online data uses https://hf-mirror.com with the "
            "direct C4 shard streamer and all Hugging Face offline flags disabled."
        ),
    )
    parser.add_argument(
        "--synthetic_dataset",
        default=False,
        action="store_true",
        help="Use random token batches for offline smoke tests; skips Hugging Face data and tokenizer.",
    )
    
    parser.add_argument("--wandb_project_name", type=str)
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--model_config", type=str, required=True)
    parser.add_argument("--use_hf_model", default=False, action="store_true")
    parser.add_argument(
        "--model_init_fingerprint",
        type=str,
        default="none",
        choices=["none", "full"],
        help=(
            "Optionally SHA256 every initialized parameter before optimizer state "
            "is created. Use 'full' for numerical gates, not routine long runs."
        ),
    )
    parser.add_argument(
        "--disable_emergency_checkpoint",
        default=False,
        action="store_true",
        help=(
            "Do not save a model/optimizer snapshot on signals or uncaught errors. "
            "Use only for disposable capacity probes where an expected OOM must "
            "not publish a multi-GB emergency checkpoint."
        ),
    )
    parser.add_argument("--continue_from", type=str, default=None)
    parser.add_argument(
        "--resume_model_only",
        action="store_true",
        help=(
            "Load only model weights from --continue_from and start with a fresh "
            "optimizer, scheduler, counters, and data position."
        ),
    )
    parser.add_argument(
        "--allow_audited_data_error_resume",
        action="store_true",
        help=(
            "Permit full resume from an emergency checkpoint only when its "
            "metadata proves an update boundary and its recorded exception is "
            "an audited remote-data HTTP/range-read failure."
        ),
    )
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--gradient_accumulation", type=int, default=None)
    parser.add_argument("--total_batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "pa_adamw", "muon", "pa_muon"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--pa_muon_matrix_lr",
        type=float,
        default=None,
        help=(
            "Base learning rate for non-Q/K hidden-layer matrices optimized by "
            "Muon. Defaults to --lr."
        ),
    )
    parser.add_argument(
        "--pa_muon_qk_lr",
        type=float,
        default=None,
        help="Base learning rate for Q/K PA-Muon matrices. Defaults to --lr.",
    )
    parser.add_argument(
        "--pa_muon_nonmatrix_lr",
        type=float,
        default=None,
        help=(
            "Base learning rate for AdamW fallback parameters, including "
            "embeddings and lm_head. Defaults to --lr."
        ),
    )
    parser.add_argument(
        "--pa_muon_momentum",
        type=float,
        default=0.95,
        help="Momentum coefficient for Muon and PA-Muon matrix groups (default: 0.95).",
    )
    parser.add_argument(
        "--pa_muon_nesterov",
        dest="pa_muon_nesterov",
        action="store_true",
        default=True,
        help="Use Nesterov momentum for Muon and PA-Muon matrix updates (default).",
    )
    parser.add_argument(
        "--no_pa_muon_nesterov",
        dest="pa_muon_nesterov",
        action="store_false",
        help="Disable Nesterov momentum for Muon and PA-Muon matrix updates.",
    )
    parser.add_argument(
        "--pa_muon_ns_steps",
        type=int,
        default=5,
        help="Number of quintic Newton-Schulz iterations (default: 5).",
    )
    parser.add_argument(
        "--pa_muon_adjust_lr_fn",
        type=str,
        default="match_rms_adamw",
        choices=["original", "match_rms_adamw", "spectral_unclamped"],
        help="Shape-dependent Muon update-scale adjustment.",
    )
    parser.add_argument(
        "--pa_muon_eps",
        type=float,
        default=1e-7,
        help="Positive Frobenius-normalization floor used by Muon (default: 1e-7).",
    )
    parser.add_argument(
        "--pa_muon_adamw_eps",
        type=float,
        default=1e-8,
        help="AdamW epsilon for PA-Muon's non-matrix fallback parameters.",
    )
    parser.add_argument(
        "--pa_muon_decay_order",
        type=str,
        default="pa_then_decay",
        choices=["pa_then_decay", "decay_then_pa"],
        help=(
            "Composition order for PA-Muon Q/K weight decay and PA geometry. "
            "'pa_then_decay' preserves the historical behavior: compute PA from "
            "the pre-decay parameter, then apply decoupled decay and the effective "
            "PA direction. 'decay_then_pa' computes the PA retraction from the "
            "decayed parameter, matching PA-AdamW's geometric ordering."
        ),
    )
    parser.add_argument(
        "--muon_implementation",
        type=str,
        default="auto",
        choices=["auto", "local", "external"],
        help=(
            "Implementation used by optimizer=muon. 'local' is reproducible "
            "across environments; 'auto' preserves historical behavior."
        ),
    )
    parser.add_argument(
        "--muon_adamw_eps",
        type=float,
        default=1e-8,
        help="AdamW epsilon for optimizer=muon's auxiliary non-Muon group.",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["linear", "cosine", "cosine_restarts","cosine_quick_recovery"],
    )
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--activation_checkpointing", action="store_true")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=1_000)
    parser.add_argument("--eval_every", type=int, default=5_000)
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=None,
        help="Batch size used only for evaluation. Defaults to min(batch_size, 8) to reduce eval memory pressure.",
    )
    parser.add_argument(
        "--target_eval_tokens",
        type=int,
        default=262_144,
        help="Approximate number of non-pad tokens used per evaluation.",
    )
    parser.add_argument(
        "--stream_shuffle_buffer_size",
        type=int,
        default=0,
        help="CPU-side buffer size for direct C4 streaming shuffle. 0 disables it.",
    )
    parser.add_argument(
        "--shuffle_buffer_size",
        type=int,
        default=10000,
        help="Shuffle buffer size for Hugging Face datasets C4 streaming loader.",
    )
    parser.add_argument(
        "--stream_shuffle_seed",
        type=int,
        default=42,
        help="Seed for direct C4 streaming shard/buffer shuffle.",
    )
    parser.add_argument(
        "--stream_shard_shuffle",
        default=False,
        action="store_true",
        help="Shuffle direct C4 shard order deterministically before streaming.",
    )
    parser.add_argument(
        "--stream_shard_offset",
        type=int,
        default=0,
        help="Rotate direct C4 shard order by this offset before streaming.",
    )
    parser.add_argument(
        "--num_training_steps",
        type=int,
        default=10_000,
        help="Number of **update steps** to train for. "
        "Notice that gradient accumulation is taken into account.",
    )
    parser.add_argument(
        "--max_train_tokens",
        type=training_utils.max_train_tokens_to_number,
        default=None,
        help="Number of tokens to train on. Overwrites num_training_steps. "
        "You can use M and B suffixes, e.g. 100M or 1B.",
    )
    parser.add_argument("--save_every", type=int, default=10_000)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--tags", type=str, default=None)
    parser.add_argument("--ablation_stage", type=str, default=None)
    parser.add_argument("--ablation_case", type=str, default=None)
    parser.add_argument("--ablation_run_id", type=str, default=None)
    parser.add_argument("--ablation_code_fingerprint", type=str, default=None)
    parser.add_argument("--ablation_runtime_fingerprint", type=str, default=None)
    parser.add_argument("--ablation_fairness_fingerprint", type=str, default=None)
    parser.add_argument("--ablation_expected_cases", type=str, default=None)
    parser.add_argument("--ablation_expected_seeds", type=str, default=None)
    parser.add_argument("--ablation_expected_lrs", type=str, default=None)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16" if torch.cuda.is_bf16_supported() else "float32",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval_seed",
        type=int,
        default=None,
        help="Validation-stream shuffle seed. Defaults to --seed for compatibility.",
    )
    parser.add_argument("--name", type=str, default="test")
    parser.add_argument("--grad_clipping", type=float, default=0.0)
    # beta1 for sgd
    # disable ddp, single_gpu
    parser.add_argument("--single_gpu", default=False, action="store_true")

    parser.add_argument(
        "--distributed_type", type=str, default="ddp", choices=["ddp"]
    )

    args = parser.parse_args(args)

    for lr_name in (
        "pa_muon_matrix_lr",
        "pa_muon_qk_lr",
        "pa_muon_nonmatrix_lr",
    ):
        if getattr(args, lr_name) is None:
            setattr(args, lr_name, args.lr)
        if getattr(args, lr_name) < 0.0:
            parser.error(f"--{lr_name} must be >= 0")

    if not 0.0 <= args.pa_muon_momentum < 1.0:
        parser.error("--pa_muon_momentum must satisfy 0 <= value < 1")
    if not 1 <= args.pa_muon_ns_steps < 100:
        parser.error("--pa_muon_ns_steps must satisfy 1 <= value < 100")
    if args.pa_muon_eps <= 0.0:
        parser.error("--pa_muon_eps must be > 0")
    if args.pa_muon_adamw_eps <= 0.0:
        parser.error("--pa_muon_adamw_eps must be > 0")
    if args.muon_adamw_eps <= 0.0:
        parser.error("--muon_adamw_eps must be > 0")
    if args.resume_model_only and args.continue_from is None:
        parser.error("--resume_model_only requires --continue_from")
    if args.allow_audited_data_error_resume and args.continue_from is None:
        parser.error("--allow_audited_data_error_resume requires --continue_from")
    if args.allow_audited_data_error_resume and args.resume_model_only:
        parser.error(
            "--allow_audited_data_error_resume is only valid for a full-state resume"
        )

    if args.pa_update_mode == "score_sensitivity_polar_riemannian_adamw":
        args.pa_update_mode = "polar_riemannian_adamw"
        args.pa_score_metric = True

    if args.pa_update_mode == "lambda_metric_polar_riemannian_adamw":
        args.pa_update_mode = "polar_riemannian_adamw"
        args.pa_lambda_metric = True

    if args.pa_score_metric and args.pa_lambda_metric:
        parser.error("--pa_score_metric and --pa_lambda_metric cannot be enabled at the same time.")
    if (args.pa_score_metric or args.pa_lambda_metric) and args.pa_apply_to != "qk":
        parser.error("PA score/lambda metrics currently require --pa_apply_to=qk.")
    if args.pa_lambda_permutation_seed < 0:
        parser.error("--pa_lambda_permutation_seed must be >= 0")

    if not math.isfinite(args.pa_position_kappa) or args.pa_position_kappa < 0.0:
        parser.error("--pa_position_kappa must be finite and >= 0")
    position_offsets = tuple(args.pa_position_offsets)
    position_weights = (
        (1.0,) * len(position_offsets)
        if args.pa_position_weights is None
        else tuple(args.pa_position_weights)
    )
    if not position_offsets or any(offset <= 0 for offset in position_offsets):
        parser.error("--pa_position_offsets must contain positive integers")
    if len(set(position_offsets)) != len(position_offsets):
        parser.error("--pa_position_offsets must not contain duplicate values")
    if (
        args.pa_lambda_map
        in {
            "position_energy_multiscale_raw",
            "position_energy_multiscale_logcomp",
        }
        and max(position_offsets) > args.max_length - 1
    ):
        parser.error(
            "--pa_position_offsets cannot exceed max_length - 1 "
            f"({args.max_length - 1})"
        )
    if len(position_weights) != len(position_offsets):
        parser.error(
            "--pa_position_weights must have the same length as "
            "--pa_position_offsets"
        )
    if any((not math.isfinite(weight)) or weight < 0.0 for weight in position_weights):
        parser.error("--pa_position_weights must contain finite nonnegative values")
    position_weight_sum = math.fsum(position_weights)
    if not math.isfinite(position_weight_sum) or position_weight_sum <= 0.0:
        parser.error("--pa_position_weights must have a positive finite sum")
    args.pa_position_offsets = list(position_offsets)
    # Preserve the configured representation in run metadata/checkpoints.  The
    # shared float64 profile constructor owns the sole normalization step.
    args.pa_position_weights = list(position_weights)
    if (
        args.pa_position_logcomp_match == "mean"
        and args.pa_lambda_map != "position_energy_multiscale_logcomp"
    ):
        parser.error(
            "--pa_position_logcomp_match=mean is only valid with "
            "--pa_lambda_map=position_energy_multiscale_logcomp"
        )
    if (
        not math.isfinite(args.pa_position_mean_tolerance)
        or args.pa_position_mean_tolerance <= 0.0
    ):
        parser.error("--pa_position_mean_tolerance must be finite and > 0")

    if not 0.0 <= args.pa_frequency_strength < 1.0:
        parser.error("--pa_frequency_strength must satisfy 0 <= value < 1")
    if args.pa_frequency_strength > 0.2:
        warnings.warn(
            "--pa_frequency_strength is greater than 0.2; this is allowed but may be a strong prior.",
            stacklevel=2,
        )
    if args.pa_tangent_multiplier_high <= 0.0:
        parser.error("--pa_tangent_multiplier_high must be > 0")
    if args.pa_tangent_multiplier_low <= 0.0:
        parser.error("--pa_tangent_multiplier_low must be > 0")
    if args.pa_r_floor <= 0.0:
        parser.error("--pa_r_floor must be > 0")
    if args.pa_r_hard_min < 0.0:
        parser.error("--pa_r_hard_min must be >= 0")
    if args.pa_r_sqrt_eps <= 0.0:
        parser.error("--pa_r_sqrt_eps must be > 0")
    if args.pa_radial_lr_mult < 0.0:
        parser.error("--pa_radial_lr_mult must be >= 0")
    if args.pa_angular_lr_mult < 0.0:
        parser.error("--pa_angular_lr_mult must be >= 0")
    if args.pa_polar_warmup_steps < -1:
        parser.error("--pa_polar_warmup_steps must be -1, 0, or > 0")
    if args.pa_trust_radial_relative <= 0.0:
        parser.error("--pa_trust_radial_relative must be > 0")
    if args.pa_trust_angular_max <= 0.0:
        parser.error("--pa_trust_angular_max must be > 0")
    if args.pa_score_metric_interval < 1:
        parser.error("--pa_score_metric_interval must be >= 1")
    if args.pa_score_metric_num_pairs < 1:
        parser.error("--pa_score_metric_num_pairs must be >= 1")
    if not 0.0 <= args.pa_score_metric_beta < 1.0:
        parser.error("--pa_score_metric_beta must satisfy 0 <= value < 1")
    if args.pa_score_metric_power < 0.0:
        parser.error("--pa_score_metric_power must be >= 0")
    if args.pa_score_metric_a_min <= 0.0:
        parser.error("--pa_score_metric_a_min must be > 0")
    if args.pa_score_metric_a_max < args.pa_score_metric_a_min:
        parser.error("--pa_score_metric_a_max must be >= --pa_score_metric_a_min")
    if args.pa_score_metric_eps <= 0.0:
        parser.error("--pa_score_metric_eps must be > 0")
    if args.pa_score_metric_warmup_steps < 0:
        parser.error("--pa_score_metric_warmup_steps must be >= 0")

    if args.eval_seed is None:
        args.eval_seed = args.seed

    args = args_utils.check_args_torchrun_main(args)

    return args
