#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

MODEL_SIZE="${MODEL_SIZE:-130m}"
OPTIMIZER="${OPTIMIZER:-pa_adamw}"
PYTHON_BIN="${PYTHON_BIN:-python}"
case "${MODEL_SIZE}" in
    130m) DEFAULT_GPUS=2; DEFAULT_STEPS=20000; DEFAULT_KAPPA=35 ;;
    350m) DEFAULT_GPUS=4; DEFAULT_STEPS=60000; DEFAULT_KAPPA=70 ;;
    1b) DEFAULT_GPUS=4; DEFAULT_STEPS=10000; DEFAULT_KAPPA=35 ;;
    qwen25_0p5b) DEFAULT_GPUS=4; DEFAULT_STEPS=80000; DEFAULT_KAPPA=15 ;;
    *) printf 'Unsupported MODEL_SIZE: %s\n' "${MODEL_SIZE}" >&2; exit 2 ;;
esac
case "${OPTIMIZER}" in
    adamw|pa_adamw|muon|pa_muon) ;;
    *) printf 'Unsupported OPTIMIZER: %s\n' "${OPTIMIZER}" >&2; exit 2 ;;
esac

NPROC_PER_NODE="${NPROC_PER_NODE:-${DEFAULT_GPUS}}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-16}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
TRAIN_STEPS="${TRAIN_STEPS:-${DEFAULT_STEPS}}"
for name in NPROC_PER_NODE MICRO_BATCH_SIZE GLOBAL_BATCH_SIZE TRAIN_STEPS; do
    if [[ ! "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s must be a positive integer.\n' "${name}" >&2; exit 2
    fi
done
DENOMINATOR=$((NPROC_PER_NODE * MICRO_BATCH_SIZE))
if (( GLOBAL_BATCH_SIZE % DENOMINATOR != 0 )); then
    printf 'GLOBAL_BATCH_SIZE must be divisible by NPROC_PER_NODE * MICRO_BATCH_SIZE.\n' >&2
    exit 2
fi
ACCUMULATION=$((GLOBAL_BATCH_SIZE / DENOMINATOR))

# Example defaults, not a claim of an exact archived paper-run configuration.
if [[ "${MODEL_SIZE}" == 130m ]]; then
    if [[ "${OPTIMIZER}" == pa_adamw ]]; then DEFAULT_LR=0.0015; else DEFAULT_LR=0.001; fi
    if [[ "${OPTIMIZER}" == muon ]]; then DEFAULT_LR=0.012; fi
    if [[ "${OPTIMIZER}" == pa_muon ]]; then DEFAULT_LR=0.028; fi
    if [[ "${OPTIMIZER}" == pa_muon ]]; then DEFAULT_ADAM_LR=0.0056; else DEFAULT_ADAM_LR=0.0024; fi
else
    DEFAULT_LR=0.0008
    DEFAULT_ADAM_LR=0.0024
    if [[ "${OPTIMIZER}" == muon || "${OPTIMIZER}" == pa_muon ]]; then DEFAULT_LR=0.008; fi
fi
if [[ "${MODEL_SIZE}" == qwen25_0p5b ]]; then DEFAULT_ADAM_LR=0.00136; fi
LR="${LR:-${DEFAULT_LR}}"
ADAM_LR="${ADAM_LR:-${DEFAULT_ADAM_LR}}"
PA_APPLY_TO=qk
ENGINE="${OPTIMIZER}"
BASELINE_ENGINE="${BASELINE_ENGINE:-local}"
if [[ "${BASELINE_ENGINE}" != local && "${BASELINE_ENGINE}" != matched ]]; then
    printf 'BASELINE_ENGINE must be local or matched.\n' >&2; exit 2
fi
if [[ "${BASELINE_ENGINE}" == matched || "${MODEL_SIZE}" == qwen25_0p5b ]]; then
    if [[ "${OPTIMIZER}" == adamw ]]; then ENGINE=pa_adamw; PA_APPLY_TO=none; fi
    if [[ "${OPTIMIZER}" == muon ]]; then ENGINE=pa_muon; PA_APPLY_TO=none; fi
fi

ENTRYPOINT=torchrun_main_DDP.py
MODEL_CONFIG="configs/llama_${MODEL_SIZE}.json"
ROPE_BASE=10000
MODEL_ARGS=()
if [[ "${MODEL_SIZE}" == qwen25_0p5b ]]; then
    ENTRYPOINT=experiments/qwen25/train_qwen25.py
    MODEL_CONFIG=experiments/qwen25/configs/qwen2_5_0_5b_base.json
    ROPE_BASE=1000000
    MODEL_ARGS=(--use_hf_model)
fi

DATA_MODE="${DATA_MODE:-streaming}"
DATA_ARGS=()
case "${DATA_MODE}" in
    streaming)
        if [[ "${MODEL_SIZE}" == qwen25_0p5b ]]; then
            printf 'The preserved Qwen preflight requires DATA_MODE=local or synthetic.\n' >&2; exit 2
        fi
        DATA_ARGS=(--hf_dataset --hf_streaming_loader datasets)
        ;;
    local)
        DATA_ARGS=(--dataset_path "${DATASET_PATH:?Set DATASET_PATH}" \
            --dataset_manifest "${DATASET_MANIFEST:?Set DATASET_MANIFEST}")
        ;;
    synthetic) DATA_ARGS=(--synthetic_dataset) ;;
    *) printf 'DATA_MODE must be streaming, local, or synthetic.\n' >&2; exit 2 ;;
esac
TOKENIZER_ARGS=()
if [[ "${MODEL_SIZE}" == qwen25_0p5b ]]; then
    TOKENIZER_ARGS=(--tokenizer_repo_id Qwen/Qwen2.5-0.5B \
        --tokenizer_revision 060db6499f32faf8b98477b0a26969ef7d8b9987)
fi
if [[ -n "${TOKENIZER_PATH:-}" ]]; then
    TOKENIZER_ARGS+=(--tokenizer_name_or_path "${TOKENIZER_PATH}" \
        --tokenizer_manifest "${TOKENIZER_MANIFEST:?Set TOKENIZER_MANIFEST}")
elif [[ "${MODEL_SIZE}" == qwen25_0p5b && "${DATA_MODE}" != synthetic ]]; then
    printf 'Qwen requires TOKENIZER_PATH and TOKENIZER_MANIFEST.\n' >&2; exit 2
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export MUON_NS_COMPUTE_DTYPE="${NS_COMPUTE_DTYPE:-bfloat16}"
export PA_MUON_NS_COMPUTE_DTYPE="${NS_COMPUTE_DTYPE:-bfloat16}"
export TOKENIZERS_PARALLELISM=false
RUN_NAME="${RUN_NAME:-${MODEL_SIZE}_${OPTIMIZER}_${PA_LAMBDA_MAP:-position_energy_lf_raw}_seed${SEED:-42}}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${RUN_NAME}}"
COMMAND=("${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node "${NPROC_PER_NODE}"
    "${ENTRYPOINT}" --model_config "${MODEL_CONFIG}" --model_name "${RUN_NAME}"
    --optimizer "${ENGINE}" --batch_size "${MICRO_BATCH_SIZE}"
    --total_batch_size "${GLOBAL_BATCH_SIZE}" --gradient_accumulation "${ACCUMULATION}"
    --max_length "${MAX_LENGTH:-256}" --num_training_steps "${TRAIN_STEPS}"
    --warmup_steps "${WARMUP_STEPS:-$((TRAIN_STEPS / 10))}"
    --lr "${LR}" --adam_lr "${ADAM_LR}" --momentum "${MOMENTUM:-0.95}"
    --adam_beta_1 0.9 --adam_beta_2 0.95 --weight_decay "${WEIGHT_DECAY:-0.1}"
    --scheduler cosine --min_lr_ratio 0.0 --grad_clipping "${GRAD_CLIPPING:-1.0}"
    --dtype "${DTYPE:-bfloat16}" --workers 0 --seed "${SEED:-42}" --eval_seed "${EVAL_SEED:-${SEED:-42}}"
    --eval_every "${EVAL_EVERY:-500}" --eval_batch_size "${EVAL_BATCH_SIZE:-4}"
    --target_eval_tokens "${TARGET_EVAL_TOKENS:-262144}"
    --save_every "${SAVE_EVERY:-2000}" --save_dir "${OUTPUT_DIR}"
    --wandb_project_name "${WANDB_PROJECT_NAME:-pa-optimizers}"
    --muon_implementation local --pa_apply_to "${PA_APPLY_TO}"
    --pa_rope_base "${ROPE_BASE}" --pa_rope_pairing llama --pa_update_mode scale_rotate
    --pa_lambda_map "${PA_LAMBDA_MAP:-position_energy_lf_raw}"
    --pa_position_kappa "${PA_POSITION_KAPPA:-${DEFAULT_KAPPA}}"
    --pa_lambda_min "${PA_LAMBDA_MIN:-1.0}" --pa_lambda_max "${PA_LAMBDA_MAX:-4.0}"
    --pa_theta_clip "${PA_THETA_CLIP:-0}" --pa_scale_clip "${PA_SCALE_CLIP:-0}"
    --pa_radius_eps "${PA_RADIUS_EPS:-1e-8}" --pa_adamw_decay_order "${PA_ADAMW_DECAY_ORDER:-pa_then_decay}"
    --pa_muon_matrix_lr "${LR}" --pa_muon_qk_lr "${QK_LR:-${LR}}"
    --pa_muon_nonmatrix_lr "${ADAM_LR}" --pa_muon_momentum "${MOMENTUM:-0.95}"
    --pa_muon_ns_steps 5 --pa_muon_adjust_lr_fn original --pa_muon_decay_order "${PA_MUON_DECAY_ORDER:-pa_then_decay}"
    --pa_log_stats_every "${PA_LOG_STATS_EVERY:-256}"
    "${DATA_ARGS[@]}" "${TOKENIZER_ARGS[@]}" "${MODEL_ARGS[@]}" "$@")
if [[ "${ACTIVATION_CHECKPOINTING:-0}" == 1 ]]; then COMMAND+=(--activation_checkpointing); fi
if [[ "${KEEP_ONLY_LAST_MODEL:-0}" == 1 ]]; then COMMAND+=(--keep_only_last_model); fi
printf 'Role=%s Engine=%s GlobalBatch=%s Accumulation=%s\n' "${OPTIMIZER}" "${ENGINE}" "${GLOBAL_BATCH_SIZE}" "${ACCUMULATION}"
printf '%q ' "${COMMAND[@]}"; printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'Output already exists: %s. Choose a new OUTPUT_DIR or use the direct resume CLI.\n' "${OUTPUT_DIR}" >&2
    exit 2
fi
exec "${COMMAND[@]}"
