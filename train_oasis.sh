#!/usr/bin/env bash
# Generic OASIS DDP training launcher (LIBERO / CALVIN / custom RLDS datasets).
#
# Usage examples:
#   GPUS=0,1,2,3 DATASET=libero_spatial_w_traj DATA_ROOT=/path/to/oasis_training_dataset bash train_oasis.sh
#   GPUS=0,1,2,3 DATASET=libero_10_w_traj DATA_ROOT=/path/to/oasis_training_dataset bash train_oasis.sh
#   GPUS=0,1,2,3 DATASET=calvin_w_traj DATA_ROOT=/path/to/oasis_training_dataset bash train_oasis.sh

set -euo pipefail

GPUS="${GPUS:-0,1,2,3}"
DATASET="${DATASET:-libero_spatial_w_traj}"
DATA_ROOT="${DATA_ROOT:-datasets/rlds}"
RUN_ROOT="${RUN_ROOT:-runs}"
VLM_PATH="${VLM_PATH:-pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b}"
CONFIG_DIR="${CONFIG_DIR:-pretrained_models/configs}"
DEPTH_CKPT="${DEPTH_CKPT:-pretrained_models/DA3METRIC-LARGE}"

MAX_STEPS="${MAX_STEPS:-}"
SAVE_FREQ="${SAVE_FREQ:-10000}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
LR="${LR:-2e-4}"
LR_TOTAL_STEPS="${LR_TOTAL_STEPS:-}"
TRAJ_LAMBDA="${TRAJ_LAMBDA:-0.1}"

USE_SWANLAB="${USE_SWANLAB:-False}"
SWANLAB_MODE="${SWANLAB_MODE:-local}"
SWANLAB_ENTITY="${SWANLAB_ENTITY:-local}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-oasis-${DATASET}}"
BACKGROUND="${BACKGROUND:-0}"

NPROC=$(echo "$GPUS" | awk -F, '{print NF}')
# The main-table runs used 16 samples per rank on four GPUs.
if [[ -z "${BATCH_SIZE:-}" && -n "${GLOBAL_BATCH_TARGET:-}" ]]; then
    BATCH_SIZE=$((GLOBAL_BATCH_TARGET / NPROC / GRAD_ACCUM))
fi
BATCH_SIZE="${BATCH_SIZE:-16}"
if (( BATCH_SIZE < 1 )); then
    echo "BATCH_SIZE must be positive" >&2
    exit 1
fi

CURRENT_TIME=$(date +"%Y%m%d-%H%M%S")
mkdir -p logs
LOG_FILE="logs/train_${DATASET}_${CURRENT_TIME}.log"

CMD=(
    env CUDA_VISIBLE_DEVICES="$GPUS"
    torchrun --standalone --nnodes 1 --nproc-per-node "$NPROC"
    scripts/train.py
    --vlm_path "$VLM_PATH"
    --config_dir "$CONFIG_DIR"
    --data_root_dir "$DATA_ROOT"
    --dataset_name "$DATASET"
    --run_root_dir "$RUN_ROOT"
    --depth_ckpt_path "$DEPTH_CKPT"
    --batch_size "$BATCH_SIZE"
    --grad_accumulation_steps "$GRAD_ACCUM"
    --learning_rate "$LR"
    --save_freq "$SAVE_FREQ"
    --traj_lambda "$TRAJ_LAMBDA"
    --use_swanlab "$USE_SWANLAB"
    --swanlab_mode "$SWANLAB_MODE"
    --swanlab_entity "$SWANLAB_ENTITY"
    --swanlab_project "$SWANLAB_PROJECT"
    --run_id_note "${CURRENT_TIME}"
)

if [[ -n "${MAX_STEPS:-}" ]]; then
    CMD+=(--max_steps "$MAX_STEPS")
fi
if [[ -n "${LR_TOTAL_STEPS:-}" ]]; then
    CMD+=(--lr_total_steps "$LR_TOTAL_STEPS")
fi
if [[ -n "${LR_WARMUP_STEPS:-}" ]]; then
    CMD+=(--lr_warmup_steps "$LR_WARMUP_STEPS")
fi
if [[ -n "${LR_END:-}" ]]; then
    CMD+=(--lr_end "$LR_END")
fi
if [[ -n "${MAX_GRAD_NORM:-}" ]]; then
    CMD+=(--max_grad_norm "$MAX_GRAD_NORM")
fi

if [[ -n "${LR_SCHEDULE:-}" ]]; then
    CMD+=(--lr_schedule "$LR_SCHEDULE")
fi
if [[ -n "${USE_ACTION_QUERY_NOISE:-}" ]]; then
    CMD+=(--use_action_query_noise "$USE_ACTION_QUERY_NOISE")
fi
if [[ -n "${FAST_PIPELINE:-}" ]]; then
    CMD+=(--fast_pipeline "$FAST_PIPELINE")
fi
if [[ -n "${USE_FLASH_ATTN:-}" ]]; then
    CMD+=(--use_flash_attn "$USE_FLASH_ATTN")
fi
if [[ -n "${USE_SDPA_HEADS:-}" ]]; then
    CMD+=(--use_sdpa_heads "$USE_SDPA_HEADS")
fi
if [[ -n "${CUDNN_BENCHMARK:-}" ]]; then
    CMD+=(--cudnn_benchmark "$CUDNN_BENCHMARK")
fi
if [[ -n "${ALLOW_TF32:-}" ]]; then
    CMD+=(--allow_tf32 "$ALLOW_TF32")
fi
if [[ -n "${FUSED_ADAMW:-}" ]]; then
    CMD+=(--fused_adamw "$FUSED_ADAMW")
fi
if [[ -n "${EXCLUDE_UNUSED_LORA:-}" ]]; then
    CMD+=(--exclude_unused_lora "$EXCLUDE_UNUSED_LORA")
fi
if [[ -n "${COMPILE_DEPTH:-}" ]]; then
    CMD+=(--compile_depth "$COMPILE_DEPTH")
fi
if [[ -n "${GRAD_CHECKPOINTING:-}" ]]; then
    CMD+=(--grad_checkpointing "$GRAD_CHECKPOINTING")
fi
if [[ -n "${NUM_INSTR_HEADS:-}" ]]; then
    CMD+=(--num_instr_heads "$NUM_INSTR_HEADS")
fi
if [[ -n "${INSTR_POOLER_SCALE:-}" ]]; then
    CMD+=(--instr_pooler_scale "$INSTR_POOLER_SCALE")
fi
if [[ -n "${INSTR_POOLER_STRIP_PREFIX:-}" ]]; then
    CMD+=(--instr_pooler_strip_prefix "$INSTR_POOLER_STRIP_PREFIX")
fi
if [[ -n "${TRAJ_ROTATION_REPR:-}" ]]; then
    CMD+=(--traj_rotation_repr "$TRAJ_ROTATION_REPR")
fi
CMD+=("$@")

if [ "$BACKGROUND" = "1" ]; then
    nohup "${CMD[@]}" > "$LOG_FILE" 2>&1 &
    PID=$!
    echo "$PID" > "${LOG_FILE%.log}.pid"
    echo "Training started in background (PID=$PID, log=$LOG_FILE)"
else
    "${CMD[@]}" 2>&1 | tee "$LOG_FILE"
fi
