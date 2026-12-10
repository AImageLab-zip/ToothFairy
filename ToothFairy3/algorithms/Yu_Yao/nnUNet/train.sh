#!/usr/bin/env bash

# One GPU per fold: each GPU runs LR/WD grid search for its fold sequentially; different folds run in parallel
# Editable sections: paths, dataset & config, GPU/FOLD mapping, hyperparameters to search

# Paths (modify as needed)
export nnUNet_raw=../data/nnUNet_raw
export nnUNet_preprocessed=../data/nnUNet_preprocessed
BASE_RESULTS=nnUNet_results

# Dataset & config (modify as needed)
DATASET=532
CONFIG=3d_fullres
# Specify one-to-one mapping between folds and GPUs (lengths must match)
FOLDS=(0 1 2 3 4)
GPU_IDS=(0 1 2 3 4)

# W&B (optional)
export NNUNET_WANDB=online
export NNUNET_WANDB_PROJECT=nnUNet
# export NNUNET_WANDB_ENTITY=your_entity
export WANDB_MODE="online"                # Set mode (online/offline)
export WANDB_RESUME="allow"

# Grid: learning rate and weight decay (edit as needed)
LR_LIST=(0.01 0.005 0.001)
WD_LIST=(3e-5 1e-4 3e-4)

LR_LIST=0.0003
WD_LIST=5e-5

# Trainer (use AdamW)
TRAINER=nnUNetTrainerAdam

# Additional training controls (optional)
export NNUNET_EPOCHS=500
export NNUNET_SAVE_EVERY=50

# Check that the number of folds matches the number of GPUs
if [ ${#FOLDS[@]} -ne ${#GPU_IDS[@]} ]; then
  echo "Error: FOLDS(${#FOLDS[@]}) and GPU_IDS(${#GPU_IDS[@]}) length mismatch."
  exit 1
fi

# Cleanup handler (Ctrl+C/TERM)
pids=()
cleanup() {
  echo "Stopping all per-fold workers..."
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "-""$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
    fi
  done
  # For force-kill: uncomment the following lines
  # sleep 3
  # for pid in "${pids[@]}"; do kill -KILL "-""$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null; done
}
trap cleanup INT TERM

# Start one background worker per fold: sequentially run all LR×WD combos on the assigned GPU
for idx in "${!FOLDS[@]}"; do
  fold=${FOLDS[$idx]}
  gpu=${GPU_IDS[$idx]}

  (
    for wd in "${WD_LIST[@]}"; do
      for lr in "${LR_LIST[@]}"; do
        # Use hyperparameter (lr+wd) subfolders for organizing per-fold results
        subdir="${NNUNET_WANDB_PROJECT}_hparam_lr${lr}_wd${wd}"
        export nnUNet_results="${BASE_RESULTS}/${subdir}"
        export NNUNET_LR="$lr"
        export NNUNET_WEIGHT_DECAY="$wd"
        # Use clear W&B run names, avoiding random directories
        export NNUNET_WANDB_NAME="D${DATASET}_${CONFIG}_f${fold}_lr${lr}_wd${wd}"
        echo "[GPU ${gpu}] fold=${fold} lr=${lr} wd=${wd} results=${nnUNet_results}"
        CUDA_VISIBLE_DEVICES=${gpu} nnUNetv2_train ${DATASET} ${CONFIG} ${fold} -p nnUNetPlans_060_patch128 -tr ${TRAINER} --c || exit 1
      done
    done
  ) &
  pids+=($!)
  sleep 1
done

# Wait for all workers to finish
wait "${pids[@]}"
echo "All folds finished."
