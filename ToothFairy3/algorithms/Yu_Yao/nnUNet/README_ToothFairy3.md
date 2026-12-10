# ToothFairy3 Dataset Processing Guide

## Overview

This guide will help you process the ToothFairy3 dataset in the nnU-Net v2 framework, including installation, data preparation, preprocessing, and training in a complete workflow.

## 1. Environment Installation

### 1.1 Install nnU-Net v2

```bash
cd nnUNet
pip install -e .
```

### 1.2 Install wandb (Optional, for training monitoring)

```bash
pip install wandb
```

### 1.3 Set Environment Variables

```bash
# Set environment variables in the nnUNet directory
export nnUNet_raw=../data/nnUNet_raw
export nnUNet_preprocessed=../data/nnUNet_preprocessed
export nnUNet_results=../data/nnUNet_results
```

## 2. Dataset Preparation

### 2.1 Download Dataset

Download the dataset from the following links:
- [ToothFairy3.zip]
- [Dataset532_TF532.zip](https://drive.google.com/file/d/1ezi-EmckBzzgSfoMPLZqdBoDdU93Mqad/view?usp=drive_link)

### 2.2 Extract and Organize Data

1. Extract both compressed files
2. Copy the `imagesTr` subdirectory from `ToothFairy3` to the `Dataset532_TF532` directory
3. Ensure the final directory structure is as follows:

```
data/nnUNet_raw/Dataset532_TF532/
├── dataset.json
├── imagesTr
│   ├── la_003_0000.nii.gz
│   ├── la_004_0000.nii.gz
│   ├── ...
└── labelsTr
    ├── la_003.nii.gz
    ├── la_004.nii.gz
    ├── ...
```

## 3. Data Preprocessing

### 3.1 Run Preprocessing Command

```bash
python -m nnunetv2.experiment_planning.plan_and_preprocess_entrypoints   -d 532   -overwrite_target_spacing 0.6 0.6 0.6   -overwrite_plans_name nnUNetPlans_060_patch128   -c 3d_fullres
```

This command will:
- Analyze dataset characteristics
- Generate experiment plans
- Execute data preprocessing
- Create files required for training

### 3.2 Preprocessing Output

After preprocessing is complete, you will see the following in the `nnUNet_preprocessed` directory:
- `Dataset532_TF532` folder
- Contains preprocessed images and labels
- Experiment plan files

## 4. Training Configuration

### 4.1 Using Training Script

We provide an automatic hyperparameter search training script `train.sh`:

```bash
# Add execution permissions to the script
chmod +x train.sh

# Run the training script
./train.sh
```

### 4.2 Training Script Features

**Automatic Hyperparameter Search:**
- Grid search for learning rate (LR) and weight decay (WD)
- Each GPU is responsible for one fold, training different folds in parallel
- All fold results for the same hyperparameter combination are stored in the same directory

**Directory Structure:**
```
nnUNet_results/
├── hparam_lr0.01_wd3e-5/     # Hyperparameter combination 1
│   ├── fold_0/
│   ├── fold_1/
│   └── ...
├── hparam_lr0.005_wd1e-4/    # Hyperparameter combination 2
│   ├── fold_0/
│   ├── fold_1/
│   └── ...
└── ...
```

**Configuration Instructions:**
- Edit the top of the script to modify: `DATASET`, `CONFIG`, `FOLDS`, `GPU_IDS`
- Adjust `LR_LIST`, `WD_LIST` to define the search grid
- Support environment variable overrides: `NNUNET_LR`, `NNUNET_WEIGHT_DECAY`, `NNUNET_EPOCHS`

## 5. Training Monitoring (Optional)

### 5.1 Install and Login to wandb

If wandb is installed, the training process will automatically sync to the Weights & Biases platform:

```bash
# Install wandb
pip install wandb

# Login to your wandb account
wandb login
```

### 5.2 Automatically Recorded Metrics

During training, you will see the following metrics automatically synced to the wandb platform:

**Training Metrics:**
- `train_losses`: Training losses
- `val_losses`: Validation losses
- `mean_fg_dice`: Mean foreground Dice score
- `ema_fg_dice`: Exponential moving average Dice score
- `dice_per_class_or_region`: Dice score for each class/region
- `lrs`: Learning rates
- `epoch_time_seconds`: Training time per epoch

**Configuration Information:**
- Dataset name and configuration
- Network architecture parameters
- Training hyperparameters
- Device information
- Network parameter count statistics

**Validation Metrics:**
- Validation completion status
- Average validation Dice score

### 5.3 Environment Variable Settings (Optional)

You can set the following environment variables to customize wandb behavior:

```bash
export WANDB_PROJECT="your_project_name"  # Set project name
export WANDB_ENTITY="your_username"       # Set username/team name
export WANDB_MODE="online"                # Set mode (online/offline)
```


---

**Note**: This guide is based on the nnU-Net v2 framework. Ensure you use the latest version for optimal performance and feature support.
