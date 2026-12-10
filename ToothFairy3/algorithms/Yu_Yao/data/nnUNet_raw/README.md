# nnUNet_raw Directory

## Purpose
This directory stores raw datasets for nnU-Net v2 training and preprocessing. It is one of the three required environment variable paths that nnU-Net needs to function properly.

## Structure
Each dataset must be stored in a subfolder named `DatasetXXX_YYY` where:
- `XXX` is a 3-digit identifier (e.g., 001, 002, 532)
- `YYY` is the unique dataset name

## Example Structure
```
nnUNet_raw/
├── Dataset532_TF532/
│   ├── dataset.json
│   ├── imagesTr/
│   │   ├── la_003_0000.nii.gz
│   │   ├── la_004_0000.nii.gz
│   │   └── ...
│   └── labelsTr/
│       ├── la_003.nii.gz
│       ├── la_004.nii.gz
│       └── ...
```

## Environment Variable
Set this path in your environment:
```bash
export nnUNet_raw=../data/nnUNet_raw
```

## Contents
- **imagesTr/**: Training images (nnU-Net will use these for training)
- **labelsTr/**: Ground truth segmentation labels for training
- **dataset.json**: Dataset metadata and configuration


For more details, see the main project documentation.

