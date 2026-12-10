import os
import json
import random
import shutil
from os.path import join
from typing import Dict, Any
import SimpleITK as sitk
import numpy as np
from tqdm import tqdm

def load_json(json_file: str) -> Any:
    with open(json_file, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json(json_file: str, data: Any, indent: int = 4) -> None:
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

def image_to_nifti(input_path: str, output_path: str) -> None:
    # 如果是mha转nii.gz，否则直接复制
    if input_path.endswith(".mha"):
        image_sitk = sitk.ReadImage(input_path)
        sitk.WriteImage(image_sitk, output_path)
    else:
        shutil.copy(input_path, output_path)

def label_mapping(input_path: str, output_path: str, mapping: Dict[int, int] = None) -> None:
    label_sitk = sitk.ReadImage(input_path)
    if mapping is not None:
        label_np = sitk.GetArrayFromImage(label_sitk)
        label_np_new = np.zeros_like(label_np, dtype=np.uint8)
        for org_id, new_id in mapping.items():
            label_np_new[label_np == org_id] = new_id
        label_sitk_new = sitk.GetImageFromArray(label_np_new)
        label_sitk_new.CopyInformation(label_sitk)
        sitk.WriteImage(label_sitk_new, output_path)
    else:
        sitk.WriteImage(label_sitk, output_path)

def process_images(files, img_dir_in, img_dir_out):
    os.makedirs(img_dir_out, exist_ok=True)
    for file in tqdm(files, desc="Process Images"):
        input_path = join(img_dir_in, file)
        output_file = file.replace(".mha", ".nii.gz") if file.endswith(".mha") else file
        output_path = join(img_dir_out, output_file)
        image_to_nifti(input_path, output_path)

def process_labels(files, lbl_dir_in, lbl_dir_out, mapping):
    os.makedirs(lbl_dir_out, exist_ok=True)
    for file in tqdm(files, desc="Process Labels"):
        input_path = join(lbl_dir_in, file)
        output_file = file.replace(".mha", ".nii.gz") if file.endswith(".mha") else file
        output_path = join(lbl_dir_out, output_file)
        label_mapping(input_path, output_path, mapping)

def auto_mapping_from_json(json_path: str) -> Dict[int, int]:
    # 定义初始值到顺序映射的映射关系
    mapping = {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10,
        11: 11, 12: 12, 13: 13, 14: 14, 15: 15, 16: 16, 17: 17, 18: 18,
        21: 19, 22: 20, 23: 21, 24: 22, 25: 23, 26: 24, 27: 25, 28: 26,
        31: 27, 32: 28, 33: 29, 34: 30, 35: 31, 36: 32, 37: 33, 38: 34,
        41: 35, 42: 36, 43: 37, 44: 38, 45: 39, 46: 40, 47: 41, 48: 42,
        103: 43, 104: 44, 105: 45,
        # 111-148都映射到46
        111: 46, 112: 46, 113: 46, 114: 46, 115: 46, 116: 46, 117: 46, 118: 46,
        121: 46, 122: 46, 123: 46, 124: 46, 125: 46, 126: 46, 127: 46, 128: 46,
        131: 46, 132: 46, 133: 46, 134: 46, 135: 46, 136: 46, 137: 46, 138: 46,
        141: 46, 142: 46, 143: 46, 144: 46, 145: 46, 146: 46, 147: 46, 148: 46
    }
    return mapping

def process_ds(root: str, input_ds: str, output_ds: str, json_path: str):
    # 自动生成mapping
    mapping = auto_mapping_from_json(json_path)
    os.makedirs(join(root, output_ds), exist_ok=True)
    os.makedirs(join(root, output_ds, "labelsTr"), exist_ok=True)
    os.makedirs(join(root, output_ds, "imagesTr"), exist_ok=True)

    # 处理labels
    lbl_dir_in = join(root, input_ds, "labelsTr")
    lbl_dir_out = join(root, output_ds, "labelsTr")
    lbl_files = [f for f in os.listdir(lbl_dir_in) if f.endswith(".nii.gz") or f.endswith(".mha")]
    process_labels(lbl_files, lbl_dir_in, lbl_dir_out, mapping)

    # 处理images
    img_dir_in = join(root, input_ds, "imagesTr")
    img_dir_out = join(root, output_ds, "imagesTr")
    img_files = [f for f in os.listdir(img_dir_in) if f.endswith(".nii.gz") or f.endswith(".mha")]
    process_images(img_files, img_dir_in, img_dir_out)

    # 生成dataset.json
    dataset_json = load_json(json_path)
    dataset_json["file_ending"] = ".nii.gz"
    dataset_json["name"] = output_ds
    dataset_json["numTraining"] = len(lbl_files)
    # 重新生成labels
    label_dict = dataset_json["labels"]
    label_dict_new = {"background": 0}
    for k, v in label_dict.items():
        if v in mapping:
            label_dict_new[k] = mapping[v]
    dataset_json["labels"] = label_dict_new
    write_json(join(root, output_ds, "dataset.json"), dataset_json)

    # 生成splits_final.json
    img_names = [file.replace("_0000.nii.gz", "").replace("_0000.mha", "") for file in img_files]
    random_seed = 42
    random.shuffle(img_names)
    split_index = int(len(img_names) * 0.7)
    train_files = sorted(img_names[:split_index])
    val_files = sorted(img_names[split_index:])
    split = [{"train": train_files, "val": val_files}]
    write_json(join(root, output_ds, "splits_final.json"), split)

if __name__ == "__main__":
    # 你只需要改下面这三个变量
    root = "./data/nnUNet_raw"  # 根目录
    input_ds = "ToothFairy3"  # 原始数据集文件夹
    output_ds = "Dataset532_TF532"  # 输出文件夹
    json_path = join(root, input_ds, "dataset.json")  # dataset.json 路径

    process_ds(root, input_ds, output_ds, json_path)