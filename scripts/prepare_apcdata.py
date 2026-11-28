"""APCData Pap Smear Cytology Patch Preparation & Dataset Splitting.

Auto-detects the Pap smear dataset inside ../data/ (e.g., APCData_YOLO),
maps NILM (0) to label 0 (Normal) and lesion classes (ASCUS, ASCH, LSIL, HSIL, SCC)
to label 1 (Abnormal), extracts standardized 256x256 patches, and generates
pap_splits.csv grouped by patient/slide ID without data leakage.
"""

import argparse
import json
import os
import random
import re
from pathlib import Path
import pandas as pd
from PIL import Image
from tqdm import tqdm


def find_apcdata_root(custom_path: str = None) -> tuple:
    """Auto-detects APCData_YOLO directory with images and labels."""
    candidates = []
    if custom_path:
        candidates.append(Path(custom_path))

    candidates.extend([
        Path("../data/APCData cervical cytology cells/APCData cervical cytology cells/APCData_YOLO"),
        Path("../data/APCData_YOLO"),
        Path("./data/APCData cervical cytology cells/APCData cervical cytology cells/APCData_YOLO"),
        Path("./data/APCData_YOLO"),
        Path("../../data/APCData cervical cytology cells/APCData cervical cytology cells/APCData_YOLO")
    ])

    # Also search recursively in ../data/ and ./data/
    for search_base in [Path("../data"), Path("./data")]:
        if search_base.exists():
            for p in search_base.glob("**/APCData_YOLO"):
                if p.is_dir():
                    candidates.append(p)

    for cand in candidates:
        if cand.exists() and (cand / "images").exists() and (cand / "labels").exists():
            return (cand / "images").resolve(), (cand / "labels").resolve(), cand.resolve()

    raise FileNotFoundError(
        "Could not auto-detect APCData_YOLO with images and labels directories in ../data/. "
        "Please specify with --data-dir"
    )


def extract_patient_id(filename: str) -> str:
    """Extracts slide or patient identifier from APCData filename.
    
    Example: '0001-ASC-US-1170-19--1-_jpg.rf...' -> '1170-19' or prefix
    """
    match = re.search(r'([A-Za-z0-9]+-\d{2,4})', filename)
    if match:
        return match.group(1)
    parts = filename.split('-')
    if len(parts) >= 3:
        return f"{parts[0]}_{parts[2]}"
    return filename.split('.')[0][:12]


def extract_patch(img, cx: int, cy: int, patch_size: int = 256):
    """Crops a patch_size x patch_size region centered at (cx, cy)."""
    half = patch_size // 2
    w, h = img.size

    x1 = max(0, min(cx - half, w - patch_size))
    y1 = max(0, min(cy - half, h - patch_size))
    x2 = x1 + patch_size
    y2 = y1 + patch_size

    crop = img.crop((x1, y1, x2, y2))
    return crop, (x1, y1, x2, y2)


def main():
    parser = argparse.ArgumentParser(description="Prepare APCData Pap smear 256x256 patches and patient splits")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to APCData_YOLO")
    parser.add_argument("--output-dir", type=str, default="../data/processed/pap_patches", help="Patch save dir")
    parser.add_argument("--csv-output", type=str, default="../data/processed/pap_splits.csv", help="Splits CSV output")
    parser.add_argument("--patch-size", type=int, default=256, help="Patch size in pixels")
    parser.add_argument("--max-patches", type=int, default=3000, help="Max total patches to generate")
    args = parser.parse_args()

    images_dir, labels_dir, root_dir = find_apcdata_root(args.data_dir)
    print(f"Detected APCData YOLO dataset at: {root_dir}")
    print(f"Images: {images_dir}")
    print(f"Labels: {labels_dir}")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv_output).resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    img_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    print(f"Found {len(img_files)} cytology images.")

    # Group by patient_id
    patient_to_images = {}
    for img_path in img_files:
        pid = extract_patient_id(img_path.name)
        patient_to_images.setdefault(pid, []).append(img_path)

    patients = list(patient_to_images.keys())
    random.seed(42)
    random.shuffle(patients)

    n_patients = len(patients)
    n_train = max(1, int(0.70 * n_patients))
    n_val = max(1, int(0.15 * n_patients))

    patient_split_map = {}
    for i, pid in enumerate(patients):
        if i < n_train:
            patient_split_map[pid] = "train"
        elif i < n_train + n_val:
            patient_split_map[pid] = "val"
        else:
            patient_split_map[pid] = "test"

    print(f"Split {n_patients} patients: {n_train} train, {n_val} val, {n_patients - n_train - n_val} test.")

    records = []
    patch_id = 0

    for pid in tqdm(patients, desc="Processing patients"):
        split = patient_split_map[pid]
        p_imgs = patient_to_images[pid]

        for img_path in p_imgs:
            if patch_id >= args.max_patches:
                break

            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue

            try:
                full_img = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"Error opening {img_path}: {e}")
                continue

            img_w, img_h = full_img.size

            # Parse YOLO labels
            annotations = []
            with open(label_path, "r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        x_c = float(parts[1]) * img_w
                        y_c = float(parts[2]) * img_h
                        bw = float(parts[3]) * img_w
                        bh = float(parts[4]) * img_h
                        annotations.append({
                            "cls_id": cls_id,
                            "cx": x_c,
                            "cy": y_c,
                            "bw": bw,
                            "bh": bh,
                            "x1": x_c - bw / 2,
                            "y1": y_c - bh / 2,
                            "x2": x_c + bw / 2,
                            "y2": y_c + bh / 2
                        })

            for ann in annotations:
                if patch_id >= args.max_patches:
                    break

                cls_id = ann["cls_id"]
                # Map 0 (NILM) -> 0 (Normal); 1-5 (ASCUS, ASCH, LSIL, HSIL, SCC) -> 1 (Abnormal)
                binary_label = 0 if cls_id == 0 else 1

                cx = int(ann["cx"])
                cy = int(ann["cy"])

                crop, (crop_x1, crop_y1, crop_x2, crop_y2) = extract_patch(
                    full_img, cx, cy, patch_size=args.patch_size
                )

                # Find all bounding boxes within this cropped patch
                local_boxes = []
                if binary_label == 1:
                    for a in annotations:
                        if a["cls_id"] > 0:  # lesion
                            lx1 = max(0.0, min(float(args.patch_size), a["x1"] - crop_x1))
                            ly1 = max(0.0, min(float(args.patch_size), a["y1"] - crop_y1))
                            lx2 = max(0.0, min(float(args.patch_size), a["x2"] - crop_x1))
                            ly2 = max(0.0, min(float(args.patch_size), a["y2"] - crop_y1))
                            if (lx2 - lx1) >= 4 and (ly2 - ly1) >= 4:
                                local_boxes.append([round(lx1, 1), round(ly1, 1), round(lx2, 1), round(ly2, 1)])

                patch_name = f"pap_{pid}_{patch_id:05d}_{'abn' if binary_label==1 else 'norm'}.png"
                patch_file = output_dir / patch_name
                crop.save(patch_file)

                records.append({
                    "patient_id": pid,
                    "image_path": str(patch_file.as_posix()),
                    "boxes_json": json.dumps(local_boxes),
                    "label": binary_label,
                    "task": "pap",
                    "split": split
                })
                patch_id += 1

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    n_abn = len(df[df["label"] == 1]) if not df.empty else 0
    n_norm = len(df[df["label"] == 0]) if not df.empty else 0
    print(f"\nExtracted {len(records)} Pap smear patches: {n_norm} Normal (NILM), {n_abn} Abnormal (Lesions).")
    print(f"Saved splits CSV to: {csv_path}")


if __name__ == "__main__":
    main()
