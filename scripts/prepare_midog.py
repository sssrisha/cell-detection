"""MIDOG++ Patch Extraction & Dataset Splitting.

Extracts 256x256 patches centered on mitotic figures (label 1) and balanced
negative/look-alike background patches (label 0) from whole slide images.
Generates midog_splits.csv grouped by slide ID (patient_id) to prevent data leakage.
"""

import argparse
import json
import os
import random
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None  # Allow opening large whole-slide histology images


def resolve_data_dir() -> Path:
    """Finds the base data directory (either data/ or ../data/)."""
    if Path("data").exists() and Path("data").is_dir():
        return Path("data").resolve()
    if Path("../data").exists() and Path("../data").is_dir():
        return Path("../data").resolve()
    if Path("../../data").exists() and Path("../../data").is_dir():
        return Path("../../data").resolve()
    return Path("data").resolve()


def find_midog_json(custom_path: str = None) -> Path:
    candidates = []
    if custom_path:
        candidates.append(Path(custom_path))
    data_dir = resolve_data_dir()
    candidates.extend([
        data_dir / "MIDOG++.json",
        data_dir / "midog.json",
        Path("data/MIDOG++.json"),
        Path("../data/MIDOG++.json")
    ])
    for p in candidates:
        if p.exists() and p.is_file():
            return p.resolve()
    raise FileNotFoundError("Could not find MIDOG++.json or midog.json")


def find_midog_images_dir(custom_path: str = None) -> Path:
    if custom_path:
        p = Path(custom_path).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    data_dir = resolve_data_dir()
    img_dir = data_dir / "midog_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    return img_dir.resolve()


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
    parser = argparse.ArgumentParser(description="Prepare MIDOG++ 256x256 patches and patient splits")
    parser.add_argument("--json-path", type=str, default=None, help="Path to MIDOG++.json")
    parser.add_argument("--images-dir", type=str, default=None, help="Path to downloaded .tiff images")
    parser.add_argument("--output-dir", type=str, default=None, help="Patch save dir")
    parser.add_argument("--csv-output", type=str, default=None, help="Splits CSV output")
    parser.add_argument("--patch-size", type=int, default=256, help="Patch size in pixels")
    parser.add_argument("--max-patches-per-slide", type=int, default=50, help="Max patches per slide")
    args = parser.parse_args()

    data_dir = resolve_data_dir()
    json_path = find_midog_json(args.json_path)
    images_dir = find_midog_images_dir(args.images_dir)

    output_dir = Path(args.output_dir).resolve() if args.output_dir else (data_dir / "processed" / "midog_patches")
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(args.csv_output).resolve() if args.csv_output else (data_dir / "processed" / "midog_splits.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading annotations from: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Check available images on disk
    available_files = {f.name: f for f in images_dir.glob("*.tif*") if f.stat().st_size > 100_000}
    print(f"Found {len(available_files)} valid .tiff image(s) in {images_dir}")

    if not available_files:
        print(f"\n[Notice] No downloaded .tiff images found in {images_dir}.")
        print("To download the 40-image subset, run:")
        print("  python cell-detection/scripts/download_midog_subset.py --limit 40")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("patient_id,image_path,boxes_json,label,task,split\n")
        return

    # Group annotations by image_id
    img_annotations = {}
    for ann in coco.get("annotations", []):
        img_id = ann["image_id"]
        img_annotations.setdefault(img_id, []).append(ann)

    # Group slides for train (70%) / val (15%) / test (15%) splits
    matched_slides = [info for info in coco.get("images", []) if info["file_name"] in available_files]
    random.seed(42)
    random.shuffle(matched_slides)

    n_total = len(matched_slides)
    n_train = max(1, int(0.70 * n_total))
    n_val = max(1, int(0.15 * n_total)) if n_total > 2 else 0

    slide_split_map = {}
    for i, slide in enumerate(matched_slides):
        if i < n_train:
            slide_split_map[slide["id"]] = "train"
        elif i < n_train + n_val:
            slide_split_map[slide["id"]] = "val"
        else:
            slide_split_map[slide["id"]] = "test"

    records = []
    patch_idx = 0

    for slide in tqdm(matched_slides, desc="Processing slides"):
        slide_id = slide["id"]
        fname = slide["file_name"]
        patient_id = Path(fname).stem
        split = slide_split_map[slide_id]
        img_path = available_files[fname]

        try:
            full_img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Failed to open {img_path}: {e}")
            continue

        anns = img_annotations.get(slide_id, [])
        pos_anns = [a for a in anns if a.get("category_id") == 1]
        neg_anns = [a for a in anns if a.get("category_id") == 2]

        # Extract positive mitotic patches
        pos_count = 0
        for ann in pos_anns:
            if pos_count >= args.max_patches_per_slide:
                break
            bbox = ann["bbox"]  # [x1, y1, x2, y2]
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)

            crop, (crop_x1, crop_y1, crop_x2, crop_y2) = extract_patch(
                full_img, cx, cy, patch_size=args.patch_size
            )

            # Local box relative to crop
            local_boxes = []
            lx1 = max(0.0, min(float(args.patch_size), bbox[0] - crop_x1))
            ly1 = max(0.0, min(float(args.patch_size), bbox[1] - crop_y1))
            lx2 = max(0.0, min(float(args.patch_size), bbox[2] - crop_x1))
            ly2 = max(0.0, min(float(args.patch_size), bbox[3] - crop_y1))
            if (lx2 - lx1) >= 4 and (ly2 - ly1) >= 4:
                local_boxes.append([round(lx1, 1), round(ly1, 1), round(lx2, 1), round(ly2, 1)])

            patch_fname = f"midog_{patient_id}_pos_{pos_count:04d}.png"
            patch_fpath = output_dir / patch_fname
            crop.save(patch_fpath)

            records.append({
                "patient_id": patient_id,
                "image_path": str(patch_fpath.as_posix()),
                "boxes_json": json.dumps(local_boxes),
                "label": 1,
                "task": "mitosis",
                "split": split
            })
            pos_count += 1
            patch_idx += 1

        # Extract balanced negative patches (from hard negative annotations or background)
        neg_count = 0
        for ann in neg_anns:
            if neg_count >= max(1, pos_count):
                break
            bbox = ann["bbox"]
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)
            crop, _ = extract_patch(full_img, cx, cy, patch_size=args.patch_size)

            patch_fname = f"midog_{patient_id}_neg_{neg_count:04d}.png"
            patch_fpath = output_dir / patch_fname
            crop.save(patch_fpath)

            records.append({
                "patient_id": patient_id,
                "image_path": str(patch_fpath.as_posix()),
                "boxes_json": json.dumps([]),
                "label": 0,
                "task": "mitosis",
                "split": split
            })
            neg_count += 1
            patch_idx += 1

    # Save to CSV
    import pandas as pd
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    n_pos = len(df[df['label'] == 1]) if not df.empty else 0
    n_neg = len(df[df['label'] == 0]) if not df.empty else 0
    print(f"\nExtracted {len(records)} patches ({n_pos} positive mitotic, {n_neg} negative/look-alike).")
    print(f"Saved splits CSV to: {csv_path}")


if __name__ == "__main__":
    main()
