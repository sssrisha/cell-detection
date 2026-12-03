"""Phase 1: Multi-Domain Dataset & Hard-Negative ('Mimicker') Builder.

Builds reproducible train / val / ood_test manifests for:
  1. MIDOG++ (H&E Mitotic Figure Detection + Hard Mimickers from category_id=2)
  2. SIPaKMeD (Cervical Cytology: Normal, Hard_Mimicker, Abnormal_Precancerous)
     - Multi-cell cluster .bmp tiles using *_nuc*.dat polygon coordinates
     - Isolated CROPPED/*.bmp cell images converted to .png for Stage-2 classifier

Outputs deterministic manifests under ../data/processed/manifests/.
"""
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

SIPAKMED_CLASS_MAP = {
    "im_Superficial-Intermediate": (0, "Normal"),
    "im_Parabasal": (0, "Normal"),
    "im_Metaplastic": (1, "Hard_Mimicker"),
    "im_Koilocytotic": (2, "Abnormal_Precancerous"),
    "im_Dyskeratotic": (2, "Abnormal_Precancerous"),
}

MANIFEST_COLUMNS = [
    "patient_id",
    "image_path",
    "boxes_json",
    "label",
    "fine_class",
    "domain",
    "task",
    "split",
]


def _clamp_crop_origin(cx: float, cy: float, width: int, height: int, patch_size: int) -> Tuple[int, int]:
    x0 = int(round(cx - patch_size / 2.0))
    y0 = int(round(cy - patch_size / 2.0))
    x0 = max(0, min(x0, max(0, width - patch_size)))
    y0 = max(0, min(y0, max(0, height - patch_size)))
    return x0, y0


def _parse_dat_polygon(dat_path: Path) -> Optional[Tuple[int, int, int, int]]:
    """Parse a SIPaKMeD .dat polygon file into an integer [x1, y1, x2, y2] box."""
    xs: List[float] = []
    ys: List[float] = []
    try:
        for line in dat_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or "," not in line:
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            xs.append(float(parts[0]))
            ys.append(float(parts[1]))
    except Exception:
        return None
    if not xs or not ys:
        return None
    return (
        int(np.floor(min(xs))),
        int(np.floor(min(ys))),
        int(np.ceil(max(xs))),
        int(np.ceil(max(ys))),
    )


def _find_midog_sources(midog_dir: Path, data_root: Path) -> Tuple[Optional[Path], List[Path]]:
    json_candidates = [
        midog_dir / "MIDOG++.json",
        midog_dir / "midog.json",
        data_root / "MIDOG++.json",
        data_root / "midog.json",
    ]
    json_path = next((p for p in json_candidates if p.is_file()), None)
    slide_dirs = [
        d for d in [midog_dir / "images", midog_dir, data_root / "midog_images"] if d.is_dir()
    ]
    return json_path, slide_dirs


def build_midog_manifest(
    midog_dir: Path,
    data_root: Path,
    out_dir: Path,
    patch_size: int,
    seed: int,
    limit_slides: Optional[int] = None,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Extract MIDOG++ 256x256 positive + hard-negative mimicker + background tiles."""
    rng = random.Random(seed)
    patch_dir = out_dir / "midog_multidomain_patches"
    patch_dir.mkdir(parents=True, exist_ok=True)

    json_path, slide_dirs = _find_midog_sources(midog_dir, data_root)
    rows: List[Dict] = []
    ood_domain: Optional[str] = None

    if json_path is not None:
        coco = json.loads(json_path.read_text(encoding="utf-8"))
        images_by_id = {img["id"]: img for img in coco.get("images", [])}
        anns_by_img: Dict[int, List[Dict]] = {}
        for ann in coco.get("annotations", []):
            anns_by_img.setdefault(ann["image_id"], []).append(ann)

        # Find which slides actually exist on disk
        available_slides: List[Tuple[Dict, Path]] = []
        for img_id in sorted(images_by_id.keys()):
            meta = images_by_id[img_id]
            fname = meta.get("file_name", "")
            found = None
            for sdir in slide_dirs:
                cand = sdir / fname
                if cand.is_file():
                    found = cand
                    break
            if found is not None:
                available_slides.append((meta, found))
                if limit_slides and len(available_slides) >= limit_slides:
                    break

        if available_slides:
            domains = sorted({str(m.get("tumor_type", "unknown")) for m, _ in available_slides})
            ood_domain = domains[-1] if len(domains) > 1 else None

            non_ood_ids = [
                str(m["id"]) for m, _ in available_slides if str(m.get("tumor_type", "unknown")) != ood_domain
            ]
            rng.shuffle(non_ood_ids)
            val_cut = max(1, int(0.2 * len(non_ood_ids))) if len(non_ood_ids) > 1 else 0
            val_ids = set(non_ood_ids[:val_cut])

            for meta, slide_path in available_slides:
                img_id = meta["id"]
                domain = str(meta.get("tumor_type", "unknown"))
                if ood_domain is not None and domain == ood_domain:
                    split = "ood_test"
                elif str(img_id) in val_ids:
                    split = "val"
                else:
                    split = "train"

                with Image.open(slide_path) as opened:
                    slide = opened.convert("RGB")
                    w, h = slide.size

                    anns = anns_by_img.get(img_id, [])
                    pos_boxes = [a["bbox"] for a in anns if a.get("category_id") == 1]
                    mim_boxes = [a["bbox"] for a in anns if a.get("category_id") == 2]

                    def save_tile(cx: float, cy: float, tag: str, fine_cls: int, label_val: int) -> None:
                        x0, y0 = _clamp_crop_origin(cx, cy, w, h, patch_size)
                        x1, y1 = x0 + patch_size, y0 + patch_size
                        tile = slide.crop((x0, y0, x1, y1))
                        if tile.size != (patch_size, patch_size):
                            tile = tile.resize((patch_size, patch_size), Image.Resampling.BILINEAR)
                        tile_boxes = []
                        for bx1, by1, bx2, by2 in pos_boxes:
                            ix1 = max(0, bx1 - x0)
                            iy1 = max(0, by1 - y0)
                            ix2 = min(patch_size, bx2 - x0)
                            iy2 = min(patch_size, by2 - y0)
                            if ix2 - ix1 >= 8 and iy2 - iy1 >= 8:
                                tile_boxes.append([int(ix1), int(iy1), int(ix2), int(iy2)])
                        out_path = patch_dir / f"midog_{int(img_id):03d}_{tag}.png"
                        tile.save(out_path, format="PNG")
                        rows.append({
                            "patient_id": f"midog_slide_{int(img_id):03d}",
                            "image_path": str(out_path.resolve()),
                            "boxes_json": json.dumps(tile_boxes),
                            "label": 1 if tile_boxes else label_val,
                            "fine_class": 2 if tile_boxes else fine_cls,
                            "domain": domain,
                            "task": "mitosis",
                            "split": split,
                        })

                    for idx, box in enumerate(pos_boxes):
                        save_tile((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, f"pos_{idx:03d}", 2, 1)

                    for idx, box in enumerate(mim_boxes[: max(4, len(pos_boxes))]):
                        save_tile((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, f"mim_{idx:03d}", 1, 0)

                    # Random background tiles (stroma)
                    n_bg = max(2, len(pos_boxes) // 2)
                    for idx in range(n_bg):
                        rx = rng.uniform(patch_size / 2, max(patch_size / 2, w - patch_size / 2))
                        ry = rng.uniform(patch_size / 2, max(patch_size / 2, h - patch_size / 2))
                        save_tile(rx, ry, f"bg_{idx:03d}", 0, 0)

    # Fallback: incorporate existing processed/midog_splits.csv if no raw .tiff slides were present
    existing_csv = out_dir / "midog_splits.csv"
    if not rows and existing_csv.is_file():
        df_old = pd.read_csv(existing_csv)
        slides = sorted(df_old["patient_id"].astype(str).unique().tolist())
        ood_slide = slides[-1] if len(slides) > 1 else None
        ood_domain = f"slide_ood:{ood_slide}" if ood_slide else None
        for _, row in df_old.iterrows():
            pid = str(row["patient_id"])
            split = "ood_test" if (ood_slide and pid == ood_slide) else str(row.get("split", "train"))
            if split == "test":
                split = "ood_test"
            lbl = int(row.get("label", 0))
            rows.append({
                "patient_id": pid,
                "image_path": str(row["image_path"]),
                "boxes_json": str(row.get("boxes_json", "[]")),
                "label": lbl,
                "fine_class": 2 if lbl == 1 else 0,
                "domain": pid,
                "task": "mitosis",
                "split": split,
            })

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS), ood_domain


def _find_sipakmed_category_dirs(sipakmed_dir: Path, data_root: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    search_roots = [p for p in [sipakmed_dir, data_root] if p.is_dir()]
    for cat in SIPAKMED_CLASS_MAP:
        for root in search_roots:
            candidates = [root / cat / cat, root / cat]
            for cand in candidates:
                if cand.is_dir() and (any(cand.glob("*.bmp")) or (cand / "CROPPED").is_dir()):
                    found[cat] = cand
                    break
            if cat in found:
                break
    return found


def build_sipakmed_manifests(
    sipakmed_dir: Path,
    data_root: Path,
    out_dir: Path,
    patch_size: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Parse SIPaKMeD cluster .bmp + .dat files and CROPPED/ isolated cell images."""
    rng = random.Random(seed)
    tile_dir = out_dir / "sipakmed_tiles"
    crop_dir = out_dir / "sipakmed_cropped"
    tile_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    cat_dirs = _find_sipakmed_category_dirs(sipakmed_dir, data_root)
    det_rows: List[Dict] = []
    cls_rows: List[Dict] = []

    for cat_name, cat_path in sorted(cat_dirs.items()):
        fine_class, class_label_name = SIPAKMED_CLASS_MAP[cat_name]
        binary_det_label = 1 if fine_class == 2 else 0

        bmp_files = sorted(cat_path.glob("*.bmp"))
        rng.shuffle(bmp_files)
        n_total = len(bmp_files)
        n_val = max(1, int(0.15 * n_total)) if n_total >= 4 else 0
        n_test = max(1, int(0.15 * n_total)) if n_total >= 6 else 0

        for idx, bmp_path in enumerate(bmp_files):
            if idx < n_test:
                split = "ood_test"
            elif idx < n_test + n_val:
                split = "val"
            else:
                split = "train"

            stem = bmp_path.stem
            nuc_files = sorted(cat_path.glob(f"{stem}_nuc*.dat"))
            nuc_boxes = [b for f in nuc_files if (b := _parse_dat_polygon(f)) is not None]
            if not nuc_boxes:
                continue

            with Image.open(bmp_path) as opened:
                img = opened.convert("RGB")
                w, h = img.size

                # Group nearby nuclei into non-redundant 256x256 tiles
                used_centers: List[Tuple[float, float]] = []
                for n_idx, box in enumerate(nuc_boxes):
                    cx = (box[0] + box[2]) / 2.0
                    cy = (box[1] + box[3]) / 2.0
                    if any(abs(cx - ux) < 96 and abs(cy - uy) < 96 for ux, uy in used_centers):
                        continue
                    used_centers.append((cx, cy))

                    x0, y0 = _clamp_crop_origin(cx, cy, w, h, patch_size)
                    x1, y1 = x0 + patch_size, y0 + patch_size
                    tile = img.crop((x0, y0, x1, y1))
                    if tile.size != (patch_size, patch_size):
                        tile = tile.resize((patch_size, patch_size), Image.Resampling.BILINEAR)

                    tile_boxes = []
                    for bx1, by1, bx2, by2 in nuc_boxes:
                        ix1 = max(0, bx1 - x0)
                        iy1 = max(0, by1 - y0)
                        ix2 = min(patch_size, bx2 - x0)
                        iy2 = min(patch_size, by2 - y0)
                        if ix2 - ix1 >= 10 and iy2 - iy1 >= 10:
                            tile_boxes.append([int(ix1), int(iy1), int(ix2), int(iy2)])

                    out_tile = tile_dir / f"{cat_name}_{stem}_t{n_idx:02d}.png"
                    tile.save(out_tile, format="PNG")
                    det_rows.append({
                        "patient_id": f"{cat_name}_{stem}",
                        "image_path": str(out_tile.resolve()),
                        "boxes_json": json.dumps(tile_boxes),
                        "label": binary_det_label,
                        "fine_class": fine_class,
                        "domain": cat_name,
                        "task": "pap",
                        "split": split,
                    })

        # Convert CROPPED/ isolated cell images (.bmp -> .png) for Stage-2 classifier
        cropped_subdir = cat_path / "CROPPED"
        if cropped_subdir.is_dir():
            crop_bmps = sorted(cropped_subdir.glob("*.bmp"))
            rng.shuffle(crop_bmps)
            n_c = len(crop_bmps)
            n_c_val = max(1, int(0.15 * n_c)) if n_c >= 4 else 0
            n_c_test = max(1, int(0.15 * n_c)) if n_c >= 6 else 0
            for c_idx, cbmp in enumerate(crop_bmps):
                if c_idx < n_c_test:
                    csplit = "ood_test"
                elif c_idx < n_c_test + n_c_val:
                    csplit = "val"
                else:
                    csplit = "train"
                out_crop = crop_dir / f"{cat_name}_{cbmp.stem}.png"
                if not out_crop.is_file():
                    with Image.open(cbmp) as opened:
                        opened.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR).save(out_crop, format="PNG")
                cls_rows.append({
                    "patient_id": f"{cat_name}_crop_{cbmp.stem}",
                    "image_path": str(out_crop.resolve()),
                    "boxes_json": "[]",
                    "label": binary_det_label,
                    "fine_class": fine_class,
                    "domain": class_label_name,
                    "task": "pap",
                    "split": csplit,
                })

    return pd.DataFrame(det_rows, columns=MANIFEST_COLUMNS), pd.DataFrame(cls_rows, columns=MANIFEST_COLUMNS)


def main():
    parser = argparse.ArgumentParser(description="Build multi-domain MIDOG++ & SIPaKMeD manifests.")
    parser.add_argument("--midog-dir", type=str, default="../data/raw/midogpp")
    parser.add_argument("--sipakmed-dir", type=str, default="../data/raw/sipakmed")
    parser.add_argument("--out-dir", type=str, default="../data/processed")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-slides", type=int, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_root = (repo_root.parent / "data").resolve()
    midog_dir = (repo_root / args.midog_dir).resolve()
    sipakmed_dir = (repo_root / args.sipakmed_dir).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    df_midog, ood_domain = build_midog_manifest(
        midog_dir, data_root, out_dir, args.patch_size, args.seed, args.limit_slides
    )
    df_sipak_det, df_sipak_cls = build_sipakmed_manifests(
        sipakmed_dir, data_root, out_dir, args.patch_size, args.seed
    )

    df_midog.to_csv(manifests_dir / "midog_manifest.csv", index=False)
    df_sipak_det.to_csv(manifests_dir / "sipakmed_manifest.csv", index=False)
    df_sipak_cls.to_csv(manifests_dir / "sipakmed_classifier_manifest.csv", index=False)

    df_combined = pd.concat([df_midog, df_sipak_det], ignore_index=True)
    df_combined.to_csv(manifests_dir / "multidomain_detection_manifest.csv", index=False)

    summary = {
        "seed": args.seed,
        "patch_size": args.patch_size,
        "midog_ood_domain": ood_domain,
        "counts": {
            "midog_tiles": int(len(df_midog)),
            "sipakmed_detection_tiles": int(len(df_sipak_det)),
            "sipakmed_cropped_cells": int(len(df_sipak_cls)),
            "combined_detection_tiles": int(len(df_combined)),
        },
        "splits": {
            k: int(v) for k, v in df_combined["split"].value_counts().to_dict().items()
        } if not df_combined.empty else {},
        "fine_classes": {
            str(k): int(v) for k, v in df_combined["fine_class"].value_counts().to_dict().items()
        } if not df_combined.empty else {},
    }
    (manifests_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Manifest generation complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
