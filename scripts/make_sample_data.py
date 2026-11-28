"""Synthetic Cell Patch Generator for Rapid CPU Smoke Testing.

Generates 32 synthetic 256x256 microscope cell patches:
- 16 Histopathology Mitosis patches (8 target mitotic figures, 8 normal/look-alikes)
- 16 Cytology Pap Smear patches (8 abnormal precancerous cells, 8 normal NILM cells)
and generates sample_data/splits.csv with patient-level splits.
"""

import json
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter


def create_tissue_texture(size=256, base_color=(235, 215, 225)):
    """Generates synthetic H&E histopathology stroma/tissue background."""
    arr = np.full((size, size, 3), base_color, dtype=np.float32)
    # Add random noise and smooth it
    noise = np.random.normal(0, 12, (size, size, 3))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=1.5))
    return img


def create_cytology_texture(size=256, base_color=(220, 235, 230)):
    """Generates synthetic Pap smear cytology smear background."""
    arr = np.full((size, size, 3), base_color, dtype=np.float32)
    noise = np.random.normal(0, 10, (size, size, 3))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=1.2))
    return img


def draw_background_nuclei(draw, count=12, size=256, color=(110, 70, 130, 200)):
    """Draws small regular benign nuclei in the background."""
    for _ in range(count):
        cx = random.randint(20, size - 20)
        cy = random.randint(20, size - 20)
        rx = random.randint(6, 11)
        ry = random.randint(6, 11)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=color)


def draw_mitotic_figure(img, cx=128, cy=128, radius=18):
    """Draws an irregular, hyperchromatic mitotic figure with spindle-like chromatin."""
    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    dark_chromatin = (60, 25, 90, 240)

    # Core chromatin cluster
    for _ in range(7):
        ox = random.randint(-radius // 2, radius // 2)
        oy = random.randint(-radius // 2, radius // 2)
        r = random.randint(radius // 2, radius)
        draw.ellipse([cx + ox - r, cy + oy - r, cx + ox + r, cy + oy + r], fill=dark_chromatin)

    # Spindle spikes/irregular projections
    for _ in range(6):
        angle = random.uniform(0, 2 * np.pi)
        dist = random.uniform(radius * 0.8, radius * 1.5)
        px = int(cx + np.cos(angle) * dist)
        py = int(cy + np.sin(angle) * dist)
        draw.line([cx, cy, px, py], fill=dark_chromatin, width=random.randint(2, 4))

    img = Image.alpha_composite(img.convert("RGBA"), overlay)
    box = [cx - radius - 6, cy - radius - 6, cx + radius + 6, cy + radius + 6]
    return img.convert("RGB"), box


def draw_abnormal_pap_cell(img, cx=128, cy=128, radius=24):
    """Draws an abnormal cervical dysplastic cell with high N/C ratio and irregular border."""
    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    # Scant, irregular cytoplasm
    cyto_color = (160, 200, 210, 180)
    cyto_r = radius * 1.6
    draw.ellipse([cx - cyto_r, cy - cyto_r, cx + cyto_r, cy + cyto_r], fill=cyto_color)

    # Hyperchromatic, enlarged irregular nucleus
    nuc_color = (45, 30, 80, 240)
    for _ in range(5):
        ox = random.randint(-4, 4)
        oy = random.randint(-4, 4)
        draw.ellipse([cx + ox - radius, cy + oy - radius, cx + ox + radius, cy + oy + radius], fill=nuc_color)

    img = Image.alpha_composite(img.convert("RGBA"), overlay)
    box = [cx - radius - 4, cy - radius - 4, cx + radius + 4, cy + radius + 4]
    return img.convert("RGB"), box


def draw_normal_squamous_cell(img, cx=128, cy=128):
    """Draws a benign superficial squamous cell: vast cytoplasm, tiny nucleus."""
    overlay = Image.new("RGBA", img.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)

    # Large cytoplasm
    cyto_color = (200, 225, 215, 170)
    draw.polygon([
        (cx - 50, cy - 35), (cx + 45, cy - 50),
        (cx + 60, cy + 40), (cx - 40, cy + 55)
    ], fill=cyto_color)

    # Tiny pyknotic round nucleus (low N/C ratio)
    nuc_color = (90, 60, 110, 220)
    draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=nuc_color)

    img = Image.alpha_composite(img.convert("RGBA"), overlay)
    return img.convert("RGB")


def main():
    random.seed(1337)
    np.random.seed(1337)

    base_dir = Path("sample_data").resolve()
    images_dir = base_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    records = []
    splits = ["train"] * 22 + ["val"] * 5 + ["test"] * 5
    random.shuffle(splits)

    # 1. Generate 16 Mitosis Patches (8 positive, 8 negative)
    for i in range(16):
        is_pos = (i < 8)
        patient_id = f"mitosis_patient_{(i % 4) + 1:02d}"
        split = splits[i]

        img = create_tissue_texture(256)
        draw = ImageDraw.Draw(img)
        draw_background_nuclei(draw, count=random.randint(8, 15))

        boxes = []
        if is_pos:
            cx = random.randint(90, 166)
            cy = random.randint(90, 166)
            img, box = draw_mitotic_figure(img, cx=cx, cy=cy, radius=random.randint(15, 20))
            boxes.append(box)
            label = 1
        else:
            label = 0

        fname = f"synth_mitosis_{i:02d}_{'pos' if is_pos else 'neg'}.png"
        fpath = images_dir / fname
        img.save(fpath)

        rel_path = f"sample_data/images/{fname}"
        records.append({
            "patient_id": patient_id,
            "image_path": rel_path,
            "boxes_json": json.dumps(boxes),
            "label": label,
            "task": "mitosis",
            "split": split
        })

    # 2. Generate 16 Pap Smear Patches (8 abnormal, 8 normal)
    for i in range(16):
        is_abn = (i < 8)
        patient_id = f"pap_patient_{(i % 4) + 1:02d}"
        split = splits[16 + i]

        img = create_cytology_texture(256)
        boxes = []

        if is_abn:
            cx = random.randint(95, 160)
            cy = random.randint(95, 160)
            img, box = draw_abnormal_pap_cell(img, cx=cx, cy=cy, radius=random.randint(20, 26))
            boxes.append(box)
            label = 1
        else:
            # Draw normal squamous cells
            img = draw_normal_squamous_cell(img, cx=128, cy=128)
            label = 0

        fname = f"synth_pap_{i:02d}_{'abn' if is_abn else 'norm'}.png"
        fpath = images_dir / fname
        img.save(fpath)

        rel_path = f"sample_data/images/{fname}"
        records.append({
            "patient_id": patient_id,
            "image_path": rel_path,
            "boxes_json": json.dumps(boxes),
            "label": label,
            "task": "pap",
            "split": split
        })

    # Save splits.csv
    csv_path = base_dir / "splits.csv"
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)

    print(f"Generated 32 synthetic patches in {images_dir}")
    print(f"Generated patient-level splits in {csv_path}:")
    print(df["split"].value_counts())
    print("\nTask counts:")
    print(df[["task", "label"]].value_counts())


if __name__ == "__main__":
    main()
