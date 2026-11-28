"""Unified PyTorch Dataset for Microscope Cell Patches.

Supports:
- Histopathology Mitosis Detection (MIDOG++)
- Cytology Precancerous Pap Smear Detection (APCData)
Generates 2D Gaussian probability heatmaps at cell centers and performs
on-the-fly stain jitter and geometric augmentations (flips & rotations)
with synchronized bounding box transformation.
"""

import json
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


def generate_gaussian_heatmap(
    boxes: np.ndarray,
    height: int = 256,
    width: int = 256,
    sigma: float = 4.0
) -> torch.Tensor:
    """Generates a 2D Gaussian heatmap (1, H, W) centered at bounding box centers.
    
    If no boxes exist, returns an all-zero tensor.
    Multiple peaks are merged using elementwise maximum.
    """
    heatmap = np.zeros((height, width), dtype=np.float32)

    if boxes is None or len(boxes) == 0:
        return torch.from_numpy(heatmap).unsqueeze(0)

    y_grid, x_grid = np.ogrid[:height, :width]

    for box in boxes:
        x1, y1, x2, y2 = box[:4]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        # Gaussian peak: exp(-((x-cx)^2 + (y-cy)^2)/(2*sigma^2))
        dist_sq = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
        peak = np.exp(-dist_sq / (2.0 * sigma * sigma))
        heatmap = np.maximum(heatmap, peak)

    heatmap = np.clip(heatmap, 0.0, 1.0)
    return torch.from_numpy(heatmap).unsqueeze(0)  # (1, H, W)


class CellPatchDataset(Dataset):
    """Unified Cell Patch Dataset for Mitosis and Pap Smear Cytology.
    
    Args:
        csv_path: Path to splits CSV (columns: patient_id,image_path,boxes_json,label,task,split)
        split: 'train', 'val', 'test', or None/'all'
        task: 'mitosis', 'pap', or None/'all'
        image_size: Target square image dimension (default: 256)
        augment: Whether to apply stochastic geometric & stain jitter augmentations
        sigma: Standard deviation for 2D Gaussian peaks (default: 4.0)
    """

    def __init__(
        self,
        csv_path: Union[str, Path],
        split: Optional[str] = "train",
        task: Optional[str] = None,
        image_size: int = 256,
        augment: bool = True,
        sigma: float = 4.0
    ):
        super().__init__()
        self.csv_path = Path(csv_path).resolve()
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Splits CSV not found at: {self.csv_path}")

        df = pd.read_csv(self.csv_path)

        # Filter by split if requested
        if split and split.lower() not in ("all", "none"):
            df = df[df["split"].str.lower() == split.lower()]

        # Filter by task if requested
        if task and task.lower() not in ("all", "none"):
            df = df[df["task"].str.lower() == task.lower()]

        self.df = df.reset_index(drop=True)
        self.csv_dir = self.csv_path.parent
        self.image_size = image_size
        self.augment = augment and (split == "train")
        self.sigma = sigma

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, raw_path: str) -> Path:
        """Resolves relative or absolute image path."""
        p = Path(raw_path)
        if p.is_absolute() and p.exists():
            return p

        # Check relative to CSV directory
        cand1 = self.csv_dir / raw_path
        if cand1.exists():
            return cand1.resolve()

        # Check relative to current working directory
        cand2 = Path(raw_path).resolve()
        if cand2.exists():
            return cand2

        # Check stripping leading folder names
        cand3 = self.csv_dir.parent / raw_path
        if cand3.exists():
            return cand3.resolve()

        raise FileNotFoundError(f"Image not found at: {raw_path}")

    def _apply_augmentations(self, img: Image.Image, boxes: np.ndarray):
        """Applies random horizontal/vertical flips, 90-degree rotations, and stain jitter."""
        w, h = img.size

        # 1. Random Horizontal Flip (p=0.5)
        if np.random.rand() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if len(boxes) > 0:
                new_boxes = boxes.copy()
                new_boxes[:, 0] = w - boxes[:, 2]
                new_boxes[:, 2] = w - boxes[:, 0]
                boxes = new_boxes

        # 2. Random Vertical Flip (p=0.5)
        if np.random.rand() > 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            if len(boxes) > 0:
                new_boxes = boxes.copy()
                new_boxes[:, 1] = h - boxes[:, 3]
                new_boxes[:, 3] = h - boxes[:, 1]
                boxes = new_boxes

        # 3. Random 90-degree Rotations (0, 90, 180, 270)
        k = np.random.choice([0, 1, 2, 3])
        if k == 1:  # 90 degrees clockwise
            img = img.transpose(Image.ROTATE_270)
            if len(boxes) > 0:
                new_boxes = boxes.copy()
                new_boxes[:, 0] = h - boxes[:, 3]
                new_boxes[:, 1] = boxes[:, 0]
                new_boxes[:, 2] = h - boxes[:, 1]
                new_boxes[:, 3] = boxes[:, 2]
                boxes = new_boxes
        elif k == 2:  # 180 degrees
            img = img.transpose(Image.ROTATE_180)
            if len(boxes) > 0:
                new_boxes = boxes.copy()
                new_boxes[:, 0] = w - boxes[:, 2]
                new_boxes[:, 1] = h - boxes[:, 3]
                new_boxes[:, 2] = w - boxes[:, 0]
                new_boxes[:, 3] = h - boxes[:, 1]
                boxes = new_boxes
        elif k == 3:  # 270 degrees clockwise
            img = img.transpose(Image.ROTATE_90)
            if len(boxes) > 0:
                new_boxes = boxes.copy()
                new_boxes[:, 0] = boxes[:, 1]
                new_boxes[:, 1] = w - boxes[:, 2]
                new_boxes[:, 2] = boxes[:, 3]
                new_boxes[:, 3] = w - boxes[:, 0]
                boxes = new_boxes

        # 4. Subtle Stain / Brightness / Contrast Jitter
        # Medical microscopy images have subtle illumination variations
        brightness_factor = float(np.random.uniform(0.88, 1.12))
        contrast_factor = float(np.random.uniform(0.90, 1.10))
        img = TF.adjust_brightness(img, brightness_factor)
        img = TF.adjust_contrast(img, contrast_factor)

        return img, boxes

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = self._resolve_image_path(str(row["image_path"]))
        img = Image.open(img_path).convert("RGB")

        # Parse bounding boxes
        boxes_raw = row.get("boxes_json", "[]")
        if isinstance(boxes_raw, str):
            try:
                boxes_list = json.loads(boxes_raw)
            except Exception:
                boxes_list = []
        elif isinstance(boxes_raw, list):
            boxes_list = boxes_raw
        else:
            boxes_list = []

        boxes = np.array(boxes_list, dtype=np.float32)
        if len(boxes.shape) == 1 or boxes.size == 0:
            boxes = np.zeros((0, 4), dtype=np.float32)

        # Ensure correct image size
        if img.size != (self.image_size, self.image_size):
            orig_w, orig_h = img.size
            img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            if len(boxes) > 0:
                sx = self.image_size / float(orig_w)
                sy = self.image_size / float(orig_h)
                boxes[:, [0, 2]] *= sx
                boxes[:, [1, 3]] *= sy

        # Apply data augmentations if enabled
        if self.augment:
            img, boxes = self._apply_augmentations(img, boxes)

        # Convert image to FloatTensor in [0, 1]
        img_tensor = TF.to_tensor(img)  # (3, H, W) in [0.0, 1.0]

        # Generate 2D Gaussian heatmap centered at boxes
        heatmap = generate_gaussian_heatmap(
            boxes,
            height=self.image_size,
            width=self.image_size,
            sigma=self.sigma
        )

        label = int(row.get("label", 0))
        task = str(row.get("task", "mitosis"))

        return {
            "image": img_tensor,                       # FloatTensor (3, 256, 256) in [0, 1]
            "heatmap": heatmap,                         # FloatTensor (1, 256, 256)
            "boxes": torch.from_numpy(boxes).float(),   # FloatTensor (N, 4) in [x1, y1, x2, y2]
            "label": label,                             # int (0 = Normal, 1 = Target)
            "task": task                                # str ('mitosis' or 'pap')
        }


def collate_cell_patches(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function handling variable number of bounding boxes per sample."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    heatmaps = torch.stack([item["heatmap"] for item in batch], dim=0)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    tasks = [item["task"] for item in batch]
    boxes = [item["boxes"] for item in batch]  # List of FloatTensors

    return {
        "image": images,
        "heatmap": heatmaps,
        "boxes": boxes,
        "label": labels,
        "task": tasks
    }
