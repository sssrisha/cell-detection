"""Phase 2 Stage 1: Stain-Invariant U-Net Detector Trainer (Focal + Dice Loss).

Trains UNetDetector(in_ch=3, base=16) strictly from scratch (Kaiming He init)
with HED/HSV stain perturbation and hybrid Focal + Dice loss on Gaussian heatmaps.
"""
import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from PIL import Image

from src.augmentations import apply_domain_augmentations
from src.dataset import CellPatchDataset, collate_cell_patches
from src.unet_detector import UNetDetector


class StainInvariantPatchDataset(CellPatchDataset):
    """CellPatchDataset upgraded with HED/HSV stain perturbation & mild blur/noise."""

    def _apply_augmentations(self, img: Image.Image, boxes: np.ndarray):
        return apply_domain_augmentations(img, boxes)


def focal_dice_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Hybrid weighted Focal BCE + soft Dice loss for imbalanced cell heatmaps."""
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = probs * target + (1.0 - probs) * (1.0 - target)
    focal_weight = (1.0 - p_t).pow(gamma)
    pos_boost = 1.0 + 25.0 * target
    focal_loss = (pos_boost * focal_weight * bce).mean()

    inter = (probs * target).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice_loss = 1.0 - ((2.0 * inter + 1e-5) / (union + 1e-5)).mean()
    return focal_loss + dice_loss


def main():
    parser = argparse.ArgumentParser(description="Train Stage-1 U-Net detector from scratch.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="../data/processed/manifests/multidomain_detection_manifest.csv",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=str, default="checkpoints/unet.pt")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-epoch CPU smoke test.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = "sample_data/splits.csv" if args.smoke_test else args.manifest
    epochs = 2 if args.smoke_test else args.epochs
    out_path = Path(args.out) if not args.smoke_test else Path("checkpoints/unet_smoke.pt")

    train_ds = StainInvariantPatchDataset(csv_path=csv_path, split="train", augment=True)
    val_ds = StainInvariantPatchDataset(csv_path=csv_path, split="val", augment=False)
    if len(val_ds) == 0:
        val_ds = train_ds

    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_cell_patches
    )
    val_dl = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_cell_patches
    )

    model = UNetDetector(in_ch=3, base=16).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val = float("inf")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_dl:
            img = batch["image"].to(device)
            hm = batch["heatmap"].to(device)
            loss = focal_dice_loss(model(img), hm)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item())
        scheduler.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for batch in val_dl:
                img = batch["image"].to(device)
                hm = batch["heatmap"].to(device)
                va_loss += float(focal_dice_loss(model(img), hm).item())

        tr_loss /= max(1, len(train_dl))
        va_loss /= max(1, len(val_dl))
        print(f"[Stage1-UNet] epoch {epoch}/{epochs} train={tr_loss:.4f} val={va_loss:.4f}")
        if va_loss <= best_val:
            best_val = va_loss
            torch.save(model.state_dict(), out_path)

    print(f"Saved U-Net checkpoint -> {out_path} (best_val={best_val:.4f})")


if __name__ == "__main__":
    main()
