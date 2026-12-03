"""Phase 2 Stage 2: 3-Class Hard-Negative CNN Verifier Trainer (with OHEM).

Classes:
  0: Normal / Background
  1: Benign Mimicker (Apoptotic body / Reactive Metaplastic cell / Stage-1 False Positive)
  2: True Positive (Mitotic Figure / Abnormal Precancerous Cell)

Runs an Online Hard-Negative Mining (OHEM) pass using Stage-1 UNetDetector over
negative & metaplastic tiles (collecting false-positive crops with heatmap > 0.25),
combines with ground-truth crops and SIPaKMeD CROPPED/ cells, and trains
CNNClassifier(num_classes=3, in_ch=3, base=32) from scratch (Kaiming He init).
"""
import argparse
import sys
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
import torchvision.transforms.functional as TF

from src.augmentations import perturb_hed_stain
from src.box_utils import crop_boxes, heatmap_to_boxes
from src.cnn_classifier import CNNClassifier
from src.dataset import CellPatchDataset, collate_cell_patches
from src.unet_detector import UNetDetector


class FocalCrossEntropyLoss(nn.Module):
    def __init__(self, weight: torch.Tensor = None, gamma: float = 1.5):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def mine_hard_negatives(
    unet: UNetDetector,
    dataset: CellPatchDataset,
    device: torch.device,
    conf_thr: float = 0.25,
    max_crops: int = 400,
) -> Tuple[List[torch.Tensor], List[int]]:
    """Run Stage-1 U-Net over negative/mimicker tiles and harvest FP crops as class 1."""
    unet.eval()
    crops_out: List[torch.Tensor] = []
    labels_out: List[int] = []
    df = dataset.df

    with torch.no_grad():
        for idx in range(len(dataset)):
            if len(crops_out) >= max_crops:
                break
            item = dataset[idx]
            gt_boxes = item["boxes"]
            fine_class = int(df.iloc[idx].get("fine_class", item["label"]))
            # Mine from negative tiles (0 boxes) or Hard_Mimicker tiles (fine_class == 1)
            if len(gt_boxes) > 0 and fine_class == 2:
                continue

            img_t = item["image"].unsqueeze(0).to(device)
            hm = unet.heatmap(img_t)[0, 0].cpu().numpy()
            fp_boxes = heatmap_to_boxes(hm, thr=conf_thr, min_area=4)
            if not fp_boxes:
                continue
            harvested = crop_boxes(item["image"], fp_boxes[:4], size=64, win=48)
            for crop in harvested:
                crops_out.append(crop.cpu())
                labels_out.append(1)  # Class 1: Benign Mimicker / Hard Negative
    return crops_out, labels_out


def build_classifier_tensors(
    det_ds: CellPatchDataset,
    unet: UNetDetector,
    device: torch.device,
    sipak_cls_csv: Path,
    split: str,
    run_ohem: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    crops: List[torch.Tensor] = []
    labels: List[int] = []
    df = det_ds.df

    for idx in range(len(det_ds)):
        item = det_ds[idx]
        img = item["image"]
        boxes = item["boxes"]
        fine_class = int(df.iloc[idx].get("fine_class", 2 if int(item["label"]) == 1 else 0))

        if len(boxes) > 0:
            box_list = [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in boxes]
            c_tensors = crop_boxes(img, box_list, size=64, win=48)
            target_cls = 2 if fine_class == 2 else fine_class
            for c in c_tensors:
                crops.append(c)
                labels.append(target_cls)
        else:
            # Random background crop -> Class 0
            _, h, w = img.shape
            x0 = int(np.random.randint(0, max(1, w - 48)))
            y0 = int(np.random.randint(0, max(1, h - 48)))
            c = crop_boxes(img, [(x0, y0, x0 + 48, y0 + 48)], size=64, win=48)[0]
            crops.append(c)
            labels.append(0)

    if run_ohem and unet is not None:
        ohem_crops, ohem_labels = mine_hard_negatives(unet, det_ds, device, conf_thr=0.25)
        crops.extend(ohem_crops)
        labels.extend(ohem_labels)
        print(f"[OHEM {split}] Harvested {len(ohem_crops)} hard-negative mimicker crops.")

    # Include SIPaKMeD CROPPED/ isolated cells if available
    if sipak_cls_csv.is_file():
        sdf = pd.read_csv(sipak_cls_csv)
        sdf = sdf[sdf["split"] == split].reset_index(drop=True)
        for _, row in sdf.iterrows():
            p = Path(str(row["image_path"]))
            if not p.is_file():
                continue
            with Image.open(p) as opened:
                rgb = np.asarray(opened.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
            if split == "train":
                rgb = perturb_hed_stain(rgb)
            crops.append(TF.to_tensor(rgb).float())
            labels.append(int(row["fine_class"]))

    if not crops:
        return torch.empty(0, 3, 64, 64), torch.empty(0, dtype=torch.long)
    return torch.stack(crops, dim=0), torch.tensor(labels, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description="Train Stage-2 3-class CNN verifier with OHEM.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="../data/processed/manifests/multidomain_detection_manifest.csv",
    )
    parser.add_argument(
        "--sipak-cls",
        type=str,
        default="../data/processed/manifests/sipakmed_classifier_manifest.csv",
    )
    parser.add_argument("--unet-ckpt", type=str, default="checkpoints/unet.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=str, default="checkpoints/classifier.pt")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-epoch CPU smoke test.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = "sample_data/splits.csv" if args.smoke_test else args.manifest
    epochs = 2 if args.smoke_test else args.epochs
    out_path = Path(args.out) if not args.smoke_test else Path("checkpoints/classifier_smoke.pt")
    sipak_cls_path = Path("nonexistent_smoke.csv") if args.smoke_test else (ROOT_DIR / args.sipak_cls).resolve()

    unet = None
    unet_path = Path(args.unet_ckpt)
    if unet_path.is_file():
        unet = UNetDetector(in_ch=3, base=16).to(device)
        ckpt = torch.load(unet_path, map_location=device, weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        unet.load_state_dict(sd, strict=True)
        unet.eval()

    train_det = CellPatchDataset(csv_path=csv_path, split="train", augment=True)
    val_det = CellPatchDataset(csv_path=csv_path, split="val", augment=False)
    if len(val_det) == 0:
        val_det = train_det

    x_tr, y_tr = build_classifier_tensors(train_det, unet, device, sipak_cls_path, "train", run_ohem=True)
    x_va, y_va = build_classifier_tensors(val_det, unet, device, sipak_cls_path, "val", run_ohem=False)

    # Class-balanced weights across 3 classes
    counts = torch.bincount(y_tr, minlength=3).float().clamp(min=1.0)
    weights = (counts.sum() / (3.0 * counts)).to(device)
    criterion = FocalCrossEntropyLoss(weight=weights, gamma=1.5)

    train_dl = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(TensorDataset(x_va, y_va), batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = CNNClassifier(num_classes=3, in_ch=3, base=32, dropout=0.3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val = float("inf")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in train_dl:
            bx, by = bx.to(device), by.to(device)
            loss = criterion(model(bx), by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item())
        scheduler.step()

        model.eval()
        va_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for bx, by in val_dl:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                va_loss += float(criterion(logits, by).item())
                correct += int((logits.argmax(dim=1) == by).sum().item())
                total += int(by.numel())

        tr_loss /= max(1, len(train_dl))
        va_loss /= max(1, len(val_dl))
        acc = correct / max(1, total)
        print(f"[Stage2-CNN3] epoch {epoch}/{epochs} train={tr_loss:.4f} val={va_loss:.4f} acc={acc:.3f}")
        if va_loss <= best_val:
            best_val = va_loss
            torch.save(model.state_dict(), out_path)

    print(f"Saved 3-class classifier -> {out_path} (best_val={best_val:.4f})")


if __name__ == "__main__":
    main()
