"""Member 2: train the U-Net heatmap detector, then the crop classifier.

Run from the repo root (example):
    python train_detector.py --csv sample_data/splits.csv --epochs 2 --stage both
Find the real CSV name inside sample_data/ (or data/) and pass it to --csv.
"""
import argparse, os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import CellPatchDataset, collate_cell_patches
from src.unet_detector import UNetDetector
from src.cnn_classifier import CNNClassifier
from src.box_utils import crop_boxes


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    union = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


def heat_loss(logits, target, bce=None):
    w = 1.0 + 50.0 * target          # cell pixels count 50x more
    bce_l = F.binary_cross_entropy_with_logits(logits, target, weight=w)
    p = torch.sigmoid(logits)
    inter = (p * target).sum()       # Dice over the whole batch
    dice = 1 - (2 * inter + 1e-6) / (p.sum() + target.sum() + 1e-6)
    return bce_l + dice

def train_unet(train_dl, val_dl, epochs, lr, device):
    model = UNetDetector(in_ch=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    best = float("inf")
    for ep in range(1, epochs + 1):
        model.train(); tr = 0
        for b in train_dl:
            img, hm = b["image"].to(device), b["heatmap"].to(device)
            loss = heat_loss(model(img), hm, bce)
            opt.zero_grad(); loss.backward(); opt.step()
            tr += loss.item()
        model.eval(); va = 0
        with torch.no_grad():
            for b in val_dl:
                va += heat_loss(model(b["image"].to(device)), b["heatmap"].to(device), bce).item()
        tr /= max(len(train_dl), 1); va /= max(len(val_dl), 1)
        print(f"[UNet] epoch {ep}/{epochs}  train {tr:.4f}  val {va:.4f}")
        if va < best:
            best = va
            torch.save(model.state_dict(), "results/unet.pt")
    return model


def make_crops(batch, n_neg=2, win=48):
    """Positive crops at ground-truth boxes (class 1) + random background crops (class 0)."""
    crops, labels = [], []
    for img, boxes in zip(batch["image"], batch["boxes"]):
        _, H, W = img.shape
        if len(boxes):
            crops.append(crop_boxes(img, boxes.tolist(), win=win)); labels += [1] * len(boxes)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2 if len(boxes) else torch.zeros(0, 2)
        for _ in range(n_neg):
            for _t in range(10):
                cx = int(torch.randint(win // 2, W - win // 2, (1,)))
                cy = int(torch.randint(win // 2, H - win // 2, (1,)))
                if len(centers) == 0 or (centers - torch.tensor([cx, cy])).norm(dim=1).min() > win:
                    break
            crops.append(crop_boxes(img, [(cx - 1, cy - 1, cx + 1, cy + 1, 1.0)], win=win))
            labels.append(0)
    return torch.cat(crops), torch.tensor(labels)


def train_classifier(train_dl, val_dl, epochs, lr, device, num_classes=2):
    model = CNNClassifier(num_classes, in_ch=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    best = float("inf")
    for ep in range(1, epochs + 1):
        model.train(); tr = 0
        for b in train_dl:
            x, y = make_crops(b)
            x, y = x.to(device), y.to(device)
            loss = ce(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tr += loss.item()
        model.eval(); va = 0; correct = 0; n = 0
        with torch.no_grad():
            for b in val_dl:
                x, y = make_crops(b)
                x, y = x.to(device), y.to(device)
                out = model(x)
                va += ce(out, y).item()
                correct += (out.argmax(1) == y).sum().item(); n += len(y)
        tr /= max(len(train_dl), 1); va /= max(len(val_dl), 1)
        print(f"[CLS] epoch {ep}/{epochs}  train {tr:.4f}  val {va:.4f}  val_acc {correct/max(n,1):.3f}")
        if va < best:
            best = va
            torch.save(model.state_dict(), "results/classifier.pt")
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="splits CSV file(s)")
    ap.add_argument("--task", default=None, help="mitosis | pap | (all)")
    ap.add_argument("--stage", default="both", choices=["unet", "clf", "both"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    os.makedirs("results", exist_ok=True)

    def dl(split, shuffle):
        ds = CellPatchDataset(a.csv, split=split, task=a.task, augment=(split == "train"))
        print(split, "samples:", len(ds))
        return DataLoader(ds, batch_size=a.batch, shuffle=shuffle,
                          collate_fn=collate_cell_patches, num_workers=0)

    train_dl, val_dl = dl("train", True), dl("val", False)

    if a.stage in ("unet", "both"):
        train_unet(train_dl, val_dl, a.epochs, a.lr, device)
    if a.stage in ("clf", "both"):
        train_classifier(train_dl, val_dl, a.epochs, a.lr, device)