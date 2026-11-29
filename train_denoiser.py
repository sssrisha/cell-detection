"""Training & Evaluation Script for Unit 4 Convolutional Denoising Autoencoder.

Trained completely from scratch with Kaiming (He) initialization (zero transfer learning).
Corrupts input patches on-the-fly with realistic microscope sensor noise
(combined Poisson shot noise + Gaussian readout noise + subtle defocus blur).
Trains on combined cytology (Pap smear) and histopathology (MIDOG++) datasets.
Evaluates on the held-out test split, saving denoiser_metrics.json and denoiser_comparison.png.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw, ImageFont

from src.dataset import CellPatchDataset, collate_cell_patches
from src.denoiser import (
    DenoisingAutoencoder,
    add_microscope_noise,
    compute_psnr,
    compute_ssim_tensor
)


def resolve_default_csv_paths() -> list:
    """Finds available real splits CSVs in data/processed/ or ../data/processed/."""
    candidates = [
        # Relative to cell-detection/
        [Path("../data/processed/pap_splits.csv"), Path("../data/processed/midog_splits.csv")],
        # Relative to DL PROJECT/
        [Path("data/processed/pap_splits.csv"), Path("data/processed/midog_splits.csv")],
        # Sample data fallback
        [Path("sample_data/splits.csv")]
    ]
    for cand_group in candidates:
        found = [p.resolve() for p in cand_group if p.exists() and p.stat().st_size > 100]
        if found:
            return found
    return [Path("sample_data/splits.csv").resolve()]


def train_one_epoch(model, dataloader, optimizer, device, gaussian_std=0.08, poisson_peak=30.0):
    model.train()
    running_loss = 0.0
    running_mse = 0.0
    running_l1 = 0.0
    count = 0

    for batch in dataloader:
        clean_imgs = batch["image"].to(device)  # (B, 3, 256, 256)
        # Corrupt clean images on-the-fly with realistic sensor noise
        noisy_imgs = add_microscope_noise(
            clean_imgs,
            gaussian_std=gaussian_std,
            poisson_peak=poisson_peak,
            blur_kernel_size=3,
            blur_p=0.3
        )

        optimizer.zero_grad()
        reconstructed = model(noisy_imgs)

        mse_loss = F.mse_loss(reconstructed, clean_imgs)
        l1_loss = F.l1_loss(reconstructed, clean_imgs)
        loss = mse_loss + 0.5 * l1_loss

        loss.backward()
        optimizer.step()

        b_size = clean_imgs.size(0)
        running_loss += loss.item() * b_size
        running_mse += mse_loss.item() * b_size
        running_l1 += l1_loss.item() * b_size
        count += b_size

    total_samples = max(1, count)
    return {
        "loss": running_loss / total_samples,
        "mse": running_mse / total_samples,
        "l1": running_l1 / total_samples
    }


def evaluate_split(model, dataloader, device, gaussian_std=0.08, poisson_peak=30.0):
    model.eval()
    running_loss = 0.0
    running_mse = 0.0
    running_l1 = 0.0
    running_ssim = 0.0
    count = 0
    batch_count = 0

    with torch.no_grad():
        for batch in dataloader:
            clean_imgs = batch["image"].to(device)
            noisy_imgs = add_microscope_noise(
                clean_imgs,
                gaussian_std=gaussian_std,
                poisson_peak=poisson_peak,
                blur_kernel_size=3,
                blur_p=0.0  # Deterministic test evaluation
            )

            reconstructed = model(noisy_imgs)
            mse_loss = F.mse_loss(reconstructed, clean_imgs)
            l1_loss = F.l1_loss(reconstructed, clean_imgs)
            loss = mse_loss + 0.5 * l1_loss

            batch_ssim = compute_ssim_tensor(clean_imgs, reconstructed)
            running_ssim += batch_ssim

            b_size = clean_imgs.size(0)
            running_loss += loss.item() * b_size
            running_mse += mse_loss.item() * b_size
            running_l1 += l1_loss.item() * b_size
            count += b_size
            batch_count += 1

    total_samples = max(1, count)
    avg_mse = running_mse / total_samples
    avg_ssim = running_ssim / max(1, batch_count)
    psnr = compute_psnr(avg_mse)

    return {
        "loss": running_loss / total_samples,
        "mse": avg_mse,
        "l1": running_l1 / total_samples,
        "psnr_db": round(psnr, 2),
        "ssim": round(avg_ssim, 4)
    }


def generate_comparison_image(model, test_dataset, device, output_path: Path, num_rows: int = 4):
    """Saves a 4-row visual comparison grid: Clean Ground Truth | Noisy Input | Denoised Output."""
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Select representative samples (prefer variety of tasks/labels if available)
    indices = []
    task_types = [item["task"] for item in test_dataset]
    labels = [item["label"] for item in test_dataset]

    # Try selecting diverse samples
    for t in ["pap", "mitosis"]:
        for l in [1, 0]:
            for i, (task_val, label_val) in enumerate(zip(task_types, labels)):
                if task_val == t and label_val == l and i not in indices:
                    indices.append(i)
                    break
            if len(indices) >= num_rows:
                break
        if len(indices) >= num_rows:
            break

    # Fallback to first num_rows if not enough distinct
    while len(indices) < min(num_rows, len(test_dataset)):
        for i in range(len(test_dataset)):
            if i not in indices:
                indices.append(i)
            if len(indices) >= num_rows:
                break

    rows = []
    col_w, col_h = 256, 256
    padding = 8
    header_h = 36

    with torch.no_grad():
        for idx in indices:
            item = test_dataset[idx]
            clean_t = item["image"].unsqueeze(0).to(device)
            noisy_t = add_microscope_noise(clean_t, gaussian_std=0.08, poisson_peak=30.0, blur_p=0.0)
            recon_t = model(noisy_t)

            # Convert to PIL images
            clean_arr = (clean_t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            noisy_arr = (noisy_t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            recon_arr = (recon_t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

            img_clean = Image.fromarray(clean_arr)
            img_noisy = Image.fromarray(noisy_arr)
            img_recon = Image.fromarray(recon_arr)

            rows.append((img_clean, img_noisy, img_recon, item["task"], item["label"]))

    # Composite grid
    n = len(rows)
    grid_w = col_w * 3 + padding * 4
    grid_h = header_h + n * col_h + (n + 1) * padding

    grid_img = Image.new("RGB", (grid_w, grid_h), color=(15, 23, 42))  # Slate 900 background
    draw = ImageDraw.Draw(grid_img)

    # Column titles
    titles = ["1. Clean Ground Truth", "2. Corrupted Sensor Input (Poisson + Gaussian)", "3. Autoencoder Denoised Output"]
    for c, title in enumerate(titles):
        tx = padding + c * (col_w + padding) + 10
        draw.text((tx, 10), title, fill=(241, 245, 249))

    # Paste image rows
    for r, (img_c, img_n, img_r, task, label) in enumerate(rows):
        y = header_h + padding + r * (col_h + padding)

        x1 = padding
        x2 = x1 + col_w + padding
        x3 = x2 + col_w + padding

        grid_img.paste(img_c, (x1, y))
        grid_img.paste(img_n, (x2, y))
        grid_img.paste(img_r, (x3, y))

        # Annotate task & label pill on row
        tag = f"[{task.upper()}] {'Abnormal / Mitosis' if label == 1 else 'Normal / Stroma'}"
        draw.rectangle([x1 + 6, y + 6, x1 + 170, y + 22], fill=(15, 23, 42, 220))
        draw.text((x1 + 10, y + 8), tag, fill=(45, 212, 191))

    grid_img.save(output_path, quality=95)
    print(f"Saved side-by-side comparison grid to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train & Evaluate Unit 4 Denoising Autoencoder From Scratch")
    parser.add_argument("--csv", type=str, nargs="+", default=None, help="One or more splits CSV paths")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs (default: 12)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--base-channels", type=int, default=16, help="Base channel width (16->32->64)")
    parser.add_argument("--gaussian-std", type=float, default=0.08, help="Gaussian readout noise std")
    parser.add_argument("--poisson-peak", type=float, default=30.0, help="Poisson shot noise peak photon scale")
    parser.add_argument("--save-path", type=str, default="checkpoints/denoiser.pt", help="Checkpoint save path")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory for evaluation metrics & plots")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda)")
    parser.add_argument("--smoke-test", action="store_true", help="Run rapid 2-epoch CPU smoke test on sample data")
    args = parser.parse_args()

    # Smoke test overrides
    if args.smoke_test:
        print("\n=== Running Rapid CPU Smoke Test (2 Epochs) ===")
        args.epochs = 2
        args.csv = ["sample_data/splits.csv"]
        args.batch_size = 4
        device = torch.device("cpu")
    else:
        if args.device:
            device = torch.device(args.device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve CSV paths
    if args.csv:
        csv_list = args.csv if isinstance(args.csv, list) else [args.csv]
    else:
        csv_list = resolve_default_csv_paths()

    print(f"Using device: {device}")
    print(f"Loading datasets from CSV(s): {[str(p) for p in csv_list]}")

    # Build datasets and dataloaders
    train_dataset = CellPatchDataset(csv_path=csv_list, split="train", augment=True)
    val_dataset = CellPatchDataset(csv_path=csv_list, split="val", augment=False)
    test_dataset = CellPatchDataset(csv_path=csv_list, split="test", augment=False)

    # Fallback if split is empty
    if len(val_dataset) == 0:
        val_dataset = train_dataset
    if len(test_dataset) == 0:
        test_dataset = val_dataset

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_cell_patches,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_cell_patches,
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_cell_patches,
        num_workers=0
    )

    print(f"Dataset summary: Train={len(train_dataset)} | Val={len(val_dataset)} | Test={len(test_dataset)}")

    # Initialize model from scratch (He initialization)
    model = DenoisingAutoencoder(base_channels=args.base_channels).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized DenoisingAutoencoder from scratch: {total_params:,} trainable parameters (ZERO pretrained weights).")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    patience = 8
    patience_counter = 0

    print(f"\n--- Starting Real-Data Training ({args.epochs} Epochs, Batch Size {args.batch_size}) ---")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device,
            gaussian_std=args.gaussian_std,
            poisson_peak=args.poisson_peak
        )
        val_metrics = evaluate_split(
            model, val_loader, device,
            gaussian_std=args.gaussian_std,
            poisson_peak=args.poisson_peak
        )
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_metrics['loss']:.4f} (MSE: {train_metrics['mse']:.4f}) | "
            f"Val Loss: {val_metrics['loss']:.4f} (PSNR: {val_metrics['psnr_db']:.1f} dB, SSIM: {val_metrics['ssim']:.3f}) | "
            f"LR: {scheduler.get_last_lr()[0]:.6f} | Time: {elapsed:.2f}s"
        )

        # Checkpoint saving
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "val_psnr_db": val_metrics["psnr_db"],
                "val_ssim": val_metrics["ssim"],
                "base_channels": args.base_channels
            }, save_path)
            print(f"  --> Saved new best checkpoint to {save_path} (Val Loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience and not args.smoke_test:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    total_training_time = time.time() - start_time
    print(f"\nTraining completed in {total_training_time:.2f}s.")

    # Load best checkpoint for final evaluation on test split
    print("\n--- Evaluating Best Model on Held-out Test Split ---")
    checkpoint = torch.load(save_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_metrics = evaluate_split(
        model, test_loader, device,
        gaussian_std=args.gaussian_std,
        poisson_peak=args.poisson_peak
    )

    print(f"Test MSE:   {test_metrics['mse']:.5f}")
    print(f"Test PSNR:  {test_metrics['psnr_db']:.2f} dB")
    print(f"Test SSIM:  {test_metrics['ssim']:.4f}")

    # Save metrics JSON
    metrics_path = results_dir / "denoiser_metrics.json"
    metrics_record = {
        "model": "DenoisingAutoencoder",
        "base_channels": args.base_channels,
        "total_parameters": total_params,
        "pretrained_weights": False,
        "epochs_trained": args.epochs,
        "best_epoch": checkpoint.get("epoch", args.epochs),
        "test_samples": len(test_dataset),
        "test_mse": round(test_metrics["mse"], 6),
        "test_psnr_db": test_metrics["psnr_db"],
        "test_ssim": test_metrics["ssim"],
        "training_time_seconds": round(total_training_time, 2)
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_record, f, indent=2)
    print(f"Saved evaluation metrics to: {metrics_path}")

    # Generate comparison image
    comparison_img_path = results_dir / "denoiser_comparison.png"
    generate_comparison_image(model, test_dataset, device, comparison_img_path, num_rows=4)


if __name__ == "__main__":
    main()
