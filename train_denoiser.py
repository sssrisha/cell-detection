"""Training Script for Unit 4 Convolutional Denoising Autoencoder.

Trained completely from scratch with Kaiming (He) initialization.
Corrupts input patches on-the-fly with synthetic Gaussian noise and blur,
and trains with MSE + L1 loss, AdamW optimizer, and CosineAnnealingLR.
Includes --smoke-test flag for rapid CPU verification on sample data.
"""

import argparse
import os
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import CellPatchDataset, collate_cell_patches
from src.denoiser import DenoisingAutoencoder, add_synthetic_noise


def train_one_epoch(model, dataloader, optimizer, device, noise_factor=0.12):
    model.train()
    running_loss = 0.0
    running_mse = 0.0
    running_l1 = 0.0
    count = 0

    for batch in dataloader:
        clean_imgs = batch["image"].to(device)  # (B, 3, 256, 256)
        # Corrupt clean images on-the-fly
        noisy_imgs = add_synthetic_noise(clean_imgs, noise_factor=noise_factor)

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


def evaluate(model, dataloader, device, noise_factor=0.12):
    model.eval()
    running_loss = 0.0
    running_mse = 0.0
    running_l1 = 0.0
    count = 0

    with torch.no_grad():
        for batch in dataloader:
            clean_imgs = batch["image"].to(device)
            noisy_imgs = add_synthetic_noise(clean_imgs, noise_factor=noise_factor)

            reconstructed = model(noisy_imgs)
            mse_loss = F.mse_loss(reconstructed, clean_imgs)
            l1_loss = F.l1_loss(reconstructed, clean_imgs)
            loss = mse_loss + 0.5 * l1_loss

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


def main():
    parser = argparse.ArgumentParser(description="Train Unit 4 Denoising Autoencoder From Scratch")
    parser.add_argument("--csv", type=str, default="sample_data/splits.csv", help="Splits CSV path")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--base-channels", type=int, default=16, help="Base channel width (16->32->64)")
    parser.add_argument("--noise-factor", type=float, default=0.12, help="Synthetic noise standard deviation")
    parser.add_argument("--save-path", type=str, default="checkpoints/denoiser.pt", help="Checkpoint save path")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda)")
    parser.add_argument("--smoke-test", action="store_true", help="Run rapid 2-epoch CPU smoke test on sample data")
    args = parser.parse_args()

    # Smoke test overrides
    if args.smoke_test:
        print("\n=== Running Rapid CPU Smoke Test (2 Epochs) ===")
        args.epochs = 2
        args.csv = "sample_data/splits.csv"
        args.batch_size = 4
        device = torch.device("cpu")
    else:
        if args.device:
            device = torch.device(args.device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")
    print(f"Using dataset splits: {args.csv}")

    # Build datasets and dataloaders
    train_dataset = CellPatchDataset(csv_path=args.csv, split="train", augment=True)
    val_dataset = CellPatchDataset(csv_path=args.csv, split="val", augment=False)

    # Fallback to train dataset for val if val is empty
    if len(val_dataset) == 0:
        val_dataset = train_dataset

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

    print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

    # Initialize model from scratch (He initialization)
    model = DenoisingAutoencoder(base_channels=args.base_channels).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized DenoisingAutoencoder from scratch: {total_params:,} trainable parameters.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    patience = 7
    patience_counter = 0

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, noise_factor=args.noise_factor)
        val_metrics = evaluate(model, val_loader, device, noise_factor=args.noise_factor)
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_metrics['loss']:.4f} (MSE: {train_metrics['mse']:.4f}, L1: {train_metrics['l1']:.4f}) | "
            f"Val Loss: {val_metrics['loss']:.4f} (MSE: {val_metrics['mse']:.4f}, L1: {val_metrics['l1']:.4f}) | "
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
                "base_channels": args.base_channels
            }, save_path)
            print(f"  --> Saved new best checkpoint to {save_path} (Val Loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience and not args.smoke_test:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f}s. Final checkpoint saved at {save_path}.")


if __name__ == "__main__":
    main()
