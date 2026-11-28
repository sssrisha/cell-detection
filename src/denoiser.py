"""Unit 4 Denoising Autoencoder for Microscope Cell Patches.

Syllabus-aligned 3-stage convolutional encoder-decoder trained completely from scratch
(zero pretrained weights, zero transfer learning) using Kaiming (He) initialization.
Reconstructs clean cytology and histopathology patches from scanner noise and stain artifacts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def add_synthetic_noise(
    x: torch.Tensor,
    noise_factor: float = 0.12,
    blur_kernel_size: int = 3
) -> torch.Tensor:
    """Corrupts clean microscope patches on-the-fly with Gaussian noise and subtle blur.
    
    Args:
        x: FloatTensor of shape (B, 3, H, W) in [0, 1]
        noise_factor: Standard deviation of Gaussian noise
        blur_kernel_size: Kernel size for slight Gaussian blur
    Returns:
        Corrupted FloatTensor clamped to [0, 1]
    """
    # 1. Additive Gaussian noise
    noise = torch.randn_like(x) * noise_factor
    noisy = x + noise

    # 2. Slight stochastic blur (simulating out-of-focus microscope scanner optics)
    if blur_kernel_size > 1 and torch.rand(1).item() > 0.5:
        # 3x3 average blur kernel
        kernel = torch.ones((3, 1, 3, 3), dtype=x.dtype, device=x.device) / 9.0
        # Depthwise conv2d for blur
        blurred = F.conv2d(noisy, kernel, padding=1, groups=3)
        noisy = 0.7 * noisy + 0.3 * blurred

    return torch.clamp(noisy, 0.0, 1.0)


class DenoisingAutoencoder(nn.Module):
    """Compact 3-stage Convolutional Denoising Autoencoder (16 -> 32 -> 64 -> 32 -> 16 -> 3).
    
    Initialized completely from scratch with Kaiming (He) normal initialization.
    Lightweight design ensures sub-second CPU training and inference on standard laptops.
    """

    def __init__(self, base_channels: int = 16):
        super().__init__()
        self.base_channels = base_channels
        c1 = base_channels       # 16
        c2 = base_channels * 2   # 32
        c3 = base_channels * 4   # 64

        # Encoder: 256x256 -> 128x128 -> 64x64 -> 32x32
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True)
        )

        # Decoder: 32x32 -> 64x64 -> 128x128 -> 256x256
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(c3, c2, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True)
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(c2, c1, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True)
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(c1, 3, kernel_size=3, stride=2, padding=1, output_padding=1, bias=True),
            nn.Sigmoid()  # Reconstruct normalized RGB pixel values in [0, 1]
        )

        # Zero Transfer Learning: Initialize all layers from scratch using Kaiming (He) init
        self._init_weights()

    def _init_weights(self):
        """Kaiming (He) normal initialization for conv layers and constant init for BatchNorm."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass reconstructing clean patch from input patch."""
        # Encoder
        e1 = self.enc1(x)   # (B, 16, 128, 128)
        e2 = self.enc2(e1)  # (B, 32, 64, 64)
        e3 = self.enc3(e2)  # (B, 64, 32, 32) (latent bottleneck)

        # Decoder
        d1 = self.dec1(e3)  # (B, 32, 64, 64)
        d2 = self.dec2(d1)  # (B, 16, 128, 128)
        out = self.dec3(d2) # (B, 3, 256, 256)

        return out
