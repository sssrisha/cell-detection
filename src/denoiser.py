"""Unit 4 Denoising Autoencoder for Microscope Cell Patches.

Syllabus-aligned convolutional encoder-decoder trained completely from scratch
(zero pretrained weights, zero transfer learning) using Kaiming (He) initialization.
Reconstructs clean cytology and histopathology patches from scanner noise and stain artifacts.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def add_microscope_noise(
    x: torch.Tensor,
    gaussian_std: float = 0.08,
    poisson_peak: float = 30.0,
    blur_kernel_size: int = 3,
    blur_p: float = 0.3
) -> torch.Tensor:
    """Corrupts clean microscope patches on-the-fly with realistic sensor noise:
    1. Poisson photon shot noise (signal-dependent noise from camera sensor)
    2. Additive Gaussian electronic readout / thermal noise
    3. Slight optical defocus blur simulating scanner focus drift
    
    Args:
        x: FloatTensor of shape (B, 3, H, W) in [0, 1]
        gaussian_std: Standard deviation of Gaussian readout noise
        poisson_peak: Photon count scaling factor for Poisson shot noise
        blur_kernel_size: Kernel dimension for subtle focal blur
        blur_p: Probability of applying slight optical blur
    Returns:
        Corrupted FloatTensor clamped to [0, 1]
    """
    device = x.device

    # 1. Poisson shot noise (photon arrival statistics)
    if poisson_peak > 0:
        scaled_x = torch.clamp(x * poisson_peak, min=0.0)
        poisson_sample = torch.poisson(scaled_x) / poisson_peak
        noisy = poisson_sample
    else:
        noisy = x.clone()

    # 2. Additive Gaussian readout noise
    if gaussian_std > 0:
        gaussian_noise = torch.randn_like(x) * gaussian_std
        noisy = noisy + gaussian_noise

    # 3. Slight stochastic optical defocus blur
    if blur_kernel_size > 1 and torch.rand(1).item() < blur_p:
        kernel = torch.ones((3, 1, blur_kernel_size, blur_kernel_size), dtype=x.dtype, device=device) / float(blur_kernel_size * blur_kernel_size)
        blurred = F.conv2d(noisy, kernel, padding=blur_kernel_size // 2, groups=3)
        noisy = 0.75 * noisy + 0.25 * blurred

    return torch.clamp(noisy, 0.0, 1.0)


def add_synthetic_noise(
    x: torch.Tensor,
    noise_factor: float = 0.12,
    blur_kernel_size: int = 3
) -> torch.Tensor:
    """Backward-compatible alias for synthetic corruption."""
    return add_microscope_noise(
        x,
        gaussian_std=noise_factor * 0.65,
        poisson_peak=35.0,
        blur_kernel_size=blur_kernel_size,
        blur_p=0.3
    )


def compute_psnr(mse: float, max_val: float = 1.0) -> float:
    """Calculates Peak Signal-to-Noise Ratio (PSNR) in dB."""
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10((max_val ** 2) / mse)


def compute_ssim_tensor(x: torch.Tensor, y: torch.Tensor, window_size: int = 11) -> float:
    """Computes mean Structural Similarity Index (SSIM) between two image batches.
    
    Args:
        x, y: FloatTensors of shape (B, 3, H, W) in [0, 1]
    Returns:
        Scalar float representing mean SSIM
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    sigma = 1.5

    # 1D Gaussian kernel
    coords = torch.arange(window_size, dtype=torch.float32, device=x.device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    kernel = kernel_2d.expand(x.size(1), 1, window_size, window_size).to(x.device)

    mu_x = F.conv2d(x, kernel, padding=window_size // 2, groups=x.size(1))
    mu_y = F.conv2d(y, kernel, padding=window_size // 2, groups=x.size(1))

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(x * x, kernel, padding=window_size // 2, groups=x.size(1)) - mu_x_sq
    sigma_y_sq = F.conv2d(y * y, kernel, padding=window_size // 2, groups=x.size(1)) - mu_y_sq
    sigma_xy = F.conv2d(x * y, kernel, padding=window_size // 2, groups=x.size(1)) - mu_xy

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
    return float(ssim_map.mean().item())


class DenoisingAutoencoder(nn.Module):
    """Compact 3-stage Convolutional Denoising Autoencoder (16 -> 32 -> 64 -> 32 -> 16 -> 3).
    
    Initialized completely from scratch with Kaiming (He) normal initialization.
    Lightweight design ensures fast CPU training and inference on standard laptops.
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
