"""Domain-generalizable histological stain and geometric augmentations.

Implements:
  - Ruifrok-Johnston HED (Hematoxylin-Eosin-DAB) stain perturbation
  - HSV color jitter
  - Random flips, 90-degree rotations, and mild affine transforms (box-synchronized)
  - Mild Gaussian readout noise and defocus blur
  - Lightweight per-patch stain normalization for inference
"""
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageFilter

# Standard Ruifrok & Johnston HED stain matrix (rows: H, E, D; cols: R, G, B)
_HED_FROM_RGB = np.array(
    [
        [0.650, 0.704, 0.286],
        [0.072, 0.990, 0.105],
        [0.268, 0.570, 0.776],
    ],
    dtype=np.float32,
)
_HED_FROM_RGB = _HED_FROM_RGB / np.linalg.norm(_HED_FROM_RGB, axis=1, keepdims=True)
_RGB_FROM_HED = np.linalg.inv(_HED_FROM_RGB).astype(np.float32)


def perturb_hed_stain(
    rgb: np.ndarray,
    alpha_range: Tuple[float, float] = (0.85, 1.15),
    beta_range: Tuple[float, float] = (-0.04, 0.04),
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Perturb H&E/Cytology optical density channels in HED stain space."""
    rng = rng or np.random.default_rng()
    img_f = np.clip(rgb.astype(np.float32) / 255.0, 1e-3, 1.0)
    od = -np.log(img_f)
    hed = od @ _RGB_FROM_HED

    alphas = rng.uniform(alpha_range[0], alpha_range[1], size=(1, 1, 3)).astype(np.float32)
    betas = rng.uniform(beta_range[0], beta_range[1], size=(1, 1, 3)).astype(np.float32)
    hed_aug = np.clip(hed * alphas + betas, 0.0, None)

    od_aug = hed_aug @ _HED_FROM_RGB
    rgb_aug = np.exp(-np.clip(od_aug, 0.0, 6.0))
    return np.clip(rgb_aug * 255.0, 0, 255).astype(np.uint8)


def perturb_hsv(
    rgb: np.ndarray,
    hue_shift: float = 8.0,
    sat_scale: Tuple[float, float] = (0.85, 1.15),
    val_scale: Tuple[float, float] = (0.88, 1.12),
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Apply mild HSV color perturbation for cross-scanner robustness."""
    rng = rng or np.random.default_rng()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue_shift, hue_shift)) % 180.0
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(sat_scale[0], sat_scale[1]), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(val_scale[0], val_scale[1]), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def normalize_stain_patch(rgb: np.ndarray) -> np.ndarray:
    """Lightweight per-patch Lab luminance/contrast normalization for scanner invariance."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_chan = lab[..., 0]
    mean = float(l_chan.mean())
    std = float(l_chan.std()) + 1e-6
    # Gently center luminance toward neutral microscopy exposure without distorting hue
    l_norm = (l_chan - mean) * (36.0 / std) + 175.0
    lab[..., 0] = np.clip(0.5 * l_chan + 0.5 * l_norm, 0.0, 255.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def apply_domain_augmentations(
    img: Image.Image,
    boxes: np.ndarray,
    rng: np.random.Generator = None,
) -> Tuple[Image.Image, np.ndarray]:
    """Apply synchronized geometric + HED/HSV stain + mild noise/blur augmentations."""
    rng = rng or np.random.default_rng()
    w, h = img.size

    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if len(boxes) > 0:
            nb = boxes.copy()
            nb[:, 0] = w - boxes[:, 2]
            nb[:, 2] = w - boxes[:, 0]
            boxes = nb

    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        if len(boxes) > 0:
            nb = boxes.copy()
            nb[:, 1] = h - boxes[:, 3]
            nb[:, 3] = h - boxes[:, 1]
            boxes = nb

    k = int(rng.integers(0, 4))
    if k == 1:
        img = img.transpose(Image.ROTATE_270)
        if len(boxes) > 0:
            nb = boxes.copy()
            nb[:, 0] = h - boxes[:, 3]
            nb[:, 1] = boxes[:, 0]
            nb[:, 2] = h - boxes[:, 1]
            nb[:, 3] = boxes[:, 2]
            boxes = nb
    elif k == 2:
        img = img.transpose(Image.ROTATE_180)
        if len(boxes) > 0:
            nb = boxes.copy()
            nb[:, 0] = w - boxes[:, 2]
            nb[:, 1] = h - boxes[:, 3]
            nb[:, 2] = w - boxes[:, 0]
            nb[:, 3] = h - boxes[:, 1]
            boxes = nb
    elif k == 3:
        img = img.transpose(Image.ROTATE_90)
        if len(boxes) > 0:
            nb = boxes.copy()
            nb[:, 0] = boxes[:, 1]
            nb[:, 1] = w - boxes[:, 2]
            nb[:, 2] = boxes[:, 3]
            nb[:, 3] = w - boxes[:, 0]
            boxes = nb

    rgb = np.asarray(img, dtype=np.uint8)
    if rng.random() < 0.7:
        rgb = perturb_hed_stain(rgb, rng=rng)
    if rng.random() < 0.5:
        rgb = perturb_hsv(rgb, rng=rng)

    # Mild Gaussian readout noise
    if rng.random() < 0.4:
        sigma = float(rng.uniform(2.0, 7.0))
        noise = rng.normal(0.0, sigma, size=rgb.shape).astype(np.float32)
        rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    out_img = Image.fromarray(rgb, mode="RGB")
    if rng.random() < 0.25:
        out_img = out_img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.8))))

    return out_img, boxes
