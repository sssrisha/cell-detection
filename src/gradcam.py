from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Genuine Grad-CAM for a trained CNN classifier."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.device = next(model.parameters()).device
        self.target_layer = target_layer or self._find_last_conv_layer(model)
        if self.target_layer is None:
            raise ValueError("The classifier has no convolutional layer for Grad-CAM")
        self.activations = None
        self.gradients = None
        self._forward_hook = self.target_layer.register_forward_hook(self._save_activation)
        self._backward_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _find_last_conv_layer(self, model: nn.Module) -> Optional[nn.Module]:
        convs = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
        return convs[-1] if convs else None

    def _save_activation(self, _module, _inputs, output):
        self.activations = output

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(
        self,
        crop: torch.Tensor,
        class_index: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        self.model.eval()
        if crop.ndim == 3:
            crop = crop.unsqueeze(0)
        crop = crop.to(self.device).requires_grad_(True)

        logits = self.model(crop)
        if logits.ndim != 2:
            raise RuntimeError(f"Unexpected classifier logits shape: {tuple(logits.shape)}")
        probabilities = torch.softmax(logits, dim=1)
        if class_index is None:
            class_index = int(probabilities.argmax(dim=1).item())

        score = probabilities[0, class_index]
        self.model.zero_grad(set_to_none=True)
        score.backward()

        activations = self.activations
        gradients = self.gradients
        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients")

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(crop.shape[-2], crop.shape[-1]),
            mode="bilinear",
            align_corners=False,
        )
        cam = cam[0, 0].detach().cpu().numpy()
        cam -= cam.min()
        if float(cam.max()) > 0:
            cam /= float(cam.max())
        return cam, class_index, float(probabilities[0, class_index].detach().cpu().item())

    def close(self):
        self._forward_hook.remove()
        self._backward_hook.remove()


def colorize_heatmap(cam: np.ndarray) -> np.ndarray:
    """Convert a 2-D CAM array to a red-green-blue uint8 heatmap."""
    cam = np.clip(cam, 0.0, 1.0)
    try:
        import cv2

        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    except ImportError:
        r = np.uint8(255 * cam)
        g = np.zeros_like(r)
        b = np.uint8(255 * (1.0 - cam))
        return np.stack([r, g, b], axis=-1)


def overlay_gradcam(
    image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
    target_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an RGB HxWx3 array")
    if image.dtype != np.uint8:
        image = np.uint8(np.clip(image, 0.0, 1.0) * 255)

    if target_size is not None:
        height, width = target_size
    else:
        height, width = image.shape[:2]
    heatmap = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((width, height), Image.Resampling.BILINEAR))
    heatmap = colorize_heatmap(heatmap.astype(np.float32) / 255.0)
    return np.uint8(np.clip((1.0 - alpha) * image + alpha * heatmap, 0, 255))
