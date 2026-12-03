import io
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF

from src.augmentations import normalize_stain_patch
from src.box_utils import apply_nms, crop_boxes, heatmap_to_boxes
from src.cnn_classifier import CNNClassifier
from src.denoiser import DenoisingAutoencoder
from src.gradcam import GradCAM, overlay_gradcam
from src.unet_detector import UNetDetector

LOGGER = logging.getLogger("cell-detection.pipeline")


class InferencePipeline:
    CHECKPOINT_CANDIDATES = {
        "denoiser": (
            Path("checkpoints/denoiser.pt"),
            Path("results/denoiser.pt"),
        ),
        "unet": (
            Path("checkpoints/unet.pt"),
            Path("results/unet.pt"),
        ),
        "classifier": (
            Path("checkpoints/classifier.pt"),
            Path("results/classifier.pt"),
        ),
    }

    TILE_SIZE = 256
    TILE_OVERLAP = 64

    def __init__(self, base_dir: Optional[Path] = None, device: Optional[str] = None):
        self.base_dir = (base_dir or Path(__file__).resolve().parent.parent).resolve()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.denoiser = DenoisingAutoencoder(base_channels=16).to(self.device)
        self.unet = UNetDetector(in_ch=3, base=16).to(self.device)
        self.classifier_num_classes = self._detect_classifier_classes()
        self.classifier = CNNClassifier(
            num_classes=self.classifier_num_classes, in_ch=3, base=32, dropout=0.3
        ).to(self.device)

        self.status = self._load_all()
        self.denoiser.eval()
        self.unet.eval()
        self.classifier.eval()
        self.gradcam = GradCAM(self.classifier) if self.status["classifier"]["loaded"] else None

    def _detect_classifier_classes(self) -> int:
        path = self._resolve_checkpoint("classifier")
        if path is None:
            return 3
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            sd = self._extract_state_dict(ckpt, "classifier")
            for key in ("head.4.weight", "head.3.weight"):
                if key in sd and hasattr(sd[key], "shape"):
                    return int(sd[key].shape[0])
        except Exception:
            pass
        return 2

    def _resolve_checkpoint(self, model_name: str) -> Optional[Path]:
        for relative in self.CHECKPOINT_CANDIDATES[model_name]:
            candidate = self.base_dir / relative
            if candidate.is_file():
                return candidate
        return None

    def _extract_state_dict(self, checkpoint, model_name: str) -> Dict:
        if not isinstance(checkpoint, dict):
            if hasattr(checkpoint, "state_dict"):
                return checkpoint.state_dict()
            raise RuntimeError(f"{model_name} checkpoint is not a dictionary or state_dict object")
        for key in ("model_state_dict", "state_dict", "network"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
        return checkpoint

    def _load_model(self, model_name: str, model: torch.nn.Module) -> Dict:
        path = self._resolve_checkpoint(model_name)
        status = {"loaded": False, "path": str(path) if path else None, "error": None}
        if path is None:
            status["error"] = "checkpoint not found"
            return status
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            state_dict = self._extract_state_dict(checkpoint, model_name)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            status["loaded"] = True
            LOGGER.info("Loaded %s checkpoint from %s", model_name, path)
        except Exception as exc:
            status["error"] = f"{type(exc).__name__}: {exc}"
            LOGGER.exception("Failed to load %s checkpoint", model_name)
        return status

    def _load_all(self) -> Dict:
        return {
            "denoiser": self._load_model("denoiser", self.denoiser),
            "unet": self._load_model("unet", self.unet),
            "classifier": self._load_model("classifier", self.classifier),
        }

    def status_payload(self) -> Dict:
        return {
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "classifier_num_classes": self.classifier_num_classes,
            "denoiser": self.status["denoiser"],
            "unet": self.status["unet"],
            "classifier": self.status["classifier"],
            "ready": all(value["loaded"] for value in self.status.values()),
        }

    @staticmethod
    def validate_and_preprocess(
        upload_bytes: bytes,
        allow_large: bool = True,
        stain_normalize: bool = False,
    ) -> Tuple[np.ndarray, torch.Tensor]:
        if not upload_bytes:
            raise ValueError("uploaded file is empty")
        try:
            with Image.open(io.BytesIO(upload_bytes)) as opened:
                opened.verify()
            with Image.open(io.BytesIO(upload_bytes)) as opened:
                image = opened.convert("RGB")
                w, h = image.size
                if w < 256 or h < 256 or (not allow_large and (w, h) != (256, 256)):
                    new_w = max(256, w) if allow_large else 256
                    new_h = max(256, h) if allow_large else 256
                    image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
                rgb = np.asarray(image, dtype=np.uint8).copy()
        except Exception as exc:
            raise ValueError(f"invalid image: {exc}") from exc

        if stain_normalize:
            rgb = normalize_stain_patch(rgb)

        tensor = TF.to_tensor(rgb).float()
        if not torch.isfinite(tensor).all():
            raise ValueError("image contains invalid pixel values")
        return rgb, tensor

    @torch.no_grad()
    def _predict_tile_heatmap(self, tile_batch: torch.Tensor, use_tta: bool = True) -> torch.Tensor:
        """Run U-Net over a (B, 3, H, W) tile batch with optional 4-way TTA."""
        hm = self.unet.heatmap(tile_batch)
        if not use_tta:
            return hm

        # View 2: Horizontal flip
        hm_hf = torch.flip(self.unet.heatmap(torch.flip(tile_batch, dims=[3])), dims=[3])
        # View 3: Vertical flip
        hm_vf = torch.flip(self.unet.heatmap(torch.flip(tile_batch, dims=[2])), dims=[2])
        # View 4: 90-degree rotation (k=1) -> invert (k=3)
        hm_r90 = torch.rot90(self.unet.heatmap(torch.rot90(tile_batch, k=1, dims=(2, 3))), k=3, dims=(2, 3))
        return 0.25 * (hm + hm_hf + hm_vf + hm_r90)

    def _tile_origins(self, width: int, height: int) -> List[Tuple[int, int]]:
        tile = self.TILE_SIZE
        stride = tile - self.TILE_OVERLAP
        xs = list(range(0, max(1, width - tile + 1), stride))
        ys = list(range(0, max(1, height - tile + 1), stride))
        if xs[-1] + tile < width:
            xs.append(max(0, width - tile))
        if ys[-1] + tile < height:
            ys.append(max(0, height - tile))
        return [(x, y) for y in ys for x in xs]

    def predict(
        self,
        upload_bytes: bytes,
        task: str,
        use_denoiser: bool = True,
        include_gradcam: bool = True,
        conf_threshold: float = 0.50,
        use_tta: bool = True,
        stain_normalize: bool = False,
    ) -> Dict:
        task = task.lower().strip()
        if task not in {"mitosis", "pap"}:
            raise ValueError("task must be 'mitosis' or 'pap'")
        conf_threshold = float(conf_threshold)
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be between 0.0 and 1.0")

        required = ["unet", "classifier"] + (["denoiser"] if use_denoiser else [])
        missing = [name for name in required if not self.status[name]["loaded"]]
        if missing:
            raise RuntimeError(
                "model unavailable: " + ", ".join(sorted(set(missing))) +
                ". Required checkpoints are not loaded."
            )

        rgb, image = self.validate_and_preprocess(
            upload_bytes, allow_large=True, stain_normalize=stain_normalize
        )
        _, height, width = image.shape
        started = time.perf_counter()

        min_box_size = 40 if task == "mitosis" else 64
        origins = self._tile_origins(width, height)
        tile_tensors = torch.stack(
            [image[:, y0:y0 + self.TILE_SIZE, x0:x0 + self.TILE_SIZE] for x0, y0 in origins],
            dim=0,
        ).to(self.device)

        with torch.no_grad():
            processed_tiles = self.denoiser(tile_tensors) if use_denoiser else tile_tensors
            heatmaps = self._predict_tile_heatmap(processed_tiles, use_tta=use_tta)

        # Map tile boxes back to full-image space and merge via NMS
        all_boxes: List[Tuple[int, int, int, int, float]] = []
        for idx, (x0, y0) in enumerate(origins):
            hm_np = heatmaps[idx, 0].detach().cpu().numpy()
            tile_boxes = heatmap_to_boxes(
                hm_np,
                thr=conf_threshold,
                min_box_size=min_box_size,
                image_shape=(self.TILE_SIZE, self.TILE_SIZE),
            )
            for bx1, by1, bx2, by2, score in tile_boxes:
                all_boxes.append((
                    max(0, bx1 + x0),
                    max(0, by1 + y0),
                    min(width, bx2 + x0),
                    min(height, by2 + y0),
                    score,
                ))

        boxes = apply_nms(all_boxes, iou_thr=0.45)

        detections: List[Dict] = []
        gradcam_image = None
        best_cam: Optional[np.ndarray] = None
        best_cam_position: Optional[Tuple[int, int, int, int]] = None

        if boxes:
            # Crop from crisp original image to preserve chromatin texture
            crops = crop_boxes(image.detach(), boxes, size=64, win=48)
            with torch.no_grad():
                logits = self.classifier(crops.to(self.device))
                probabilities = torch.softmax(logits, dim=1)
                class_ids = probabilities.argmax(dim=1).cpu().tolist()

            pos_idx = 2 if self.classifier_num_classes == 3 else 1
            for index, ((x1, y1, x2, y2, heatmap_score), class_id) in enumerate(zip(boxes, class_ids)):
                probs_row = probabilities[index].cpu().tolist()
                pos_prob = float(probs_row[pos_idx])
                mimicker_prob = float(probs_row[1]) if self.classifier_num_classes == 3 else 0.0

                # Skip pure normal/background (class 0); allow borderline mimickers if pos_prob >= conf_threshold
                if class_id == 0:
                    continue
                if pos_prob < conf_threshold and not (self.classifier_num_classes == 3 and mimicker_prob >= 0.35 and pos_prob >= conf_threshold * 0.7):
                    continue

                review_flag = (
                    "high_confidence"
                    if (pos_prob >= 0.75 and mimicker_prob < 0.35)
                    else "borderline_mimicker"
                )
                label = "Mitotic Figure" if task == "mitosis" else "Abnormal Cytology (Lesion)"
                detections.append({
                    "id": f"cell_{len(detections) + 1:02d}",
                    "label": label,
                    "task": task,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": round(pos_prob, 6),
                    "mimicker_prob": round(mimicker_prob, 6),
                    "predicted_class": int(class_id),
                    "review_flag": review_flag,
                    "heatmap_score": round(float(heatmap_score), 6),
                    "is_mitosis": task == "mitosis",
                })

                if include_gradcam and self.gradcam is not None and best_cam is None:
                    cam, _, _ = self.gradcam.generate(crops[index:index + 1], class_index=pos_idx)
                    best_cam = cam
                    best_cam_position = (int(x1), int(y1), int(x2), int(y2))

        if best_cam is not None and best_cam_position is not None:
            x1, y1, x2, y2 = best_cam_position
            cam_full = np.zeros((height, width), dtype=np.float32)
            win = min(48, width, height)
            cam_resized = np.asarray(
                TF.resize(
                    torch.from_numpy(best_cam).unsqueeze(0),
                    size=[win, win],
                    interpolation=TF.InterpolationMode.BILINEAR,
                    antialias=True,
                )[0].cpu().numpy()
            )
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            half = win // 2
            x0 = min(max(cx - half, 0), max(0, width - win))
            y0 = min(max(cy - half, 0), max(0, height - win))
            cam_full[y0:y0 + win, x0:x0 + win] = cam_resized
            gradcam_rgb = overlay_gradcam(rgb, cam_full)
            gradcam_image = _encode_png_base64(gradcam_rgb)

        denoised_image = None
        if use_denoiser:
            # Reconstruct denoised canvas (for 256x256 single tile or stitched tiles)
            denoised_canvas = np.zeros((height, width, 3), dtype=np.float32)
            weight_canvas = np.zeros((height, width, 1), dtype=np.float32)
            for idx, (x0, y0) in enumerate(origins):
                tile_np = (
                    processed_tiles[idx].detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
                )
                denoised_canvas[y0:y0 + self.TILE_SIZE, x0:x0 + self.TILE_SIZE] += tile_np
                weight_canvas[y0:y0 + self.TILE_SIZE, x0:x0 + self.TILE_SIZE] += 1.0
            denoised_np = np.clip(denoised_canvas / np.maximum(weight_canvas, 1.0), 0, 255).astype(np.uint8)
            denoised_image = _encode_png_base64(denoised_np)

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "task": task,
            "image_width": width,
            "image_height": height,
            "sliding_window_tiles": len(origins),
            "tta_applied": bool(use_tta),
            "detections": detections,
            "detection_count": len(detections),
            "inference_time_ms": elapsed_ms,
            "denoiser_applied": bool(use_denoiser),
            "denoised_image": denoised_image,
            "gradcam_generated": gradcam_image is not None,
            "gradcam_image": gradcam_image,
        }


def _encode_png_base64(rgb: np.ndarray) -> str:
    import base64

    image = Image.fromarray(rgb, mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
