import io
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF

from src.box_utils import crop_boxes, heatmap_to_boxes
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
            Path("results/unet.pt"),
            Path("checkpoints/unet.pt"),
        ),
        "classifier": (
            Path("results/classifier.pt"),
            Path("checkpoints/classifier.pt"),
        ),
    }

    def __init__(self, base_dir: Optional[Path] = None, device: Optional[str] = None):
        self.base_dir = (base_dir or Path(__file__).resolve().parent.parent).resolve()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.denoiser = DenoisingAutoencoder(base_channels=16).to(self.device)
        self.unet = UNetDetector(in_ch=3, base=16).to(self.device)
        self.classifier = CNNClassifier(
            num_classes=2, in_ch=3, base=32, dropout=0.3
        ).to(self.device)

        self.status = self._load_all()
        self.denoiser.eval()
        self.unet.eval()
        self.classifier.eval()
        self.gradcam = GradCAM(self.classifier) if self.status["classifier"]["loaded"] else None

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
            checkpoint = torch.load(path, map_location=self.device)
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
            "denoiser": self.status["denoiser"],
            "unet": self.status["unet"],
            "classifier": self.status["classifier"],
            "ready": all(value["loaded"] for value in self.status.values()),
        }

    @staticmethod
    def validate_and_preprocess(upload_bytes: bytes) -> Tuple[np.ndarray, torch.Tensor]:
        if not upload_bytes:
            raise ValueError("uploaded file is empty")
        try:
            with Image.open(io.BytesIO(upload_bytes)) as opened:
                opened.verify()
            with Image.open(io.BytesIO(upload_bytes)) as opened:
                image = opened.convert("RGB")
                if image.size != (256, 256):
                    LOGGER.info("Resizing uploaded image from %s to 256x256", image.size)
                    image = image.resize((256, 256), Image.Resampling.BILINEAR)
                rgb = np.asarray(image, dtype=np.uint8).copy()
        except Exception as exc:
            raise ValueError(f"invalid image: {exc}") from exc

        tensor = TF.to_tensor(rgb).float()
        if not torch.isfinite(tensor).all():
            raise ValueError("image contains invalid pixel values")
        return rgb, tensor

    def predict(
        self,
        upload_bytes: bytes,
        task: str,
        use_denoiser: bool = True,
        include_gradcam: bool = True,
        conf_threshold: float = 0.50,
    ) -> Dict:
        task = task.lower().strip()
        if task not in {"mitosis", "pap"}:
            raise ValueError("task must be 'mitosis' or 'pap'")
        conf_threshold = float(conf_threshold)
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be between 0.0 and 1.0")

        missing = [
            name for name, value in self.status.items()
            if use_denoiser and name == "denoiser" and not value["loaded"]
        ]
        required = ["unet", "classifier"]
        if use_denoiser:
            required.append("denoiser")
        missing.extend(name for name in required if not self.status[name]["loaded"])
        if missing:
            raise RuntimeError(
                "model unavailable: " + ", ".join(sorted(set(missing))) +
                ". Required checkpoints are not loaded."
            )

        rgb, image = self.validate_and_preprocess(upload_bytes)
        input_image = image.unsqueeze(0).to(self.device)
        started = time.perf_counter()

        with torch.no_grad():
            processed = self.denoiser(input_image) if use_denoiser else input_image
            heatmap_tensor = self.unet.heatmap(processed)[0, 0]
            heatmap = heatmap_tensor.detach().cpu().numpy()

        boxes = heatmap_to_boxes(heatmap, thr=conf_threshold)
        detections: List[Dict] = []
        gradcam_image = None

        if boxes:
            crops = crop_boxes(processed[0].detach(), boxes, size=64, win=48)
            with torch.no_grad():
                logits = self.classifier(crops.to(self.device))
                probabilities = torch.softmax(logits, dim=1)
                class_ids = probabilities.argmax(dim=1)
                positive_probabilities = probabilities[:, 1]

            best_cam: Optional[np.ndarray] = None
            best_cam_position: Optional[Tuple[int, int, int, int]] = None
            for index, ((x1, y1, x2, y2, heatmap_score), class_id, positive_prob) in enumerate(
                zip(boxes, class_ids.cpu().tolist(), positive_probabilities.cpu().tolist())
            ):
                confidence = positive_prob if class_id == 1 else probabilities[index, class_id].item()
                if class_id == 0:
                    continue
                if confidence < conf_threshold:
                    continue

                label = "Mitotic Figure" if task == "mitosis" else "Abnormal Cytology (Lesion)"
                detections.append({
                    "id": f"cell_{len(detections) + 1:02d}",
                    "label": label,
                    "task": task,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": round(float(confidence), 6),
                    "heatmap_score": round(float(heatmap_score), 6),
                    "is_mitosis": task == "mitosis",
                })

                if include_gradcam and self.gradcam is not None and best_cam is None:
                    cam, cam_class, _ = self.gradcam.generate(crops[index:index + 1], class_index=1)
                    if cam_class == 1:
                        best_cam = cam
                        best_cam_position = (int(x1), int(y1), int(x2), int(y2))

        if best_cam is not None and best_cam_position is not None:
            x1, y1, x2, y2 = best_cam_position
            height, width = rgb.shape[:2]
            cam_full = np.zeros((height, width), dtype=np.float32)
            source_size = 64
            cam_resized = np.asarray(
                TF.resize(
                    torch.from_numpy(best_cam).unsqueeze(0),
                    size=[48, 48],
                    interpolation=TF.InterpolationMode.BILINEAR,
                    antialias=True,
                )[0].cpu().numpy()
            )
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            half = source_size // 2
            x0 = min(max(cx - half, 0), width - source_size)
            y0 = min(max(cy - half, 0), height - source_size)
            cam_full[y0:y0 + 48, x0:x0 + 48] = cam_resized
            gradcam_rgb = overlay_gradcam(rgb, cam_full)
            gradcam_image = _encode_png_base64(gradcam_rgb)

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "task": task,
            "detections": detections,
            "detection_count": len(detections),
            "inference_time_ms": elapsed_ms,
            "denoiser_applied": bool(use_denoiser),
            "gradcam_generated": gradcam_image is not None,
            "gradcam_image": gradcam_image,
        }


def _encode_png_base64(rgb: np.ndarray) -> str:
    import base64

    image = Image.fromarray(rgb, mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
