from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torchvision.ops import nms


def clamp_min_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    min_box_size: int,
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    """Expand a box around its center to at least min_box_size x min_box_size, clamped to bounds."""
    if min_box_size <= 0:
        return (
            max(0, int(round(x1))),
            max(0, int(round(y1))),
            min(width, int(round(x2))),
            min(height, int(round(y2))),
        )

    bw = max(float(x2 - x1), float(min_box_size))
    bh = max(float(y2 - y1), float(min_box_size))
    bw = min(bw, float(width))
    bh = min(bh, float(height))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    nx1 = int(round(cx - 0.5 * bw))
    ny1 = int(round(cy - 0.5 * bh))
    nx1 = max(0, min(nx1, width - int(round(bw))))
    ny1 = max(0, min(ny1, height - int(round(bh))))
    nx2 = min(width, nx1 + int(round(bw)))
    ny2 = min(height, ny1 + int(round(bh)))
    return nx1, ny1, nx2, ny2


def apply_nms(
    boxes: Sequence[Tuple[int, int, int, int, float]],
    iou_thr: float = 0.45,
) -> List[Tuple[int, int, int, int, float]]:
    """Run torchvision NMS over (x1, y1, x2, y2, score) tuples."""
    if not boxes:
        return []
    t = torch.tensor(boxes, dtype=torch.float32)
    keep = nms(t[:, :4], t[:, 4], iou_thr)
    return [tuple(boxes[k]) for k in keep.tolist()]


def heatmap_to_boxes(
    heatmap,
    thr: float = 0.5,
    min_area: int = 9,
    iou_thr: float = 0.45,
    min_box_size: int = 0,
    image_shape: Optional[Tuple[int, int]] = None,
) -> List[Tuple[int, int, int, int, float]]:
    """Extract calibrated bounding boxes from a 2D [0, 1] heatmap."""
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.squeeze().detach().cpu().numpy()
    h, w = image_shape if image_shape is not None else heatmap.shape[:2]

    labels, _ = ndimage.label(heatmap > thr)
    boxes: List[Tuple[int, int, int, int, float]] = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        ys, xs = sl
        region = labels[sl] == i
        if int(region.sum()) < min_area:
            continue
        score = float(heatmap[sl][region].max())
        x1, y1, x2, y2 = clamp_min_box(
            xs.start, ys.start, xs.stop, ys.stop, min_box_size=min_box_size, width=w, height=h
        )
        boxes.append((x1, y1, x2, y2, score))
    return apply_nms(boxes, iou_thr=iou_thr)


def crop_boxes(image: torch.Tensor, boxes, size: int = 64, win: int = 48) -> torch.Tensor:
    """Cut a fixed win x win window centered on each box and resize to size x size."""
    C, H, W = image.shape
    eff_win_w = min(win, W)
    eff_win_h = min(win, H)
    half_w = eff_win_w // 2
    half_h = eff_win_h // 2
    crops = []
    for x1, y1, x2, y2, *_ in boxes:
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        x0 = min(max(cx - half_w, 0), max(0, W - eff_win_w))
        y0 = min(max(cy - half_h, 0), max(0, H - eff_win_h))
        c = image[:, y0:y0 + eff_win_h, x0:x0 + eff_win_w].unsqueeze(0)
        crops.append(F.interpolate(c, size=(size, size), mode="bilinear", align_corners=False))
    if not crops:
        return torch.empty(0, C, size, size)
    return torch.cat(crops, 0)
