import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torchvision.ops import nms


def heatmap_to_boxes(heatmap, thr=0.5, min_area=9, iou_thr=0.5):
    """heatmap: 2D numpy array or tensor in [0,1].
    Returns list of (x1, y1, x2, y2, score)."""
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.squeeze().detach().cpu().numpy()
    labels, n = ndimage.label(heatmap > thr)
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        ys, xs = sl
        region = labels[sl] == i
        if region.sum() < min_area:
            continue
        score = float(heatmap[sl][region].max())
        boxes.append((xs.start, ys.start, xs.stop, ys.stop, score))
    if not boxes:
        return []
    t = torch.tensor(boxes, dtype=torch.float32)
    keep = nms(t[:, :4], t[:, 4], iou_thr)
    return [tuple(boxes[k]) for k in keep.tolist()]


def crop_boxes(image, boxes, size=64, win=48):
    """image: tensor (C,H,W). For each box, cut a fixed win x win window
    centred on the box centre (kept inside the image), resize to size x size.
    Fixed window = predicted blobs and ground-truth boxes give similar crops.
    Returns tensor (N, C, size, size)."""
    C, H, W = image.shape
    half = win // 2
    crops = []
    for x1, y1, x2, y2, *_ in boxes:
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        x0 = min(max(cx - half, 0), W - win)
        y0 = min(max(cy - half, 0), H - win)
        c = image[:, y0:y0 + win, x0:x0 + win].unsqueeze(0)
        crops.append(F.interpolate(c, size=(size, size), mode="bilinear", align_corners=False))
    if not crops:
        return torch.empty(0, C, size, size)
    return torch.cat(crops, 0)


if __name__ == "__main__":
    hm = np.zeros((256, 256), dtype=np.float32)
    hm[50:70, 60:80] = 0.9
    hm[150:165, 200:215] = 0.8
    b = heatmap_to_boxes(hm)
    print(b)
    print(crop_boxes(torch.rand(3, 256, 256), b).shape)  # (2, 3, 64, 64)