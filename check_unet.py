import torch
from src.dataset import CellPatchDataset
from src.unet_detector import UNetDetector
from src.box_utils import heatmap_to_boxes

ds = CellPatchDataset("data/processed/midog_splits.csv", split="val", task="mitosis", augment=False)
m = UNetDetector(in_ch=3)
m.load_state_dict(torch.load("results/unet.pt", map_location="cpu"))
m.eval()
for i in range(8):
    s = ds[i]
    hm = m.heatmap(s["image"].unsqueeze(0))[0, 0]
    boxes = heatmap_to_boxes(hm, thr=0.3)
    print(i, "true cells:", len(s["boxes"]), "max prob: %.3f" % hm.max().item(), "predicted boxes:", len(boxes))