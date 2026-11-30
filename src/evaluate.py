"""Offline evaluation for detection, classification, and denoiser ablation.

This module uses ground-truth annotations and real model checkpoints only.
It raises a clear error if required checkpoints or datasets are unavailable.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_recall_curve,
    roc_auc_score,
)

from src.box_utils import crop_boxes
from src.dataset import CellPatchDataset
from src.pipeline import InferencePipeline


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, box_a[:4])
    bx1, by1, bx2, by2 = map(float, box_b[:4])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_predictions(
    ground_truth: Sequence[Sequence[float]],
    predictions: Sequence[Sequence[float]],
    iou_threshold: float = 0.5,
) -> Tuple[List[bool], List[float]]:
    gt_used = [False] * len(ground_truth)
    matched = [False] * len(predictions)
    scores = [float(pred[-1]) for pred in predictions]
    order = sorted(range(len(predictions)), key=lambda i: scores[i], reverse=True)
    for pred_index in order:
        pred = predictions[pred_index]
        best_iou = 0.0
        best_gt = -1
        for gt_index, gt in enumerate(ground_truth):
            if gt_used[gt_index]:
                continue
            iou = box_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_gt = gt_index
        if best_gt >= 0 and best_iou >= iou_threshold:
            gt_used[best_gt] = True
            matched[pred_index] = True
    return matched, scores


def detection_metrics(
    all_ground_truth: Sequence[Sequence[Sequence[float]]],
    all_predictions: Sequence[Sequence[Sequence[float]]],
    iou_threshold: float = 0.5,
) -> Dict:
    tp = fp = fn = 0
    all_scores: List[float] = []
    all_flags: List[int] = []

    for ground_truth, predictions in zip(all_ground_truth, all_predictions):
        gt = [box[:4] for box in ground_truth]
        preds = [[*box[:4], float(box[-1])] for box in predictions]
        matched, scores = match_predictions(gt, preds, iou_threshold)
        tp += sum(matched)
        fp += len(matched) - sum(matched)
        fn += len(gt) - sum(matched)
        all_scores.extend(scores)
        all_flags.extend(1 if flag else 0 for flag in matched)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    average_precision = 0.0
    if all_scores:
        order = np.argsort(np.asarray(all_scores))[::-1]
        flags = np.asarray(all_flags)[order]
        cum_tp = np.cumsum(flags)
        cum_fp = np.cumsum(1 - flags)
        precisions = cum_tp / (cum_tp + cum_fp)
        recalls = cum_tp / max(sum(1 for gt in all_ground_truth for _ in gt), 1)
        average_precision = float(np.sum((recalls[1:] - recalls[:-1]) * precisions[1:]))
        if len(recalls) and recalls[0] > 0:
            average_precision = max(float(average_precision), float(precisions[0] * recalls[0]))

    return {
        "iou_threshold": iou_threshold,
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "average_precision": round(float(average_precision), 6),
        "mAP@0.5": round(float(average_precision), 6),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def evaluate_classifier(model, dataloader, device) -> Dict:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    y_score: List[float] = []
    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"]
            boxes = batch["boxes"]
            for image, ground_truth_boxes, row_label, row_task in zip(
                images, boxes, batch["label"], batch["task"]
            ):
                if row_task != "pap":
                    continue
                positive_crops = ground_truth_boxes if len(ground_truth_boxes) else torch.zeros((0, 4))
                crops = crop_boxes(image, positive_crops.tolist(), size=64, win=48)
                if len(crops):
                    logits = model(crops.to(device))
                    probabilities = torch.softmax(logits, dim=1)
                    pred = int(probabilities[:, 1].max().ge(0.5).item())
                    score = float(probabilities[:, 1].max().item())
                else:
                    center_box = [(104, 104, 152, 152, 1.0)]
                    crop = crop_boxes(image, center_box, size=64, win=48)
                    logits = model(crop.to(device))
                    probabilities = torch.softmax(logits, dim=1)
                    pred = int(probabilities[0, 1].item() >= 0.5)
                    score = float(probabilities[0, 1].item())
                y_true.append(int(row_label.item()))
                y_pred.append(pred)
                y_score.append(score)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    result = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if len(set(y_true)) == 2:
        result["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 6)
    else:
        result["roc_auc"] = None
    return result


def save_confusion_plot(confusion: Sequence[Sequence[int]], path: Path):
    matrix = np.asarray(confusion)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Normal", "Abnormal"])
    ax.set_yticks([0, 1], labels=["Normal", "Abnormal"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate actual trained cell detection models")
    parser.add_argument("--csv", nargs="+", required=True)
    parser.add_argument("--task", choices=["mitosis", "pap", "all"], default="mitosis")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--conf-threshold", type=float, default=0.5)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--denoiser-ablation", action="store_true")
    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve() if args.base_dir else Path.cwd()
    pipeline = InferencePipeline(base_dir=base_dir)
    status = pipeline.status_payload()
    if not status["ready"]:
        raise SystemExit(
            "Evaluation unavailable: missing/incompatible checkpoints. "
            f"Status: {json.dumps(status, indent=2)}"
        )

    from torch.utils.data import DataLoader
    from src.dataset import collate_cell_patches

    result: Dict = {"task": args.task, "split": args.split}
    results_dir = (base_dir / args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset_task = None if args.task == "all" else args.task
    test_dataset = CellPatchDataset(
        args.csv,
        split=args.split,
        task=dataset_task,
        augment=False,
    )
    if len(test_dataset) == 0:
        raise SystemExit(f"No {args.split} samples found for task={args.task}")

    ground_truth: List[List[Sequence[float]]] = []
    predictions: List[List[Sequence[float]]] = []

    dataloader = DataLoader(
        test_dataset,
        batch_size=args.batch,
        shuffle=False,
        collate_fn=collate_cell_patches,
        num_workers=0,
    )

    if args.task in {"mitosis", "all"}:
        denoiser_modes = [True]
        if args.denoiser_ablation:
            denoiser_modes.append(False)
        for use_denoiser in denoiser_modes:
            ground_truth = []
            predictions = []
            mode_name = "denoiser_on" if use_denoiser else "denoiser_off"
            for index in range(len(test_dataset)):
                sample = test_dataset[index]
                if sample["task"] != "mitosis" and args.task != "all":
                    continue
                image = np.uint8(sample["image"].permute(1, 2, 0).numpy() * 255)
                _, buffer = _pil_bytes(image)
                prediction = pipeline.predict(
                    buffer,
                    task="mitosis",
                    use_denoiser=use_denoiser,
                    include_gradcam=False,
                    conf_threshold=args.conf_threshold,
                )
                ground_truth.append(sample["boxes"].tolist())
                predictions.append([
                    [*detection["bbox"], detection["confidence"]]
                    for detection in prediction["detections"]
                ])
            result[mode_name] = detection_metrics(
                ground_truth,
                predictions,
                args.iou_threshold,
            )

    if args.task in {"pap", "all"}:
        result["pap_classification"] = evaluate_classifier(
            pipeline.classifier,
            dataloader,
            pipeline.device,
        )
        save_confusion_plot(
            result["pap_classification"]["confusion_matrix"],
            results_dir / "pap_confusion_matrix.png",
        )

    metrics_path = results_dir / "evaluation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2))
    print(f"Saved metrics to {metrics_path}")


def _pil_bytes(image: np.ndarray) -> Tuple[Path, bytes]:
    import io

    pil_image = Image.fromarray(image, mode="RGB")
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return Path("memory"), buffer.getvalue()


if __name__ == "__main__":
    main()
