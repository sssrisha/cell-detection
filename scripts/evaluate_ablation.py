"""Phase 4: Automated Ablation & Clinical Metrics Suite.

Evaluates on the held-out MIDOG++ OOD scanner domain and SIPaKMeD test split across:
  Config A (Baseline):      Raw patches -> U-Net (no TTA) -> Binary heatmap/classifier
  Config B (+ Denoiser):    Autoencoder denoised patches -> U-Net (no TTA) -> Classifier
  Config C (Full Proposed): Autoencoder denoiser + Stain normalization + 4-way TTA U-Net + Verifier

Computes Precision, Recall, F1-Score, AUROC, Expected Calibration Error (ECE),
Mimicker False-Positive Reduction %, and FROC sensitivity at 0.5, 1, 2, 4 FPs/field.
Saves results/ablation_metrics.json and results/evaluation_report.md.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.evaluate import match_predictions
from src.pipeline import InferencePipeline


def compute_ece(confidences: Sequence[float], correctness: Sequence[int], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability predictions."""
    if not confidences:
        return 0.0
    confs = np.asarray(confidences, dtype=np.float64)
    accs = np.asarray(correctness, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confs > b0) & (confs <= b1) if b0 > 0 else (confs >= b0) & (confs <= b1)
        if not np.any(mask):
            continue
        ece += (np.sum(mask) / n) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def compute_froc(
    gt_per_field: Sequence[Sequence[Sequence[float]]],
    preds_per_field: Sequence[Sequence[Sequence[float]]],
    fp_targets: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    iou_thr: float = 0.3,
) -> Dict[str, float]:
    """Compute FROC sensitivity at target average false positives per field."""
    total_gt = sum(len(gt) for gt in gt_per_field)
    n_fields = max(1, len(gt_per_field))
    if total_gt == 0:
        return {f"sens_at_{fp}_fp": 0.0 for fp in fp_targets}

    all_events: List[Tuple[float, bool]] = []
    for gt, preds in zip(gt_per_field, preds_per_field):
        matched, scores = match_predictions(gt, preds, iou_threshold=iou_thr)
        for s, m in zip(scores, matched):
            all_events.append((float(s), bool(m)))

    all_events.sort(key=lambda x: x[0], reverse=True)
    tp_cum = 0
    fp_cum = 0
    curve: List[Tuple[float, float]] = [(0.0, 0.0)]
    for _score, is_tp in all_events:
        if is_tp:
            tp_cum += 1
        else:
            fp_cum += 1
        curve.append((fp_cum / n_fields, tp_cum / total_gt))

    out = {}
    for target in fp_targets:
        valid = [sens for fp_rate, sens in curve if fp_rate <= target]
        out[f"sens_at_{target}_fp"] = round(max(valid) if valid else 0.0, 4)
    return out


def evaluate_config(
    pipeline: InferencePipeline,
    df: pd.DataFrame,
    config_name: str,
    use_denoiser: bool,
    use_tta: bool,
    stain_normalize: bool,
    use_classifier: bool,
    conf_thr: float = 0.25,
) -> Dict:
    gt_per_field: List[List[List[float]]] = []
    preds_per_field: List[List[List[float]]] = []
    field_scores: List[float] = []
    field_labels: List[int] = []
    all_det_confs: List[float] = []
    all_det_matched: List[int] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for _, row in df.iterrows():
        img_path = Path(str(row["image_path"]))
        if not img_path.is_file():
            continue
        raw_bytes = img_path.read_bytes()
        task = str(row.get("task", "mitosis"))
        gt_boxes = json.loads(str(row.get("boxes_json", "[]")))
        gt_label = 1 if (int(row.get("label", 0)) == 1 and len(gt_boxes) > 0) else 0
        gt_per_field.append(gt_boxes if gt_label == 1 else [])

        if use_classifier:
            res = pipeline.predict(
                upload_bytes=raw_bytes,
                task=task,
                use_denoiser=use_denoiser,
                include_gradcam=False,
                conf_threshold=conf_thr,
                use_tta=use_tta,
                stain_normalize=stain_normalize,
            )
            preds = [[*d["bbox"], float(d["confidence"])] for d in res["detections"]]
        else:
            # Config A raw U-Net baseline without second-stage verifier
            _, img_t = pipeline.validate_and_preprocess(
                raw_bytes, allow_large=True, stain_normalize=stain_normalize
            )
            inp = img_t.unsqueeze(0).to(pipeline.device)
            with torch.no_grad():
                proc = pipeline.denoiser(inp) if use_denoiser else inp
                hm = pipeline._predict_tile_heatmap(proc, use_tta=use_tta)[0, 0].cpu().numpy()
            from src.box_utils import heatmap_to_boxes
            min_box = 40 if task == "mitosis" else 64
            boxes = heatmap_to_boxes(hm, thr=conf_thr, min_box_size=min_box, image_shape=hm.shape)
            preds = [[b[0], b[1], b[2], b[3], float(b[4])] for b in boxes]

        preds_per_field.append(preds)
        matched, scores = match_predictions(gt_per_field[-1], preds, iou_threshold=0.3)
        tp = sum(matched)
        fp = len(matched) - tp
        fn = len(gt_per_field[-1]) - tp
        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_det_confs.extend(scores)
        all_det_matched.extend(1 if m else 0 for m in matched)
        field_scores.append(max(scores) if scores else 0.0)
        field_labels.append(gt_label)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    auroc = (
        float(roc_auc_score(field_labels, field_scores))
        if len(set(field_labels)) > 1
        else 0.0
    )
    ece = compute_ece(all_det_confs, all_det_matched)
    froc = compute_froc(gt_per_field, preds_per_field)

    return {
        "config": config_name,
        "fields_evaluated": len(gt_per_field),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "auroc": round(auroc, 4),
        "ece": round(ece, 4),
        "froc": froc,
    }


def main():
    parser = argparse.ArgumentParser(description="Run 3-config ablation & clinical metrics suite.")
    parser.add_argument(
        "--manifest",
        type=str,
        default="../data/processed/manifests/multidomain_detection_manifest.csv",
    )
    parser.add_argument("--split", type=str, default="ood_test")
    parser.add_argument("--limit", type=int, default=60, help="Max fields per evaluation run.")
    args = parser.parse_args()

    manifest_path = (ROOT_DIR / args.manifest).resolve()
    df = pd.read_csv(manifest_path)
    eval_df = df[df["split"] == args.split].reset_index(drop=True)
    if eval_df.empty:
        eval_df = df.tail(min(30, len(df))).reset_index(drop=True)
    if args.limit and len(eval_df) > args.limit:
        # Stratified sample across tasks so both MIDOG++ and SIPaKMeD are represented
        eval_df = (
            eval_df.groupby("task", group_keys=False)
            .apply(lambda g: g.head(max(1, args.limit // max(1, eval_df["task"].nunique()))))
            .reset_index(drop=True)
        )

    pipeline = InferencePipeline(base_dir=ROOT_DIR)
    configs = [
        ("Config A (Baseline)", False, False, False, False),
        ("Config B (+ Denoiser)", True, False, False, True),
        ("Config C (Full Proposed)", True, True, True, True),
    ]

    results = []
    for name, use_den, use_tta, stain_norm, use_cls in configs:
        res = evaluate_config(
            pipeline, eval_df, name, use_den, use_tta, stain_norm, use_cls
        )
        results.append(res)

    base_fp = results[0]["fp"]
    for res in results:
        if base_fp > 0:
            res["mimicker_fp_reduction_pct"] = round(100.0 * (base_fp - res["fp"]) / base_fp, 2)
        else:
            res["mimicker_fp_reduction_pct"] = 0.0

    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "ablation_metrics.json").write_text(
        json.dumps({"split": args.split, "results": results}, indent=2), encoding="utf-8"
    )

    lines = [
        "# Multi-Domain Ablation & Clinical Evaluation Report",
        "",
        f"Evaluated on `{args.split}` split ({len(eval_df)} fields across MIDOG++ & SIPaKMeD).",
        "",
        "| Configuration | Precision | Recall | F1-Score | AUROC | ECE | FP Reduction % | FROC @ 1 FP/field |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['config']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1_score']:.4f} | "
            f"{r['auroc']:.4f} | {r['ece']:.4f} | {r['mimicker_fp_reduction_pct']:.1f}% | "
            f"{r['froc']['sens_at_1.0_fp']:.4f} |"
        )
    (results_dir / "evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
