# Cell Detection From Scratch: Mitotic & Precancerous Cell Localization

A lightweight, end-to-end deep learning framework trained **completely from scratch** (zero transfer learning and zero pretrained weights) to detect and localize two types of cancer-related cells in microscope images using bounding boxes:

1. **Mitotic Dividing Cells** in histopathology tissue patches (MIDOG++ format).
2. **Abnormal Precancerous Cells** in Pap smear cytology patches (Normal vs. Abnormal binary detection).

> **Research Prototype Disclaimer:** This system is an academic research and decision-support prototype designed to assist specialists by highlighting candidate cells and counts. It is not a standalone clinical diagnostic tool.

---

## Key Features & Design Principles

* **Zero Pretrained Weights:** Every convolutional, normalization, and linear layer is initialized from scratch using Kaiming (He) initialization to demonstrate core deep learning fundamentals.
* **Syllabus-Aligned Architecture:**
  * **Convolutional Denoising Autoencoder:** Cleans scanner noise and stain variation before detection.
  * **Compact 4-Level U-Net Detector:** Predicts 2D Gaussian cell-center probability heatmaps to localize candidate cells with bounding boxes.
  * **Residual CNN + MLP Classification Head:** Classifies `48x48` candidate crops (`Normal/Look-alike` vs. `Target Cell`) to suppress false positives.
  * **Training & Regularization:** Built with Batch Normalization, Residual connections, Dropout, AdamW, Cosine Annealing LR, early stopping, and on-the-fly geometric/stain augmentations.
  * **Explainability:** Grad-CAM overlays highlight the cellular regions driving classifier predictions.
* **Laptop-Friendly & Cloud-Ready:** Compact channel widths (`16 -> 32 -> 64 -> 128`) allow fast CPU smoke-testing and local inference on standard laptops, while supporting mixed-precision (`torch.cuda.amp`) training on free Kaggle or Google Colab T4 GPUs.

---

## Inference Pipeline

`Input Patch (256x256)` → `Denoising Autoencoder` → `Compact U-Net Heatmap` → `Peak Detection & Bounding Boxes` → `Residual CNN Crop Filter` → `Filtered Boxes, Cell Count & Grad-CAM`

---

## Repository Structure

```text
cell-detection-from-scratch/
├── backend/
│   └── main.py                  # FastAPI server exposing /api/predict and serving frontend
├── frontend/
│   ├── index.html               # Single-page medical imaging dashboard
│   ├── style.css                # Custom styles
│   └── app.js                   # API integration, bounding-box viewer & offline mock mode
├── scripts/
│   └── make_sample_data.py      # Generates synthetic 256x256 patches & patient-level splits.csv
├── src/
│   ├── dataset.py               # Unified PyTorch Dataset, Gaussian heatmaps & augmentations
│   ├── denoiser.py              # Convolutional Denoising Autoencoder
│   ├── unet_detector.py         # Lightweight 4-level U-Net heatmap detector
│   ├── box_utils.py             # 2D max-pooling peak extraction to [x1, y1, x2, y2] boxes
│   ├── cnn_classifier.py        # Residual CNN + MLP false-positive filter
│   ├── gradcam.py               # Grad-CAM heatmap generator for cell crops
│   ├── pipeline.py              # End-to-end inference wrapper
│   └── evaluate.py              # Precision, Recall, F1, mAP@0.5 & denoiser ablation
├── train_denoiser.py            # Training script for the Denoising Autoencoder
├── train_detector.py            # Training script for U-Net detector & CNN classifier
├── requirements.txt             # Python dependencies
└── README.md
```

---

## Team Division

| Member | Assigned Modules | Core Deliverables |
|---|---|---|
| **Member 1** | Data Pipeline, Denoising Autoencoder & Web Frontend | `scripts/make_sample_data.py`, `src/dataset.py`, `src/denoiser.py`, `train_denoiser.py`, `frontend/` |
| **Member 2** | U-Net Detector & Residual CNN Classifier | `src/unet_detector.py`, `src/box_utils.py`, `src/cnn_classifier.py`, `train_detector.py` |
| **Member 3** | FastAPI Backend, Inference Pipeline, Evaluation & Grad-CAM | `backend/main.py`, `src/pipeline.py`, `src/evaluate.py`, `src/gradcam.py` |

---

## Quickstart (Local Laptop Setup)

### 1. Clone and Install Dependencies
```bash
git clone [https://github.com/](https://github.com/)<your-username>/cell-detection-from-scratch.git
cd cell-detection-from-scratch
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate Sample Data & Run CPU Smoke Tests
Verify that all models and data loaders run cleanly on a laptop CPU before training on full datasets:
```bash
python scripts/make_sample_data.py
python train_denoiser.py --smoke-test
python train_detector.py --task mitosis --smoke-test
```

### 3. Launch the Web Demo
Start the FastAPI backend and open the web interface in your browser:
```bash
uvicorn backend.main:app --reload --port 8000
```
Open `http://localhost:8000` in your browser (or open `frontend/index.html` directly to test in offline mock preview mode).

---

## Full Training (Kaggle / Google Colab GPU)

1. Prepare patient-level train/val/test splits in `data/splits.csv` with columns: `patient_id,image_path,boxes_json,label,task,split`.
2. Train the Denoising Autoencoder and task-specific detectors:
   ```bash
   python train_denoiser.py --csv data/splits.csv --epochs 30
   python train_detector.py --task mitosis --csv data/splits.csv --epochs 50
   python train_detector.py --task pap --csv data/splits.csv --epochs 50
   ```
3. Run evaluation and the denoiser ablation study:
   ```bash
   python src/evaluate.py --task mitosis --csv data/splits.csv --ablation-denoiser
   ```

---

## Datasets Referenced

* **Mitosis Detection (Histopathology):** [MIDOG++](https://github.com/DeepMicroscopy/MIDOGpp) (multi-domain mitotic figure dataset).
* **Precancerous Cell Detection (Cytology):** [APCData](https://data.mendeley.com/), RIVA, and CRIC cervical Pap smear datasets (grouped into Normal vs. Abnormal lesion classes).
