# Cell Detection From Scratch: Mitotic & Precancerous Cell Localization

A lightweight, end-to-end deep learning framework trained **completely from scratch** (zero transfer learning and zero pretrained weights) to detect and localize two types of cancer-related cells in microscope images using bounding boxes:

1. **Mitotic Dividing Cells** in histopathology tissue patches (MIDOG++ format).
2. **Abnormal Precancerous Cells** in Pap smear cytology patches (Normal vs. Abnormal binary detection).

> **Research Prototype Disclaimer:** This system is an academic research and decision-support prototype designed to assist specialists by highlighting candidate cells and counts. It is not a standalone clinical diagnostic tool.

---

## Key Features & Design Principles

* **Zero Pretrained Weights:** Every convolutional, normalization, and linear layer is initialized from scratch using Kaiming (He) initialization to demonstrate core deep learning fundamentals.
* **Syllabus-Aligned Architecture:**
  * **Convolutional Denoising Autoencoder (Unit 4):** Cleans scanner noise and stain variation before detection.
  * **Compact 4-Level U-Net Detector:** Predicts 2D Gaussian cell-center probability heatmaps to localize candidate cells with bounding boxes.
  * **Residual CNN + MLP Classification Head:** Classifies `48x48` candidate crops (`Normal/Look-alike` vs. `Target Cell`) to suppress false positives.
  * **Training & Regularization:** Built with Batch Normalization, Residual connections, Dropout, AdamW, Cosine Annealing LR, early stopping, and on-the-fly geometric/stain augmentations.
  * **Explainability:** Grad-CAM overlays highlight the cellular regions driving classifier predictions.
* **Laptop-Friendly & Cloud-Ready:** Compact channel widths (`16 -> 32 -> 64 -> 128`) allow fast CPU smoke-testing and local inference on standard laptops, while supporting mixed-precision (`torch.cuda.amp`) training on free Kaggle or Google Colab T4 GPUs.

---

## Inference Pipeline

```text
Input Patch (256x256)
        │
        ▼
Denoising Autoencoder (Reconstructs clean, denoised cytology / histopathology patch)
        │
        ▼
Compact U-Net Heatmap Detector (Predicts 2D Gaussian probability heatmap)
        │
        ▼
Peak Detection & Bounding Box Extraction (Local 2D max-pooling & box coordinate extraction)
        │
        ▼
Residual CNN Crop Filter (Validates 48x48 candidate crops to eliminate false positives)
        │
        ▼
Final Detections, Cell Count & Grad-CAM Visualizations
```

---

## Repository Structure

```text
cell-detection/
├── .gitignore                # Git ignore rules for checkpoints, virtualenvs, datasets
├── requirements.txt          # Python dependencies
├── README.md                 # Project architecture, guidelines, and instructions
├── backend/
│   └── main.py               # FastAPI server exposing /api/predict and static frontend hosting
├── frontend/
│   ├── index.html            # Medical imaging dashboard (Tailwind CSS CDN)
│   ├── style.css             # Modern dashboard styles & glassmorphic UI
│   └── app.js                # Interactive canvas viewer, API connector & offline preview mode
├── scripts/
│   ├── download_midog_subset.py # Figshare v2 API 40-image subset downloader (~4GB)
│   ├── prepare_midog.py      # 256x256 patch extraction from MIDOG++ whole slide images
│   ├── prepare_apcdata.py    # Standardized 256x256 patch preparation from Pap smear data
│   └── make_sample_data.py   # Generates 32 synthetic microscope patches & splits.csv
├── src/
│   ├── __init__.py
│   ├── dataset.py            # Unified PyTorch Dataset with Gaussian heatmaps & augmentations
│   ├── denoiser.py           # Unit 4 Convolutional Denoising Autoencoder
│   ├── unet_detector.py      # Lightweight 4-level U-Net heatmap detector
│   ├── box_utils.py          # 2D max-pooling peak extraction to [x1, y1, x2, y2] boxes
│   ├── cnn_classifier.py     # Residual CNN + MLP false-positive filter
│   ├── gradcam.py            # Grad-CAM heatmap generator for cell crops
│   ├── pipeline.py           # End-to-end inference wrapper
│   └── evaluate.py           # Precision, Recall, F1, mAP@0.5 & denoiser ablation
├── sample_data/              # Synthetic test data for fast CPU smoke testing
│   ├── images/
│   └── splits.csv
├── train_denoiser.py         # Training script for the Denoising Autoencoder (with --smoke-test)
└── train_detector.py         # Training script for U-Net detector & CNN classifier
```

---

## Team Division (3-Member Architecture)

| Member | Assigned Modules | Core Deliverables |
|---|---|---|
| **Member 1** | Data Pipeline, Denoising Autoencoder & Web Frontend | `scripts/download_midog_subset.py`, `scripts/prepare_midog.py`, `scripts/prepare_apcdata.py`, `scripts/make_sample_data.py`, `src/dataset.py`, `src/denoiser.py`, `train_denoiser.py`, `frontend/` |
| **Member 2** | U-Net Detector & Residual CNN Classifier | `src/unet_detector.py`, `src/box_utils.py`, `src/cnn_classifier.py`, `train_detector.py` |
| **Member 3** | FastAPI Backend, Inference Pipeline, Evaluation & Grad-CAM | `backend/main.py`, `src/pipeline.py`, `src/evaluate.py`, `src/gradcam.py` |

---

## Quickstart (Local Laptop Setup)

### 1. Setup Virtual Environment & Dependencies
```bash
# Clone the repository
git clone https://github.com/sssrisha/cell-detection.git
cd cell-detection

# Setup Python virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Generate Sample Data & Run CPU Smoke Tests
Verify that all models and data loaders run cleanly on a laptop CPU before training on full datasets:
```bash
python scripts/make_sample_data.py
python train_denoiser.py --smoke-test
```

### 3. Launch the Web Demo
Start the FastAPI backend and open the web interface in your browser:
```bash
uvicorn backend.main:app --reload --port 8000
```
Open `http://localhost:8000` in your browser. Predictions require the real FastAPI backend and compatible trained checkpoints; the frontend does not generate mock detections.

---

## Full Training & Data Preparation

1. **Download MIDOG++ 40-image subset:**
   ```bash
   python scripts/download_midog_subset.py --limit 40
   ```
2. **Process Datasets into 256x256 Patches:**
   ```bash
   python scripts/prepare_midog.py
   python scripts/prepare_apcdata.py
   ```
3. **Train Denoising Autoencoder:**
   ```bash
   python train_denoiser.py --csv ../data/processed/midog_splits.csv --epochs 30
   ```

---

## Datasets Referenced

* **Mitosis Detection (Histopathology):** [MIDOG++](https://github.com/DeepMicroscopy/MIDOGpp) (multi-domain mitotic figure dataset).
* **Precancerous Cell Detection (Cytology):** [APCData](https://data.mendeley.com/) (Normal NILM vs. Abnormal lesion classes: ASC-US, LSIL, ASC-H, HSIL, SCC).

---

## Backend and Checkpoint Integration

Place trained checkpoints in one of these locations:

* Denoiser: `checkpoints/denoiser.pt` or `results/denoiser.pt`
* U-Net: `results/unet.pt` or `checkpoints/unet.pt`
* CNN classifier: `results/classifier.pt` or `checkpoints/classifier.pt`

The denoiser checkpoint must contain `model_state_dict` or `state_dict`. The U-Net and classifier checkpoints may be raw state dictionaries or dictionaries containing `model_state_dict` or `state_dict`.

API endpoints:

* `GET /api/health`
* `GET /api/models/status`
* `POST /api/predict`

Evaluation:

```powershell
python src/evaluate.py --csv sample_data/splits.csv --task mitosis --split test
python src/evaluate.py --csv sample_data/splits.csv --task pap --split test
python src/evaluate.py --csv sample_data/splits.csv --task all --split test --denoiser-ablation
```

Evaluation metrics are written to `results/evaluation_metrics.json`. Plots are written to `results/`. Evaluation exits with a clear error if trained checkpoints are missing or incompatible.
