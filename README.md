# NAQVI RetinaAI — Diabetic Retinopathy Classification

A deep learning medical imaging pipeline and interactive **Streamlit** application for automated **Diabetic Retinopathy (DR)** grading from retinal fundus images (both 5-class severity grading and binary DR screening).

**Author:** BENSTONE101 (SYED ALI RAZA NAQVI)

---

## Highlights

- **Improved ResNet50 Grading Pipeline (`src/models/train_improved_resnet50.py`)**: Fundus-specific image preprocessing (`src/data/fundus_preprocessing.py`), fine-tuning, 4x Test-Time Augmentation (TTA), and post-hoc validation probability calibration.
- **Evaluation Results (`reports/improved_resnet50_results.json`)**:
  - Baseline accuracy: **77.45%** (Macro F1: `61.19%`)
  - Improved ResNet50 (Single View): **82.18%** (`QWK: 0.8945`)
  - **Improved ResNet50 + 4x TTA + Calibration**: **83.64%** (`QWK: 0.9098`, Macro F1: `68.28%`)
- **Binary DR Screening Module (`src/binary_classification/`, `app/binary_app.py`)**: Dedicated healthy vs. DR screening model and UI.
- **Interactive Web App (`app/app.py`)**: Upload retinal fundus images for real-time severity prediction, confidence breakdown, and diagnostic visualization.

## Quick Start

> **Note:** Trained `.keras` model weights (~740 MB) and raw retinal image datasets are excluded from this repository. Train the models using `src/models/train_improved_resnet50.py` (or place your `.keras` files under `models/`) before launching the app.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app/app.py --server.port 8503
```

## Project Structure

- `app/` — Streamlit web apps (`app.py` 5-class grading, `binary_app.py` binary screening)
- `src/data/` — Retinal fundus preprocessing and dataset loaders
- `src/models/` — ResNet50 training, fine-tuning, and inference scripts
- `src/evaluation/` — Metrics, QWK, and calibrated TTA evaluation scripts
- `src/binary_classification/` — End-to-end binary screening pipeline
- `figures/` & `reports/` — Confusion matrices and evaluation summaries
- `tests/` — Pipeline unit tests

> **Medical Disclaimer:** This software is intended for academic research and educational purposes only and is not a certified medical diagnostic device.

## License

MIT License — see [LICENSE](LICENSE).
