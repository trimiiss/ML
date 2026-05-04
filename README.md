# Salient Object Detection (SOD) — End-to-End Deep Learning Project

A fully self-contained CNN-based Salient Object Detection system built from scratch using **PyTorch** — no pre-trained weights.

---

## 📁 Project Structure

```
SOD-Project/
├── data/
│   ├── raw/
│   │   ├── images/          ← RGB images (.jpg/.png)
│   │   └── masks/           ← Binary saliency masks (.png)
│   └── processed/
├── checkpoints/             ← Saved model weights
├── outputs/
│   ├── visualizations/      ← Per-sample prediction grids
│   └── results/             ← Metrics JSON + CSV logs
├── config.py                ← All hyperparameters in one place
├── data_loader.py           ← Dataset, augmentation, split logic
├── sod_model.py             ← CNN encoder-decoder architectures
├── train.py                 ← Training loop with early stopping
├── evaluate.py              ← Metrics + visualisation generation
├── app.py                   ← Streamlit demo
├── download_dataset.py      ← Dataset download helper
└── requirements.txt
```

---

## ⚙️ Setup

```bash
# 1. Create & activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 📦 Dataset

### Option A — Auto-download ECSSD (1 000 images, ~300 MB)
```bash
python download_dataset.py --dataset ecssd
```

### Option B — DUTS (10 553 images, standard benchmark)
```bash
python download_dataset.py --dataset duts    # prints instructions
```

Place images in `data/raw/images/` and masks in `data/raw/masks/`.  
Image and mask files **must share the same filename stem**:  
`images/sun_001.jpg` ↔ `masks/sun_001.png`

---

## 🏋️ Training

```bash
# Train baseline model (plain encoder-decoder)
python train.py --variant baseline

# Train improved model (BatchNorm + Dropout + skip connections)
python train.py --variant improved

# Resume from last checkpoint  [BONUS]
python train.py --variant baseline --resume
```

Training logs are saved to `outputs/results/training_log_<variant>.csv`.

---

## 📊 Evaluation

```bash
# Evaluate on test set + generate visualisations
python evaluate.py --variant baseline
python evaluate.py --variant improved

# Compare both variants side-by-side
python evaluate.py --compare
```

Results saved to `outputs/results/metrics_<variant>.json`.

---

## 🖥 Demo

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

Upload any image and get:
- Saliency probability map
- Binary mask
- Overlay visualization
- Inference time

---

## 🏗 Model Architecture

### Baseline — `SODNetBaseline`
```
Input [B, 3, 224, 224]
  ↓ Encoder: 4 × (Conv2D → ReLU → MaxPool)   [3→64→128→256→512]
  ↓ Bottleneck: 512→1024→512
  ↓ Decoder: 4 × ConvTranspose2D              [512→256→128→64→32]
  ↓ Output: Conv2D(32→1) + Sigmoid
Output [B, 1, 224, 224]
```

### Improved — `SODNetImproved`
All of the above, plus:
- **BatchNorm** after every Conv layer (faster convergence)
- **Dropout** (p=0.3) in the bottleneck (regularisation)
- **Skip connections** from encoder to decoder (U-Net style, fine detail recovery)

---

## 📉 Loss Function

```
Loss = BCE(pred, target) + 0.5 × (1 − IoU(pred, target))
```

---

## 📈 Metrics

| Metric | Description |
|--------|-------------|
| **IoU** | Intersection over Union |
| **Precision** | TP / (TP + FP) |
| **Recall** | TP / (TP + FN) |
| **F1** | 2 × Precision × Recall / (Precision + Recall) |
| **MAE** | Mean Absolute Error on raw probability map |

---

## 🔬 Experiments

| Configuration | IoU | F1 | Notes |
|---------------|-----|----|-------|
| Baseline | — | — | Plain encoder-decoder |
| Improved | — | — | BatchNorm + Dropout + Skip |

*(Fill in after training)*

---

## 📋 Config Reference

All key settings live in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `IMG_SIZE` | 224 | Input resolution |
| `BATCH_SIZE` | 8 | Training batch size |
| `NUM_EPOCHS` | 25 | Max training epochs |
| `LEARNING_RATE` | 1e-3 | Adam LR |
| `EARLY_STOP_PAT` | 5 | Early stopping patience |
| `IOU_LOSS_WEIGHT` | 0.5 | Weight of IoU term in loss |
| `PRED_THRESHOLD` | 0.5 | Binarisation threshold |
| `MODEL_VARIANT` | baseline | Default model to train |

---

## 🏆 Team

Cohort V — Project #3
