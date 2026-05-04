"""
config.py
---------
Central configuration for the SOD project.
Modify values here to switch between experiments.
"""

import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_IMG    = os.path.join(BASE_DIR, "data", "raw", "images")
DATA_RAW_MASK   = os.path.join(BASE_DIR, "data", "raw", "masks")
DATA_PROCESSED  = os.path.join(BASE_DIR, "data", "processed")
CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
VIZ_DIR         = os.path.join(BASE_DIR, "outputs", "visualizations")
RESULTS_DIR     = os.path.join(BASE_DIR, "outputs", "results")

# ── Image Settings ────────────────────────────────────────────────────────────
IMG_SIZE   = 224          # 224x224 pixels
CHANNELS   = 3            # RGB input

# ── Dataset Split ─────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE      = 8
NUM_EPOCHS      = 25
LEARNING_RATE   = 1e-3
EARLY_STOP_PAT  = 5       # patience epochs for early stopping
IOU_LOSS_WEIGHT = 0.5     # loss = BCE + weight*(1-IoU)
NUM_WORKERS     = 0       # set >0 only on Linux/Mac

# ── Model ─────────────────────────────────────────────────────────────────────
# "baseline"  → plain encoder-decoder
# "improved"  → encoder-decoder + BatchNorm + Dropout + skip connections
MODEL_VARIANT = "baseline"

# ── Checkpoint (bonus: save & resume) ─────────────────────────────────────────
SAVE_EVERY_N_EPOCHS = 1   # save checkpoint every N epochs

# ── Evaluation threshold ──────────────────────────────────────────────────────
PRED_THRESHOLD = 0.5      # binarise predicted mask at this value
