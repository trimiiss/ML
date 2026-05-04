"""
train.py
--------
Full training loop with:
  • Forward + backward pass
  • BCE + 0.5*(1-IoU) combined loss
  • Per-epoch validation
  • Early stopping
  • Best-model saving
  • [BONUS] Checkpoint save & resume  (saves epoch, model, optimizer state)
  • Console logging + CSV log file

Usage
-----
    python train.py                          # uses config.py defaults
    python train.py --variant improved       # train the improved model
    python train.py --resume                 # resume from last checkpoint
"""

import os
import csv
import time
import argparse

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from config import (
    CHECKPOINTS_DIR, RESULTS_DIR, IMG_SIZE,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE,
    EARLY_STOP_PAT, IOU_LOSS_WEIGHT,
    MODEL_VARIANT, SAVE_EVERY_N_EPOCHS, RANDOM_SEED
)
from data_loader import build_dataloaders
from sod_model import build_model


# ─────────────────────────────────────────────────────────────────────────────
# Loss function
# ─────────────────────────────────────────────────────────────────────────────
def iou_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable soft-IoU loss  =  1 − IoU."""
    pred   = pred.view(pred.size(0), -1)
    target = target.view(target.size(0), -1)

    intersection = (pred * target).sum(dim=1)
    union        = pred.sum(dim=1) + target.sum(dim=1) - intersection + eps

    iou = intersection / union
    return 1.0 - iou.mean()


def combined_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE  +  IOU_LOSS_WEIGHT × (1 − IoU)"""
    bce = nn.functional.binary_cross_entropy(pred, target)
    iou = iou_loss(pred, target)
    return bce + IOU_LOSS_WEIGHT * iou


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers (non-differentiable, for logging only)
# ─────────────────────────────────────────────────────────────────────────────
def batch_iou(pred: torch.Tensor, target: torch.Tensor,
              threshold: float = 0.5, eps: float = 1e-6) -> float:
    pred_bin = (pred > threshold).float()
    inter    = (pred_bin * target).sum()
    union    = pred_bin.sum() + target.sum() - inter + eps
    return (inter / union).item()


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers  (BONUS)
# ─────────────────────────────────────────────────────────────────────────────
def save_checkpoint(state: dict, path: str):
    torch.save(state, path)
    print(f"  [checkpoint] Saved → {path}")


def load_checkpoint(path: str, model: nn.Module, optimizer: torch.optim.Optimizer):
    ckpt      = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optim_state"])
    epoch     = ckpt["epoch"]
    best_val  = ckpt.get("best_val_loss", float("inf"))
    history   = ckpt.get("history", [])
    print(f"  [checkpoint] Resumed from epoch {epoch}  (best_val={best_val:.4f})")
    return epoch, best_val, history


# ─────────────────────────────────────────────────────────────────────────────
# One epoch
# ─────────────────────────────────────────────────────────────────────────────
def run_epoch(model, loader, optimizer, device, train: bool):
    model.train() if train else model.eval()

    total_loss = 0.0
    total_iou  = 0.0
    n_batches  = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        bar = tqdm(loader, desc="  train" if train else "  val  ", leave=False,
                   ncols=80, unit="batch")
        for imgs, masks in bar:
            imgs  = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            preds = model(imgs)
            loss  = combined_loss(preds, masks)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            iou = batch_iou(preds.detach(), masks)
            total_loss += loss.item()
            total_iou  += iou
            n_batches  += 1
            bar.set_postfix(loss=f"{loss.item():.4f}", iou=f"{iou:.4f}")

    return total_loss / n_batches, total_iou / n_batches


# ─────────────────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────────────────
def train(variant: str = MODEL_VARIANT, resume: bool = False):
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR,     exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  SOD Training — variant: {variant.upper()}")
    print(f"  Device  : {device}")
    print(f"  Img size: {IMG_SIZE}×{IMG_SIZE}   Batch: {BATCH_SIZE}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, _ = build_dataloaders(
        img_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=RANDOM_SEED
    )

    # ── Model & optimiser ─────────────────────────────────────────────────────
    model     = build_model(variant).to(device)
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=3, verbose=True)

    # ── Resume (BONUS) ────────────────────────────────────────────────────────
    start_epoch  = 0
    best_val     = float("inf")
    history      = []
    patience_ctr = 0

    last_ckpt = os.path.join(CHECKPOINTS_DIR, f"last_{variant}.pth")
    best_ckpt = os.path.join(CHECKPOINTS_DIR, f"best_{variant}.pth")

    if resume and os.path.exists(last_ckpt):
        start_epoch, best_val, history = load_checkpoint(
            last_ckpt, model, optimizer
        )
    else:
        print(f"  [train] Starting fresh from epoch 1\n")

    # ── CSV log ───────────────────────────────────────────────────────────────
    log_path = os.path.join(RESULTS_DIR, f"training_log_{variant}.csv")
    write_header = not (resume and os.path.exists(log_path))
    log_file  = open(log_path, "a", newline="")
    log_writer = csv.DictWriter(
        log_file,
        fieldnames=["epoch", "train_loss", "train_iou",
                    "val_loss", "val_iou", "lr", "epoch_time_s"]
    )
    if write_header:
        log_writer.writeheader()

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch + 1, NUM_EPOCHS + 1):
        t0 = time.time()
        print(f"Epoch [{epoch:>3}/{NUM_EPOCHS}]")

        train_loss, train_iou = run_epoch(model, train_loader, optimizer, device, train=True)
        val_loss,   val_iou   = run_epoch(model, val_loader,   optimizer, device, train=False)

        epoch_time = time.time() - t0
        lr_now     = optimizer.param_groups[0]["lr"]

        print(f"  Loss  → train: {train_loss:.4f}  val: {val_loss:.4f}")
        print(f"  IoU   → train: {train_iou:.4f}  val: {val_iou:.4f}")
        print(f"  LR: {lr_now:.2e}   time: {epoch_time:.1f}s")

        scheduler.step(val_loss)

        # ── Log ───────────────────────────────────────────────────────────────
        row = dict(epoch=epoch, train_loss=round(train_loss, 5),
                   train_iou=round(train_iou, 5), val_loss=round(val_loss, 5),
                   val_iou=round(val_iou, 5), lr=lr_now,
                   epoch_time_s=round(epoch_time, 1))
        log_writer.writerow(row)
        log_file.flush()
        history.append(row)

        # ── Best model ────────────────────────────────────────────────────────
        if val_loss < best_val:
            best_val     = val_loss
            patience_ctr = 0
            torch.save(model.state_dict(), best_ckpt)
            print(f"  ★  New best model saved (val_loss={best_val:.4f})")
        else:
            patience_ctr += 1
            print(f"  No improvement ({patience_ctr}/{EARLY_STOP_PAT})")

        # ── Checkpoint every N epochs  (BONUS) ────────────────────────────────
        if epoch % SAVE_EVERY_N_EPOCHS == 0:
            save_checkpoint(
                {
                    "epoch":         epoch,
                    "model_state":   model.state_dict(),
                    "optim_state":   optimizer.state_dict(),
                    "best_val_loss": best_val,
                    "history":       history,
                },
                last_ckpt
            )

        # ── Early stopping ────────────────────────────────────────────────────
        if patience_ctr >= EARLY_STOP_PAT:
            print(f"\n  [early stop] No improvement for {EARLY_STOP_PAT} epochs. "
                  f"Stopping at epoch {epoch}.")
            break

        print()

    log_file.close()
    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best val loss : {best_val:.4f}")
    print(f"  Best weights  : {best_ckpt}")
    print(f"  Log file      : {log_path}")
    print(f"{'='*60}\n")
    return best_ckpt


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SOD model")
    parser.add_argument("--variant", type=str, default=MODEL_VARIANT,
                        choices=["baseline", "improved"],
                        help="Model variant to train")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    args = parser.parse_args()

    train(variant=args.variant, resume=args.resume)
