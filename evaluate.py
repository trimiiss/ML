"""
evaluate.py
-----------
Evaluates a trained SOD model on the test set and generates visualisations.

Metrics computed
----------------
  • IoU (Intersection over Union)
  • Precision, Recall, F1-Score
  • Mean Absolute Error (MAE)

Outputs
-------
  outputs/results/metrics_<variant>.json    – numeric results
  outputs/results/comparison_table.csv      – baseline vs improved
  outputs/visualizations/<variant>_*.png    – per-sample grids

Usage
-----
    python evaluate.py                        # evaluate baseline
    python evaluate.py --variant improved     # evaluate improved
    python evaluate.py --compare              # compare both & print table
"""

import os
import json
import argparse
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

from config import (
    CHECKPOINTS_DIR, RESULTS_DIR, VIZ_DIR,
    IMG_SIZE, BATCH_SIZE, PRED_THRESHOLD,
    MODEL_VARIANT, RANDOM_SEED
)
from data_loader import build_dataloaders
from sod_model import build_model


# ─────────────────────────────────────────────────────────────────────────────
# Denormalise helper  (for display)
# ─────────────────────────────────────────────────────────────────────────────
_MEAN = np.array([0.485, 0.456, 0.406])
_STD  = np.array([0.229, 0.224, 0.225])

def denorm(tensor):
    """[3,H,W] float tensor → [H,W,3] uint8 numpy."""
    img = tensor.cpu().numpy().transpose(1, 2, 0)   # HWC
    img = img * _STD + _MEAN
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img

def mask_to_np(tensor):
    """[1,H,W] float tensor → [H,W] float numpy."""
    return tensor.squeeze(0).cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Per-sample metrics
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics_batch(pred_prob, target, threshold=PRED_THRESHOLD, eps=1e-6):
    """
    pred_prob : [B,1,H,W] float  (sigmoid output)
    target    : [B,1,H,W] float  {0,1}
    Returns dict of mean metric values for the batch.
    """
    pred_bin = (pred_prob > threshold).float()

    B = pred_prob.size(0)
    pred_f  = pred_bin.view(B, -1)
    target_f = target.view(B, -1)

    tp = (pred_f * target_f).sum(dim=1)
    fp = (pred_f * (1 - target_f)).sum(dim=1)
    fn = ((1 - pred_f) * target_f).sum(dim=1)

    precision = (tp / (tp + fp + eps)).mean().item()
    recall    = (tp / (tp + fn + eps)).mean().item()
    f1        = (2 * tp / (2 * tp + fp + fn + eps)).mean().item()

    intersection = (pred_f * target_f).sum(dim=1)
    union        = pred_f.sum(dim=1) + target_f.sum(dim=1) - intersection + eps
    iou          = (intersection / union).mean().item()

    mae = (pred_prob.view(B, -1) - target.view(B, -1)).abs().mean().item()

    return dict(iou=iou, precision=precision, recall=recall, f1=f1, mae=mae)


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation grid  (4 panels per sample)
# ─────────────────────────────────────────────────────────────────────────────
def save_visualisation(img_t, mask_t, pred_t, save_path: str, title: str = ""):
    """
    img_t  : [3,H,W] tensor
    mask_t : [1,H,W] tensor
    pred_t : [1,H,W] tensor
    """
    img      = denorm(img_t)
    gt_mask  = mask_to_np(mask_t)
    pr_mask  = mask_to_np(pred_t)
    overlay  = img.copy().astype(np.float32)
    overlay[..., 0] += (pr_mask * 180)           # red channel highlight
    overlay  = np.clip(overlay, 0, 255).astype(np.uint8)

    fig = plt.figure(figsize=(16, 4))
    fig.suptitle(title, fontsize=13, y=1.01)
    gs  = gridspec.GridSpec(1, 4, wspace=0.05)

    panels = [
        (img,      "Input Image",             "viridis",  False),
        (gt_mask,  "Ground-Truth Mask",       "gray",     True),
        (pr_mask,  "Predicted Mask",          "gray",     True),
        (overlay,  "Overlay (pred + input)",  "viridis",  False),
    ]

    for i, (data, lbl, cmap, use_cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[i])
        ax.imshow(data, cmap=cmap if use_cmap else None)
        ax.set_title(lbl, fontsize=10)
        ax.axis("off")

    plt.savefig(save_path, bbox_inches="tight", dpi=120)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation function
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(variant: str = MODEL_VARIANT, num_viz: int = 8):
    os.makedirs(VIZ_DIR,     exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_ckpt = os.path.join(CHECKPOINTS_DIR, f"best_{variant}.pth")

    print(f"\n{'='*60}")
    print(f"  Evaluating SODNet-{variant.capitalize()}")
    print(f"  Device   : {device}")
    print(f"  Weights  : {best_ckpt}")
    print(f"{'='*60}\n")

    if not os.path.exists(best_ckpt):
        raise FileNotFoundError(
            f"No checkpoint at {best_ckpt}. Train the model first."
        )

    # ── Load model ────────────────────────────────────────────────────────────
    model = build_model(variant).to(device)
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    model.eval()

    # ── Test loader ───────────────────────────────────────────────────────────
    _, _, test_loader = build_dataloaders(
        img_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=RANDOM_SEED
    )

    # ── Accumulate metrics ────────────────────────────────────────────────────
    all_iou, all_prec, all_rec, all_f1, all_mae = [], [], [], [], []
    inference_times = []
    viz_saved = 0

    with torch.no_grad():
        for batch_idx, (imgs, masks) in enumerate(
            tqdm(test_loader, desc="  Evaluating", ncols=80, unit="batch")
        ):
            imgs  = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            t0    = time.time()
            preds = model(imgs)
            t1    = time.time()
            inference_times.append((t1 - t0) / imgs.size(0))   # per image

            m = compute_metrics_batch(preds, masks)
            all_iou.append(m["iou"])
            all_prec.append(m["precision"])
            all_rec.append(m["recall"])
            all_f1.append(m["f1"])
            all_mae.append(m["mae"])

            # ── Save some visualisations ──────────────────────────────────────
            if viz_saved < num_viz:
                for i in range(min(imgs.size(0), num_viz - viz_saved)):
                    iou_val = batch_iou_single(preds[i], masks[i])
                    title   = (f"SODNet-{variant} | "
                               f"IoU={iou_val:.3f} | "
                               f"batch={batch_idx} sample={i}")
                    save_path = os.path.join(
                        VIZ_DIR, f"{variant}_b{batch_idx:03d}_s{i}.png"
                    )
                    save_visualisation(imgs[i], masks[i], preds[i],
                                       save_path, title)
                    viz_saved += 1

    # ── Aggregate ─────────────────────────────────────────────────────────────
    results = {
        "variant":           variant,
        "iou":               float(np.mean(all_iou)),
        "precision":         float(np.mean(all_prec)),
        "recall":            float(np.mean(all_rec)),
        "f1":                float(np.mean(all_f1)),
        "mae":               float(np.mean(all_mae)),
        "mean_infer_ms":     float(np.mean(inference_times) * 1000),
        "num_test_batches":  len(test_loader),
    }

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n  Results for SODNet-{variant.capitalize()}:")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*32}")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:<20} {v:>10.4f}")
    print(f"  {'mean_infer_ms':<20} {results['mean_infer_ms']:>10.2f} ms")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    json_path = os.path.join(RESULTS_DIR, f"metrics_{variant}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Metrics saved → {json_path}")
    print(f"  Visualisations in → {VIZ_DIR}/")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Compare baseline vs improved
# ─────────────────────────────────────────────────────────────────────────────
def compare_variants():
    """Load saved metrics for both variants and print comparison table."""
    import csv

    rows = []
    for v in ("baseline", "improved"):
        path = os.path.join(RESULTS_DIR, f"metrics_{v}.json")
        if not os.path.exists(path):
            print(f"  [warn] No metrics file for '{v}' — run evaluate first.")
            continue
        with open(path) as f:
            rows.append(json.load(f))

    if not rows:
        return

    metrics = ["iou", "precision", "recall", "f1", "mae", "mean_infer_ms"]
    header  = f"{'Metric':<20} " + "  ".join(f"{r['variant']:>12}" for r in rows)
    print(f"\n{'='*60}")
    print("  Baseline  vs  Improved  Comparison")
    print(f"{'='*60}")
    print(f"  {header}")
    print(f"  {'-'*58}")
    for m in metrics:
        vals = "  ".join(f"{r.get(m, 0):>12.4f}" for r in rows)
        print(f"  {m:<20} {vals}")

    # Save CSV
    csv_path = os.path.join(RESULTS_DIR, "comparison_table.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric"] + [r["variant"] for r in rows])
        writer.writeheader()
        for m in metrics:
            writer.writerow({"metric": m, **{r["variant"]: round(r.get(m,0), 5) for r in rows}})
    print(f"\n  Comparison table saved → {csv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Single-sample IoU helper
# ─────────────────────────────────────────────────────────────────────────────
def batch_iou_single(pred, target, threshold=PRED_THRESHOLD, eps=1e-6):
    pred_bin = (pred > threshold).float()
    inter    = (pred_bin * target).sum()
    union    = pred_bin.sum() + target.sum() - inter + eps
    return (inter / union).item()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SOD model")
    parser.add_argument("--variant", type=str, default=MODEL_VARIANT,
                        choices=["baseline", "improved"])
    parser.add_argument("--num_viz", type=int, default=8,
                        help="Number of sample visualisations to save")
    parser.add_argument("--compare", action="store_true",
                        help="Print comparison table for both variants")
    args = parser.parse_args()

    if args.compare:
        compare_variants()
    else:
        evaluate(variant=args.variant, num_viz=args.num_viz)
