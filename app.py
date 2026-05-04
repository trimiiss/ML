"""
app.py
------
Streamlit demo for Salient Object Detection.

Features
--------
  • Upload any image → get saliency mask + overlay
  • Shows: input | ground-truth (if uploaded) | predicted mask | overlay
  • Displays inference time per image
  • Switch between baseline / improved model
  • Threshold slider for binarisation

Run
---
    streamlit run app.py
"""

import io
import os
import time

import numpy as np
import torch
import streamlit as st
from PIL import Image, ImageFilter
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    CHECKPOINTS_DIR, IMG_SIZE, PRED_THRESHOLD
)
from sod_model import build_model

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SOD Demo — Salient Object Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS  (dark, premium look)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Dark background */
.stApp { background: #0f0f1a; color: #e8e8f0; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1a1a2e 0%, #16213e 100%);
    border-right: 1px solid #2d2d4e;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e1e3f 0%, #2d1b69 100%);
    border: 1px solid #4a3f7a;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 4px 20px rgba(100,80,200,0.15);
}

/* Headers */
h1 { 
    background: linear-gradient(90deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700;
    font-size: 2.2rem !important;
}
h2, h3 { color: #c4b5fd; }

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 28px;
    font-weight: 600;
    font-size: 1rem;
    transition: all 0.2s ease;
    width: 100%;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(124,58,237,0.45);
}

/* Uploader */
.stFileUploader {
    background: #1a1a2e;
    border: 2px dashed #4a3f7a;
    border-radius: 12px;
}

/* Divider */
hr { border-color: #2d2d4e; }

/* Image captions */
.stImage > div > div > p {
    color: #9ca3af;
    font-size: 0.85rem;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Normalisation constants (must match data_loader.py)
# ─────────────────────────────────────────────────────────────────────────────
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(pil_img: Image.Image, size: int) -> torch.Tensor:
    """PIL RGB → normalised [1,3,H,W] tensor."""
    img = pil_img.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)  # [1,3,H,W]
    return tensor


def make_overlay(img_arr: np.ndarray, mask_arr: np.ndarray) -> np.ndarray:
    """Blend saliency mask as red highlight over the RGB image."""
    overlay = img_arr.copy().astype(np.float32)
    alpha   = mask_arr[:, :, np.newaxis] * 0.55
    red     = np.array([255, 60, 60], dtype=np.float32)
    overlay = overlay * (1 - alpha) + red * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Model loader  (cached so it only loads once)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(variant: str):
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(CHECKPOINTS_DIR, f"best_{variant}.pth")

    if not os.path.exists(ckpt_path):
        return None, device, ckpt_path

    model = build_model(variant).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model, device, ckpt_path


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    variant   = st.selectbox("Model Variant", ["baseline", "improved"], index=0)
    img_size  = st.selectbox("Input Resolution", [128, 224], index=1)
    threshold = st.slider("Mask Threshold", 0.1, 0.9, PRED_THRESHOLD, 0.05,
                          help="Pixels above this value are classified as salient")
    post_blur = st.checkbox("Smooth mask (Gaussian blur)", value=False)
    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown(
        "This demo runs a **CNN Salient Object Detection** model trained "
        "from scratch. No pre-trained weights are used.\n\n"
        "Upload any image to see which regions the model considers *salient*."
    )

# ─────────────────────────────────────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────────────────────────────────────
st.title("🔍 Salient Object Detection")
st.markdown(
    "Upload an image and the model will highlight the **most visually "
    "prominent region** — the part that naturally draws human attention."
)
st.markdown("---")

# ── Load model ────────────────────────────────────────────────────────────────
model, device, ckpt_path = load_model(variant)

if model is None:
    st.error(
        f"⚠️ No checkpoint found at `{ckpt_path}`.\n\n"
        "Please train the model first:\n"
        "```\npython train.py --variant baseline\n```"
    )
    st.stop()

# ── Device badge ──────────────────────────────────────────────────────────────
hw = "🟢 GPU" if str(device) != "cpu" else "🟡 CPU"
st.markdown(f"**Running on:** {hw} &nbsp;|&nbsp; **Variant:** `SODNet-{variant}` "
            f"&nbsp;|&nbsp; **Threshold:** `{threshold}`", unsafe_allow_html=True)
st.markdown("")

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Drop an image here (JPG / PNG / BMP)",
    type=["jpg", "jpeg", "png", "bmp"],
    label_visibility="collapsed"
)

if uploaded:
    pil_img = Image.open(uploaded).convert("RGB")
    display_img = pil_img.resize((img_size, img_size), Image.BILINEAR)
    img_arr     = np.array(display_img)

    # ── Inference ─────────────────────────────────────────────────────────────
    with st.spinner("Running inference…"):
        inp    = preprocess(pil_img, img_size).to(device)
        t0     = time.time()
        with torch.no_grad():
            pred = model(inp)
        infer_ms = (time.time() - t0) * 1000

    pred_np = pred.squeeze().cpu().numpy()          # [H,W]

    if post_blur:
        from PIL import ImageFilter
        pm     = Image.fromarray((pred_np * 255).astype(np.uint8))
        pm     = pm.filter(ImageFilter.GaussianBlur(radius=2))
        pred_np = np.array(pm) / 255.0

    mask_bin = (pred_np > threshold).astype(np.float32)
    overlay  = make_overlay(img_arr, pred_np)

    # ── Metrics row ───────────────────────────────────────────────────────────
    salient_pct  = float(mask_bin.mean() * 100)
    mean_sal_val = float(pred_np.mean())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("⏱ Inference",    f"{infer_ms:.1f} ms")
    col2.metric("📐 Resolution",  f"{img_size}×{img_size} px")
    col3.metric("🎯 Salient Area", f"{salient_pct:.1f}%")
    col4.metric("📊 Mean Conf.",  f"{mean_sal_val:.3f}")

    st.markdown("")

    # ── 4-panel display ───────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.image(img_arr, caption="📷 Input Image", use_container_width=True)

    with c2:
        prob_display = (pred_np * 255).astype(np.uint8)
        st.image(prob_display, caption="🌡 Probability Map", use_container_width=True)

    with c3:
        mask_display = (mask_bin * 255).astype(np.uint8)
        st.image(mask_display, caption=f"🎭 Binary Mask (>{threshold})",
                 use_container_width=True)

    with c4:
        st.image(overlay, caption="✨ Overlay", use_container_width=True)

    st.markdown("---")

    # ── Histogram ─────────────────────────────────────────────────────────────
    with st.expander("📈 Prediction Histogram"):
        fig, ax = plt.subplots(figsize=(8, 3), facecolor="#0f0f1a")
        ax.set_facecolor("#1a1a2e")
        ax.hist(pred_np.flatten(), bins=50, color="#7c3aed", alpha=0.8,
                edgecolor="#a78bfa", linewidth=0.5)
        ax.axvline(threshold, color="#f59e0b", linewidth=2,
                   label=f"Threshold = {threshold}")
        ax.set_xlabel("Saliency Score", color="#c4b5fd")
        ax.set_ylabel("Pixel Count",   color="#c4b5fd")
        ax.set_title("Distribution of Predicted Saliency Values", color="#e8e8f0")
        ax.tick_params(colors="#9ca3af")
        ax.legend(facecolor="#1a1a2e", labelcolor="#c4b5fd")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2d2d4e")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # ── Download ──────────────────────────────────────────────────────────────
    st.markdown("#### 💾 Download Results")
    dc1, dc2 = st.columns(2)

    mask_pil = Image.fromarray(mask_display)
    buf_mask = io.BytesIO()
    mask_pil.save(buf_mask, format="PNG")
    dc1.download_button("⬇ Download Mask",    buf_mask.getvalue(),
                        "saliency_mask.png",  "image/png")

    overlay_pil = Image.fromarray(overlay)
    buf_ov  = io.BytesIO()
    overlay_pil.save(buf_ov, format="PNG")
    dc2.download_button("⬇ Download Overlay", buf_ov.getvalue(),
                        "saliency_overlay.png", "image/png")

else:
    # ── Placeholder ───────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style="
            text-align:center;
            padding: 80px 40px;
            border: 2px dashed #4a3f7a;
            border-radius: 16px;
            background: rgba(30,30,63,0.4);
            color: #6b7280;
        ">
            <div style="font-size:4rem">🖼️</div>
            <h3 style="color:#9ca3af; margin-top:16px">No image uploaded yet</h3>
            <p>Use the file uploader above to get started.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
