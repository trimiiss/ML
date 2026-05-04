"""
sod_model.py
------------
Two CNN encoder-decoder architectures for Salient Object Detection:

  • SODNetBaseline  – plain Conv + MaxPool encoder / ConvTranspose decoder
  • SODNetImproved  – adds BatchNorm, Dropout, and skip connections (U-Net style)

Both take  [B, 3, H, W]  and output  [B, 1, H, W]  (sigmoid probability mask).
No pre-trained weights are used anywhere.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Shared building blocks
# ─────────────────────────────────────────────────────────────────────────────
class ConvBnRelu(nn.Module):
    """Conv2d → (optional BatchNorm) → ReLU"""

    def __init__(self, in_ch, out_ch, kernel=3, pad=1, bn=False):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel, padding=pad, bias=not bn)]
        if bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UpConvRelu(nn.Module):
    """ConvTranspose2d → (optional BatchNorm) → ReLU"""

    def __init__(self, in_ch, out_ch, kernel=2, stride=2, bn=False):
        super().__init__()
        layers = [nn.ConvTranspose2d(in_ch, out_ch, kernel, stride=stride,
                                     bias=not bn)]
        if bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ─────────────────────────────────────────────────────────────────────────────
# Baseline model  (plain encoder-decoder)
# ─────────────────────────────────────────────────────────────────────────────
class SODNetBaseline(nn.Module):
    """
    Encoder: 4 × (Conv → ReLU → MaxPool)
    Decoder: 4 × (ConvTranspose → ReLU)
    Output : 1-channel Sigmoid mask

    Input  : [B, 3, 224, 224]
    Output : [B, 1, 224, 224]
    """

    def __init__(self):
        super().__init__()

        # ── Encoder ───────────────────────────────────────────────────────────
        self.enc1 = nn.Sequential(
            ConvBnRelu(3,   64),
            ConvBnRelu(64,  64),
        )
        self.pool1 = nn.MaxPool2d(2, 2)          # → 112×112

        self.enc2 = nn.Sequential(
            ConvBnRelu(64,  128),
            ConvBnRelu(128, 128),
        )
        self.pool2 = nn.MaxPool2d(2, 2)          # → 56×56

        self.enc3 = nn.Sequential(
            ConvBnRelu(128, 256),
            ConvBnRelu(256, 256),
        )
        self.pool3 = nn.MaxPool2d(2, 2)          # → 28×28

        self.enc4 = nn.Sequential(
            ConvBnRelu(256, 512),
            ConvBnRelu(512, 512),
        )
        self.pool4 = nn.MaxPool2d(2, 2)          # → 14×14

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            ConvBnRelu(512, 1024),
            ConvBnRelu(1024, 512),
        )

        # ── Decoder ───────────────────────────────────────────────────────────
        self.up4  = UpConvRelu(512, 256)         # → 28×28
        self.dec4 = ConvBnRelu(256, 256)

        self.up3  = UpConvRelu(256, 128)         # → 56×56
        self.dec3 = ConvBnRelu(128, 128)

        self.up2  = UpConvRelu(128, 64)          # → 112×112
        self.dec2 = ConvBnRelu(64,  64)

        self.up1  = UpConvRelu(64,  32)          # → 224×224
        self.dec1 = ConvBnRelu(32,  32)

        # ── Output ────────────────────────────────────────────────────────────
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        # Bottleneck
        b  = self.bottleneck(self.pool4(e4))

        # Decoder
        d4 = self.dec4(self.up4(b))
        d3 = self.dec3(self.up3(d4))
        d2 = self.dec2(self.up2(d3))
        d1 = self.dec1(self.up1(d2))

        return torch.sigmoid(self.out_conv(d1))


# ─────────────────────────────────────────────────────────────────────────────
# Improved model  (BatchNorm + Dropout + skip connections)
# ─────────────────────────────────────────────────────────────────────────────
class SODNetImproved(nn.Module):
    """
    Improvements over baseline:
      1. BatchNorm after every Conv (faster convergence, better generalisation).
      2. Dropout in bottleneck (regularisation).
      3. Skip connections from encoder to decoder (U-Net style), recovering
         fine spatial details lost during pooling.

    Input  : [B, 3, 224, 224]
    Output : [B, 1, 224, 224]
    """

    def __init__(self, dropout_p: float = 0.3):
        super().__init__()

        # ── Encoder (with BatchNorm) ───────────────────────────────────────────
        self.enc1 = nn.Sequential(
            ConvBnRelu(3,   64,  bn=True),
            ConvBnRelu(64,  64,  bn=True),
        )
        self.pool1 = nn.MaxPool2d(2, 2)

        self.enc2 = nn.Sequential(
            ConvBnRelu(64,  128, bn=True),
            ConvBnRelu(128, 128, bn=True),
        )
        self.pool2 = nn.MaxPool2d(2, 2)

        self.enc3 = nn.Sequential(
            ConvBnRelu(128, 256, bn=True),
            ConvBnRelu(256, 256, bn=True),
        )
        self.pool3 = nn.MaxPool2d(2, 2)

        self.enc4 = nn.Sequential(
            ConvBnRelu(256, 512, bn=True),
            ConvBnRelu(512, 512, bn=True),
        )
        self.pool4 = nn.MaxPool2d(2, 2)

        # ── Bottleneck + Dropout ──────────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            ConvBnRelu(512, 1024, bn=True),
            nn.Dropout2d(p=dropout_p),
            ConvBnRelu(1024, 512, bn=True),
        )

        # ── Decoder (skip connections → channels doubled at concat) ───────────
        # Skip from enc4 (512) + up4 output (256) → 256+512=768 → 256
        self.up4  = UpConvRelu(512, 256, bn=True)
        self.dec4 = nn.Sequential(
            ConvBnRelu(256 + 512, 256, bn=True),
            ConvBnRelu(256,       256, bn=True),
        )

        self.up3  = UpConvRelu(256, 128, bn=True)
        self.dec3 = nn.Sequential(
            ConvBnRelu(128 + 256, 128, bn=True),
            ConvBnRelu(128,       128, bn=True),
        )

        self.up2  = UpConvRelu(128, 64, bn=True)
        self.dec2 = nn.Sequential(
            ConvBnRelu(64 + 128, 64, bn=True),
            ConvBnRelu(64,       64, bn=True),
        )

        self.up1  = UpConvRelu(64, 32, bn=True)
        self.dec1 = nn.Sequential(
            ConvBnRelu(32 + 64, 32, bn=True),
            ConvBnRelu(32,      32, bn=True),
        )

        # ── Output ────────────────────────────────────────────────────────────
        self.out_conv = nn.Conv2d(32, 1, kernel_size=1)

    def _pad_to_match(self, src, target):
        """Pad src spatially to match target if they differ by 1 pixel."""
        dh = target.size(2) - src.size(2)
        dw = target.size(3) - src.size(3)
        if dh != 0 or dw != 0:
            src = F.pad(src, [0, dw, 0, dh])
        return src

    def forward(self, x):
        # ── Encoder ───────────────────────────────────────────────────────────
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        # ── Bottleneck ────────────────────────────────────────────────────────
        b  = self.bottleneck(self.pool4(e4))

        # ── Decoder with skip connections ─────────────────────────────────────
        u4 = self.up4(b)
        u4 = self._pad_to_match(u4, e4)
        d4 = self.dec4(torch.cat([u4, e4], dim=1))

        u3 = self.up3(d4)
        u3 = self._pad_to_match(u3, e3)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))

        u2 = self.up2(d3)
        u2 = self._pad_to_match(u2, e2)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = self.up1(d2)
        u1 = self._pad_to_match(u1, e1)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        return torch.sigmoid(self.out_conv(d1))


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────
def build_model(variant: str = "baseline") -> nn.Module:
    """
    Parameters
    ----------
    variant : "baseline" | "improved"

    Returns
    -------
    nn.Module
    """
    variant = variant.lower()
    if variant == "baseline":
        model = SODNetBaseline()
    elif variant == "improved":
        model = SODNetImproved()
    else:
        raise ValueError(f"Unknown variant '{variant}'. Use 'baseline' or 'improved'.")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[sod_model] Built SODNet-{variant.capitalize()} "
          f"| trainable params: {total_params:,}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for v in ("baseline", "improved"):
        m   = build_model(v)
        x   = torch.randn(2, 3, 224, 224)
        out = m(x)
        assert out.shape == (2, 1, 224, 224), f"Shape mismatch: {out.shape}"
        assert out.min() >= 0.0 and out.max() <= 1.0, "Sigmoid range violated"
        print(f"  output shape  : {out.shape}")
        print(f"  output range  : [{out.min():.4f}, {out.max():.4f}]")
    print("sod_model.py — OK ✓")
