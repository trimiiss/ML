"""
download_dataset.py
-------------------
Downloads and extracts the ECSSD salient object detection dataset.

ECSSD contains 1,000 natural images with pixel-accurate saliency masks —
a great choice for a first training run.

After running this script your data folder will look like:
    data/raw/images/   ← 1000 .jpg RGB images
    data/raw/masks/    ← 1000 .png binary masks (same stem as images)

Usage
-----
    python download_dataset.py            # download ECSSD (default)
    python download_dataset.py --dataset duts  # show DUTS instructions
"""

import os
import zipfile
import argparse
import shutil
import urllib.request
from tqdm import tqdm

from config import DATA_RAW_IMG, DATA_RAW_MASK, BASE_DIR


# ─────────────────────────────────────────────────────────────────────────────
# Progress-bar download helper
# ─────────────────────────────────────────────────────────────────────────────
class _DownloadProgress(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def _download(url: str, dest: str):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with _DownloadProgress(unit="B", unit_scale=True, miniters=1,
                           desc=os.path.basename(dest)) as t:
        urllib.request.urlretrieve(url, dest, reporthook=t.update_to)
    print(f"  Downloaded -> {dest}")


# ─────────────────────────────────────────────────────────────────────────────
# ECSSD
# ─────────────────────────────────────────────────────────────────────────────
ECSSD_URLS = {
    "images": "http://www.cse.cuhk.edu.hk/leojia/projects/hsaliency/data/ECSSD/images.zip",
    "masks":  "http://www.cse.cuhk.edu.hk/leojia/projects/hsaliency/data/ECSSD/ground_truth_mask.zip",
}

def download_ecssd():
    tmp = os.path.join(BASE_DIR, "data", "_tmp")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(DATA_RAW_IMG,  exist_ok=True)
    os.makedirs(DATA_RAW_MASK, exist_ok=True)

    print("\n[download] ECSSD  - 1 000 images")
    print("=" * 50)

    for key, url in ECSSD_URLS.items():
        zip_path = os.path.join(tmp, f"ecssd_{key}.zip")

        if not os.path.exists(zip_path):
            print(f"\n  Downloading {key}…")
            try:
                _download(url, zip_path)
            except Exception as e:
                print(f"\n  [warn] Download failed: {e}")
                print("  Please download manually from:")
                print(f"  {url}")
                print(f"  and extract to: {'data/raw/images' if key=='images' else 'data/raw/masks'}/")
                continue
        else:
            print(f"  Already downloaded: {zip_path}")

        print(f"  Extracting {key}…")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)

        # Move files to correct location
        dest = DATA_RAW_IMG if key == "images" else DATA_RAW_MASK
        src_folder_candidates = ["images", "ground_truth_mask", key]
        src_folder = None
        for candidate in src_folder_candidates:
            p = os.path.join(tmp, candidate)
            if os.path.isdir(p):
                src_folder = p
                break

        if src_folder:
            for fn in os.listdir(src_folder):
                shutil.move(os.path.join(src_folder, fn), os.path.join(dest, fn))
            print(f"  Moved files -> {dest}/")
        else:
            print(f"  [warn] Could not locate extracted folder. "
                  f"Check {tmp}/ and move files manually.")

    # Cleanup tmp
    shutil.rmtree(tmp, ignore_errors=True)

    imgs  = len(os.listdir(DATA_RAW_IMG))
    masks = len(os.listdir(DATA_RAW_MASK))
    print(f"\n  Done! Images: {imgs}  |  Masks: {masks}")
    if imgs != masks:
        print(f"  [warn] Counts differ — check that filenames match!")


# ─────────────────────────────────────────────────────────────────────────────
# DUTS instructions (too large to auto-download reliably)
# ─────────────────────────────────────────────────────────────────────────────
def duts_instructions():
    print("""
DUTS Dataset — Manual Download Instructions
============================================
1. Go to  http://saliencydetection.net/duts/
2. Download:
     DUTS-TR.zip  (training set, ~10 553 images)
     DUTS-TE.zip  (test set,     ~5  019 images)

3. Extract and arrange as follows:
     data/raw/images/   ← copy all .jpg from DUTS-TR-Image/ + DUTS-TE-Image/
     data/raw/masks/    ← copy all .png from DUTS-TR-Mask/  + DUTS-TE-Mask/

4. Verify that each image stem has a matching mask stem, e.g.:
     images/sun_aabn.jpg  ↔  masks/sun_aabn.png

5. Then run:
     python train.py
""")


# ─────────────────────────────────────────────────────────────────────────────
# MSRA10K instructions
# ─────────────────────────────────────────────────────────────────────────────
def msra_instructions():
    print("""
MSRA10K Dataset — Manual Download Instructions
===============================================
1. Go to  https://mmcheng.net/msra10k/
2. Download the dataset zip (~1 GB).
3. Extract and arrange:
     data/raw/images/   ← all .jpg images
     data/raw/masks/    ← all .png masks (same filename stems)
4. Then run:
     python train.py
""")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download SOD dataset")
    parser.add_argument("--dataset", type=str, default="ecssd",
                        choices=["ecssd", "duts", "msra10k"],
                        help="Dataset to download / get instructions for")
    args = parser.parse_args()

    if args.dataset == "ecssd":
        download_ecssd()
    elif args.dataset == "duts":
        duts_instructions()
    elif args.dataset == "msra10k":
        msra_instructions()
