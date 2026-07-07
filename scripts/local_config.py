# local_config.py
# ---------------------------------------------------------------
# Paste this as the FIRST cell when running FPGA.ipynb locally.
# It replaces:
#   - cells 0-1 (Google Drive mount + DATA_ROOT)
#   - all /content/ save paths
#   - BATCH size (4 GB VRAM safe)
#   - num_workers (Windows Jupyter fix)
# ---------------------------------------------------------------
import os

# ── EDIT THIS: point to where you unzipped the dataset ──────────
# Expected structure:
#   <DATA_ROOT>/
#       Benign/
#       [Malignant] early Pre-B/
#       [Malignant] Pre-B/
#       [Malignant] Pro-B/
DATA_ROOT = r"PROJECT_ROOT\DATATSET"

# ── Artifact output (proto_rom.hex, model checkpoints, etc.) ────
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

# ── GPU batch size: 32 was fine on Colab A100/T4, but GTX 1050  ─
# ── has 4 GB VRAM. 8 is safe; 16 may work for extraction-only.  ─
BATCH = 8

# ── Windows Jupyter: num_workers > 0 hangs without __main__ guard ─
NUM_WORKERS = 0

# ── Model checkpoint paths (replace /content/*.pt) ──────────────
best_vit_path = os.path.join(ARTIFACTS_DIR, "vit_allpbs_best.pt")
best_cnn_path = os.path.join(ARTIFACTS_DIR, "cnn1024_allpbs_best.pt")

# ── Feature cache (replace /content/drive/.../cache) ────────────
CACHE_DIR = os.path.join(ARTIFACTS_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

print(f"DATA_ROOT    : {DATA_ROOT}  (exists: {os.path.isdir(DATA_ROOT)})")
print(f"ARTIFACTS_DIR: {ARTIFACTS_DIR}")
print(f"CACHE_DIR    : {CACHE_DIR}")
print(f"BATCH        : {BATCH}")
print(f"NUM_WORKERS  : {NUM_WORKERS}")
