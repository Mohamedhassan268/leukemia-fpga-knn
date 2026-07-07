"""
Export the FULL grouped-test set (all 640 samples) to hex for a complete,
bit-exact hardware-equivalence measurement — the 10-sample on-board demo hex is
left untouched.

Reuses the deployed grouped prototypes (artifacts_grouped/proto_rom.hex, 100x64
int16) and the cached grouped features (artifacts_grouped/cache/). Quantization is
identical to the deployed export in notebooks/FPGA_v2.py:
    idx_k     = argsort(mi)[::-1][:64]          # top-64 MI features
    sample_q  = round(Xte_s[:, idx_k] * 1000)   # int16

Prediction reference = exactly what the RTL computes (rtl/knn_classifier.v):
    dist = sum |query - proto|   (L1, int)
    argmin, ties -> LOWEST index (strict '<')
    class = proto_index // 25

Outputs -> artifacts_grouped/full/ :
    proto_rom.hex     (copy of deployed 100x64)
    test_samples.hex  (640 x 64)
    true_labels.hex   (640)
and prints accuracy + 4x4 confusion matrix + per-class recall.
"""
import os, shutil
import numpy as np

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # luke/
CACHE_DIR  = os.path.join(ROOT, "artifacts_grouped", "cache")
GROUPED    = os.path.join(ROOT, "artifacts_grouped")
OUT_DIR    = os.path.join(GROUPED, "full")

K, SCALE, N_PROTO, PER_CLASS, N_CLASSES = 64, 1000, 100, 25, 4
CLASS_NAMES = ["Benign", "early Pre-B", "Pre-B", "Pro-B"]


def read_hex_i16(path, ncols):
    vals = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            v = int(line, 16)
            if v >= 0x8000:
                v -= 0x10000
            vals.append(v)
    arr = np.array(vals, dtype=np.int64)
    assert arr.size % ncols == 0, f"{path}: {arr.size} not divisible by {ncols}"
    return arr.reshape(-1, ncols)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Load cached grouped features + the deployed prototypes
    Xte = np.load(os.path.join(CACHE_DIR, "Xte_s.npy"))
    yte = np.load(os.path.join(CACHE_DIR, "yte.npy")).astype(int)
    mi  = np.load(os.path.join(CACHE_DIR, "mi.npy"))
    protos = read_hex_i16(os.path.join(GROUPED, "proto_rom.hex"), K)   # (100, 64)
    assert protos.shape == (N_PROTO, K), f"proto shape {protos.shape}"

    # 2. Same feature selection + quantization as the deployed export
    idx_k   = np.argsort(mi)[::-1][:K]
    Xte_k   = Xte[:, idx_k]
    queries = np.round(Xte_k * SCALE).astype(np.int16).astype(np.int64)   # (640, 64)
    N = queries.shape[0]
    print(f"Loaded {N} grouped-test queries, {N_PROTO} prototypes, K={K}")
    assert N == 640, f"expected 640 test samples, got {N}"

    # 3. Bit-exact RTL reference: L1 1-NN, lowest-index tie-break, //25 labels
    preds = np.empty(N, dtype=int)
    for q in range(N):
        dist = np.abs(protos - queries[q]).sum(axis=1)   # (100,)
        best = int(np.argmin(dist))                       # lowest index on ties
        preds[q] = best // PER_CLASS

    acc = (preds == yte).mean()
    print(f"\nHardware-faithful accuracy (int16 L1 1-NN, full 640): {acc:.4f} "
          f"({int((preds == yte).sum())}/{N})")

    # 4. Confusion matrix + per-class recall
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for t, p in zip(yte, preds):
        cm[t, p] += 1
    print("\nConfusion matrix (rows=true, cols=pred):")
    print("            " + "".join(f"{n[:9]:>11}" for n in CLASS_NAMES))
    for i, n in enumerate(CLASS_NAMES):
        print(f"{n:>11} " + "".join(f"{cm[i, j]:>11}" for j in range(N_CLASSES))
              + f"   recall={cm[i, i] / cm[i].sum():.4f}")
    assert cm.sum() == N and (cm.sum(axis=1) == np.bincount(yte, minlength=4)).all()

    # 5. Write hex (proto_rom copied from deployed; samples/labels for all 640)
    shutil.copy2(os.path.join(GROUPED, "proto_rom.hex"),
                 os.path.join(OUT_DIR, "proto_rom.hex"))
    with open(os.path.join(OUT_DIR, "test_samples.hex"), "w") as f:
        for q in range(N):
            for j in range(K):
                f.write(f"{int(queries[q, j]) & 0xFFFF:04X}\n")
    with open(os.path.join(OUT_DIR, "true_labels.hex"), "w") as f:
        for t in yte:
            f.write(f"{int(t):01X}\n")
    print(f"\nWrote -> {OUT_DIR}")
    print(f"  proto_rom.hex    ({N_PROTO * K} lines)")
    print(f"  test_samples.hex ({N * K} lines)")
    print(f"  true_labels.hex  ({N} lines)")


if __name__ == "__main__":
    main()
