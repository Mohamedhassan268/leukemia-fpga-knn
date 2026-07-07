# cell9_local.py
# ---------------------------------------------------------------
# LOCAL REPLACEMENT for notebook cell 9 (Fusion extraction).
# Original loads both models simultaneously -> OOM on 4 GB VRAM.
# This version: one model at a time, BATCH=8, explicit free().
# Paste into cell 9, replacing all existing content.
# ---------------------------------------------------------------
import cv2, numpy as np, torch, timm, gc
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
# BATCH and NUM_WORKERS come from local_config (cell 0)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess_rgb(rgb):
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.tensor(np.transpose(x, (2, 0, 1)), dtype=torch.float32)

@torch.no_grad()
def extract_features(df_part, model, batch_size=BATCH):
    model.eval()
    X, y = [], []
    paths, labels = df_part["path"].tolist(), df_part["label"].tolist()
    buf_x, buf_y = [], []

    def flush():
        nonlocal buf_x, buf_y
        if not buf_x:
            return
        f = model(torch.stack(buf_x).to(DEVICE)).cpu().numpy().astype(np.float32)
        X.append(f)
        y.extend(buf_y)
        buf_x, buf_y = [], []

    for p, lab in zip(paths, labels):
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        buf_x.append(preprocess_rgb(rgb))
        buf_y.append(int(lab))
        if len(buf_x) == batch_size:
            flush()
    flush()
    return np.concatenate(X, 0), np.array(y)

def free(*objs):
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()

# ── ResNet-50 → 2048, then PCA → 1024 ──────────────────────────
print("Extracting ResNet-50 features...")
cnn = timm.create_model("resnet50", pretrained=True, num_classes=0).to(DEVICE)
cnn_tr_2048, ytr = extract_features(train_df, cnn)
cnn_te_2048, yte = extract_features(test_df,  cnn)
free(cnn)

pca = PCA(n_components=1024, random_state=42)
cnn_tr_1024 = pca.fit_transform(cnn_tr_2048).astype(np.float32)
cnn_te_1024 = pca.transform(cnn_te_2048).astype(np.float32)
free(cnn_tr_2048, cnn_te_2048)
print(f"  CNN-1024: train {cnn_tr_1024.shape}  test {cnn_te_1024.shape}")

# ── ViT-B/16 → 768 ──────────────────────────────────────────────
print("Extracting ViT-B/16 features...")
vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0).to(DEVICE)
vit_tr_768, _ = extract_features(train_df, vit)
vit_te_768, _ = extract_features(test_df,  vit)
free(vit)
print(f"  ViT-768:  train {vit_tr_768.shape}   test {vit_te_768.shape}")

# ── Fuse 1792 ───────────────────────────────────────────────────
Xtr = np.concatenate([cnn_tr_1024, vit_tr_768], 1)
Xte = np.concatenate([cnn_te_1024, vit_te_768], 1)
free(cnn_tr_1024, cnn_te_1024, vit_tr_768, vit_te_768)
print(f"  Fusion:   train {Xtr.shape}   test {Xte.shape}")

# ── Scale → SVM ─────────────────────────────────────────────────
sc = StandardScaler()
Xtr_s = sc.fit_transform(Xtr)
Xte_s = sc.transform(Xte)

clf = SVC(kernel="rbf", C=10, gamma="scale")
clf.fit(Xtr_s, ytr)
pred = clf.predict(Xte_s)

acc = accuracy_score(yte, pred)
p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
print(f"\n=== Fusion(1792) + Gaussian SVM ===")
print(f"Accuracy: {acc:.4f}  Macro-P: {p:.4f}  Macro-R: {r:.4f}  Macro-F1: {f1:.4f}")
print("CM:", confusion_matrix(yte, pred))

# Optional: save features so you don't re-extract on re-run
import os, joblib
np.save(os.path.join(CACHE_DIR, "Xtr_s.npy"), Xtr_s)
np.save(os.path.join(CACHE_DIR, "Xte_s.npy"), Xte_s)
np.save(os.path.join(CACHE_DIR, "ytr.npy"), ytr)
np.save(os.path.join(CACHE_DIR, "yte.npy"), yte)
joblib.dump(sc, os.path.join(CACHE_DIR, "sc.pkl"))
print(f"\nFeatures cached to {CACHE_DIR} — skip re-extraction on next run.")
