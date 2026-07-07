#!/usr/bin/env python
# coding: utf-8

# # FPGA pipeline — v2 (Colab, GROUPED split)
# 
# Honest **patient/slide-level** evaluation for **C1 / T1**.
# Differs from the PC notebook only in: Colab config (cell 0) and the
# **grouped split** (cell 5). Batch size unchanged.
# 
# **Run order for C1/T1:** 0 → 1 → (2) → 5 → 9 → 16 → 24.
# Skip cell 7 (CLAHE ablation) and 11–15 (fine-tuning) unless needed.
# 

# In[7]:


# LOCAL configuration -- GROUPED (slide-level) run [v2]
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

DATA_ROOT     = r"PROJECT_ROOT/DATATSET"
ARTIFACTS_DIR = os.path.join(os.getcwd(), "artifacts_grouped")
CACHE_DIR     = os.path.join(ARTIFACTS_DIR, "cache")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR,     exist_ok=wwwTrue)

BATCH         = 8
NUM_WORKERS   = 0
SEED          = 42

best_vit_path = os.path.join(ARTIFACTS_DIR, "vit_allpbs_best.pt")
best_cnn_path = os.path.join(ARTIFACTS_DIR, "cnn1024_allpbs_best.pt")
SAVE_DIR      = ARTIFACTS_DIR

print(f"DATA_ROOT : {DATA_ROOT}  (exists: {os.path.isdir(DATA_ROOT)})")
print(f"ARTIFACTS : {ARTIFACTS_DIR}")
print(f"CACHE     : {CACHE_DIR}")
print(f"BATCH={BATCH}  NUM_WORKERS={NUM_WORKERS}")


# In[11]:


import os
import pandas as pd

IMG_EXTS = (".jpg",".jpeg",".png",".bmp",".tif",".tiff")

label_map = {
    "Benign": 0,
    "[Malignant] early Pre-B": 1,
    "[Malignant] Pre-B": 2,
    "[Malignant] Pro-B": 3
}

rows = []
for folder_name, cls_id in label_map.items():
    folder_path = os.path.join(DATA_ROOT, folder_name)
    files = os.listdir(folder_path)
    imgs = [f for f in files if f.lower().endswith(IMG_EXTS)]

    print(folder_name, ":", len(imgs))
    for f in imgs:
        rows.append({
            "path": os.path.join(folder_path, f),
            "label": cls_id,
            "class": folder_name
        })

df = pd.DataFrame(rows)
print("\nTotal:", len(df))
print(df["class"].value_counts())


# In[12]:


import hashlib
import cv2
import numpy as np

def img_md5(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, (128,128), interpolation=cv2.INTER_AREA)
    return hashlib.md5(img.tobytes()).hexdigest()

df["hash"] = df["path"].apply(img_md5)
df = df[df["hash"].notna()].copy()

print("Before dedup:", len(df))
df = df.drop_duplicates(subset=["hash"]).reset_index(drop=True)
print("After  dedup:", len(df))
print(df["class"].value_counts())


# In[ ]:





# In[ ]:





# In[13]:


# ============================================================
# GROUPED slide-level split  [C1 / T1]  -- replaces image-level split
# Benign / early Pre-B : "Sap_NNN (field)" -> stem = one slide, many crops
# Pre-B / Pro-B        : "Snap_NNN" (+ "- Copy") -> ~unique images + exact dup
# "Snap_NNN" repeats across classes -> group key MUST include the label.
# Key = (class, stem): keeps a slide's crops AND an image+its "- Copy" together.
# ============================================================
import re, os
from sklearn.model_selection import StratifiedGroupKFold

def slide_stem(path):
    fn = os.path.basename(path)
    m = re.match(r'(.*?)\s*\(', fn)
    if m:
        return m.group(1).strip()
    stem = os.path.splitext(fn)[0]
    stem = re.sub(r'\s*-\s*Copy\s*$', '', stem).strip()
    return stem

df["stem"]  = df["path"].map(slide_stem)
df["group"] = df["label"].astype(str) + "::" + df["stem"]

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf.split(df, df["label"], groups=df["group"]))
train_df = df.iloc[train_idx].reset_index(drop=True)
test_df  = df.iloc[test_idx].reset_index(drop=True)

# leakage assertion: no slide may appear on both sides
overlap = set(train_df["group"]) & set(test_df["group"])
assert not overlap, f"LEAKAGE: {len(overlap)} groups in both splits"

print(f"Train: {len(train_df)}  Test: {len(test_df)}  (~{len(test_df)/len(df):.0%} test)")
print("train groups:", train_df["group"].nunique(), " test groups:", test_df["group"].nunique())
print("Train dist:")
print(train_df["class"].value_counts())
print("Test dist:")
print(test_df["class"].value_counts())


# In[14]:


import cv2

def bad_count(df_part, n=200):
    sample = df_part.sample(min(n, len(df_part)), random_state=42)
    bad = sum(cv2.imread(p) is None for p in sample["path"])
    print(f"Bad images in sample: {bad}/{len(sample)}")

bad_count(train_df)
bad_count(test_df)


# In[15]:


import cv2, numpy as np, torch, timm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224

# ===== CLAHE on Intensity (HSI) =====
def rgb_to_hsi(img_rgb):
    img = img_rgb.astype(np.float32) / 255.0
    R, G, B = img[...,0], img[...,1], img[...,2]
    I = (R + G + B) / 3.0
    min_rgb = np.minimum(np.minimum(R, G), B)
    S = 1.0 - (3.0 / (R + G + B + 1e-6)) * min_rgb
    S = np.clip(S, 0, 1)
    num = 0.5 * ((R - G) + (R - B))
    den = np.sqrt((R - G)**2 + (R - B)*(G - B)) + 1e-6
    theta = np.arccos(np.clip(num / den, -1, 1))
    H = np.where(B <= G, theta, 2*np.pi - theta)
    H = (H / (2*np.pi)).astype(np.float32)
    return H.astype(np.float32), S.astype(np.float32), I.astype(np.float32)

def hsi_to_rgb(H, S, I):
    H = H * 2*np.pi
    R = np.zeros_like(H, dtype=np.float32)
    G = np.zeros_like(H, dtype=np.float32)
    B = np.zeros_like(H, dtype=np.float32)

    s0 = (H < 2*np.pi/3)
    h0 = H[s0]
    B[s0] = I[s0] * (1 - S[s0])
    R[s0] = I[s0] * (1 + (S[s0]*np.cos(h0))/ (np.cos(np.pi/3 - h0) + 1e-6))
    G[s0] = 3*I[s0] - (R[s0] + B[s0])

    s1 = (H >= 2*np.pi/3) & (H < 4*np.pi/3)
    h1 = H[s1] - 2*np.pi/3
    R[s1] = I[s1] * (1 - S[s1])
    G[s1] = I[s1] * (1 + (S[s1]*np.cos(h1))/ (np.cos(np.pi/3 - h1) + 1e-6))
    B[s1] = 3*I[s1] - (R[s1] + G[s1])

    s2 = (H >= 4*np.pi/3)
    h2 = H[s2] - 4*np.pi/3
    G[s2] = I[s2] * (1 - S[s2])
    B[s2] = I[s2] * (1 + (S[s2]*np.cos(h2))/ (np.cos(np.pi/3 - h2) + 1e-6))
    R[s2] = 3*I[s2] - (G[s2] + B[s2])

    rgb = np.stack([R, G, B], axis=-1)
    return np.clip(rgb, 0, 1)

def clahe_on_intensity_rgb(img_rgb_u8, clip_limit=2.0, tile_grid_size=(8,8)):
    H, S, I = rgb_to_hsi(img_rgb_u8)
    I_u8 = np.clip(I*255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    I_eq = clahe.apply(I_u8).astype(np.float32)/255.0
    rgb = hsi_to_rgb(H, S, I_eq)
    return (rgb*255.0).astype(np.uint8)

# ===== Preprocess (ImageNet normalize) =====
IMAGENET_MEAN = np.array([0.485,0.456,0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229,0.224,0.225], dtype=np.float32)

def preprocess_rgb(rgb):
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = rgb.astype(np.float32)/255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2,0,1))
    return torch.tensor(x, dtype=torch.float32)

@torch.no_grad()
def extract_vit(df_part, use_clahe=False):
    vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0).to(DEVICE).eval()
    X, y = [], []

    paths = df_part["path"].tolist()
    labels = df_part["label"].tolist()

    batch_imgs, batch_y = [], []

    def flush():
        nonlocal batch_imgs, batch_y
        if not batch_imgs:
            return
        xb = torch.stack(batch_imgs).to(DEVICE)
        f = vit(xb).cpu().numpy()     # (B,768)
        X.extend(list(f))
        y.extend(batch_y)
        batch_imgs, batch_y = [], []

    for p, lab in zip(paths, labels):
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if use_clahe:
            rgb = clahe_on_intensity_rgb(rgb)
        batch_imgs.append(preprocess_rgb(rgb))
        batch_y.append(int(lab))
        if len(batch_imgs) == BATCH:
            flush()

    flush()
    return np.array(X), np.array(y)

def run_vit_svm(use_clahe):
    Xtr, ytr = extract_vit(train_df, use_clahe=use_clahe)
    Xte, yte = extract_vit(test_df,  use_clahe=use_clahe)

    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)

    clf = SVC(kernel="rbf", C=10, gamma="scale")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    cm = confusion_matrix(yte, pred)

    print(f"\n=== ViT + Gaussian SVM | CLAHE={use_clahe} ===")
    print("Accuracy:", round(acc,4))
    print("Macro Precision:", round(p,4))
    print("Macro Recall:   ", round(r,4))
    print("Macro F1:       ", round(f1,4))
    print("\nConfusion Matrix (labels 0..3):\n", cm)

run_vit_svm(False)
run_vit_svm(True)


# In[16]:


import cv2, numpy as np, torch, timm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
# BATCH / SEED from cell-0

# ===== CLAHE on Intensity (HSI) =====
def rgb_to_hsi(img_rgb):
    img = img_rgb.astype(np.float32) / 255.0
    R, G, B = img[...,0], img[...,1], img[...,2]
    I = (R + G + B) / 3.0
    min_rgb = np.minimum(np.minimum(R, G), B)
    S = 1.0 - (3.0 / (R + G + B + 1e-6)) * min_rgb
    S = np.clip(S, 0, 1)
    num = 0.5 * ((R - G) + (R - B))
    den = np.sqrt((R - G)**2 + (R - B)*(G - B)) + 1e-6
    theta = np.arccos(np.clip(num / den, -1, 1))
    H = np.where(B <= G, theta, 2*np.pi - theta)
    H = (H / (2*np.pi)).astype(np.float32)
    return H.astype(np.float32), S.astype(np.float32), I.astype(np.float32)

def hsi_to_rgb(H, S, I):
    H = H * 2*np.pi
    R = np.zeros_like(H, dtype=np.float32)
    G = np.zeros_like(H, dtype=np.float32)
    B = np.zeros_like(H, dtype=np.float32)

    s0 = (H < 2*np.pi/3)
    h0 = H[s0]
    B[s0] = I[s0] * (1 - S[s0])
    R[s0] = I[s0] * (1 + (S[s0]*np.cos(h0))/ (np.cos(np.pi/3 - h0) + 1e-6))
    G[s0] = 3*I[s0] - (R[s0] + B[s0])

    s1 = (H >= 2*np.pi/3) & (H < 4*np.pi/3)
    h1 = H[s1] - 2*np.pi/3
    R[s1] = I[s1] * (1 - S[s1])
    G[s1] = I[s1] * (1 + (S[s1]*np.cos(h1))/ (np.cos(np.pi/3 - h1) + 1e-6))
    B[s1] = 3*I[s1] - (R[s1] + G[s1])

    s2 = (H >= 4*np.pi/3)
    h2 = H[s2] - 4*np.pi/3
    G[s2] = I[s2] * (1 - S[s2])
    B[s2] = I[s2] * (1 + (S[s2]*np.cos(h2))/ (np.cos(np.pi/3 - h2) + 1e-6))
    R[s2] = 3*I[s2] - (G[s2] + B[s2])

    rgb = np.stack([R, G, B], axis=-1)
    return np.clip(rgb, 0, 1)

def clahe_on_intensity_rgb(img_rgb_u8, clip_limit=2.0, tile_grid_size=(8,8)):
    H, S, I = rgb_to_hsi(img_rgb_u8)
    I_u8 = np.clip(I*255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    I_eq = clahe.apply(I_u8).astype(np.float32)/255.0
    rgb = hsi_to_rgb(H, S, I_eq)
    return (rgb*255.0).astype(np.uint8)

IMAGENET_MEAN = np.array([0.485,0.456,0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229,0.224,0.225], dtype=np.float32)

def preprocess_rgb(rgb):
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = rgb.astype(np.float32)/255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2,0,1))
    return torch.tensor(x, dtype=torch.float32)

@torch.no_grad()
def extract_vit(df_part, use_clahe=False):
    vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0).to(DEVICE).eval()
    X, y = [], []
    batch_imgs, batch_y = [], []

    def flush():
        nonlocal batch_imgs, batch_y
        if not batch_imgs:
            return
        f = vit(torch.stack(batch_imgs).to(DEVICE)).cpu().numpy()
        X.extend(list(f))
        y.extend(batch_y)
        batch_imgs, batch_y = [], []

    for p, lab in zip(df_part["path"].tolist(), df_part["label"].tolist()):
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if use_clahe:
            rgb = clahe_on_intensity_rgb(rgb)
        batch_imgs.append(preprocess_rgb(rgb))
        batch_y.append(int(lab))
        if len(batch_imgs) == BATCH:
            flush()
    flush()
    return np.array(X), np.array(y)

def run_vit_svm(use_clahe):
    Xtr, ytr = extract_vit(train_df, use_clahe=use_clahe)
    Xte, yte = extract_vit(test_df,  use_clahe=use_clahe)
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)
    clf = SVC(kernel="rbf", C=10, gamma="scale")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    cm = confusion_matrix(yte, pred)
    print(f"\n=== ViT + Gaussian SVM | CLAHE={use_clahe} ===")
    print(f"Accuracy: {round(acc,4)}  Macro-P: {round(p,4)}  Macro-R: {round(r,4)}  Macro-F1: {round(f1,4)}")
    print("CM:\n", cm)

run_vit_svm(False)
run_vit_svm(True)


# In[17]:


import cv2, numpy as np, torch, timm, gc, joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
# BATCH / CACHE_DIR from cell-0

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
    buf_x, buf_y = [], []
    def flush():
        nonlocal buf_x, buf_y
        if not buf_x: return
        f = model(torch.stack(buf_x).to(DEVICE)).cpu().numpy().astype(np.float32)
        X.append(f); y.extend(buf_y); buf_x, buf_y = [], []
    for p, lab in zip(df_part["path"].tolist(), df_part["label"].tolist()):
        bgr = cv2.imread(p)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        buf_x.append(preprocess_rgb(rgb)); buf_y.append(int(lab))
        if len(buf_x) == batch_size: flush()
    flush()
    return np.concatenate(X, 0), np.array(y)

def free(*objs):
    for o in objs: del o
    gc.collect(); torch.cuda.empty_cache()

# ── ResNet-50 → 2048, PCA → 1024 (free model before loading ViT) ─
print("Extracting ResNet-50 features (1/2)...")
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
print("Extracting ViT-B/16 features (2/2)...")
vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0).to(DEVICE)
vit_tr_768, _ = extract_features(train_df, vit)
vit_te_768, _ = extract_features(test_df,  vit)
free(vit)
print(f"  ViT-768:  train {vit_tr_768.shape}   test {vit_te_768.shape}")

# ── Fuse → 1792 ─────────────────────────────────────────────────
Xtr = np.concatenate([cnn_tr_1024, vit_tr_768], 1)
Xte = np.concatenate([cnn_te_1024, vit_te_768], 1)
free(cnn_tr_1024, cnn_te_1024, vit_tr_768, vit_te_768)
print(f"  Fusion:   train {Xtr.shape}   test {Xte.shape}")

# ── Standardise → SVM ───────────────────────────────────────────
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

# ── Cache to disk (skip re-extraction on future runs via cell-25) ─
np.save(os.path.join(CACHE_DIR, "Xtr_s.npy"), Xtr_s)
np.save(os.path.join(CACHE_DIR, "Xte_s.npy"), Xte_s)
np.save(os.path.join(CACHE_DIR, "ytr.npy"),   ytr)
np.save(os.path.join(CACHE_DIR, "yte.npy"),   yte)
joblib.dump(sc, os.path.join(CACHE_DIR, "sc.pkl"))
print(f"\nFeatures cached to {CACHE_DIR}")


# In[18]:


import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix



cm = confusion_matrix(yte, pred)

class_names = ["Benign", "Early Pre-B", "Pre-B", "Pro-B"]

plt.figure(figsize=(6,6))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix (Gaussian SVM, 716 features)")
plt.colorbar()

tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=45)
plt.yticks(tick_marks, class_names)

thresh = cm.max() / 2
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center",
                 color="white" if cm[i, j] > thresh else "black")

plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.show()


# In[ ]:


import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42
np.random.seed(SEED)
# 80/20 stratified
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=SEED, stratify=df["label"]
)

train_df2, val_df = train_test_split(
    train_df, test_size=0.1, random_state=SEED, stratify=train_df["label"]
)

print("Train:", len(train_df2), "Val:", len(val_df), "Test:", len(test_df))
print("Train dist:\n", train_df2["label"].value_counts().sort_index())
print("Val dist:\n", val_df["label"].value_counts().sort_index())
print("Test dist:\n", test_df["label"].value_counts().sort_index())


# In[ ]:


import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 4

train_tf = T.Compose([
    T.Resize((224,224)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.2),
    T.RandomRotation(degrees=15),
    T.RandomAffine(degrees=0, translate=(0.05,0.05), scale=(0.95,1.05)),
    T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
    T.ToTensor(),  # [0,1]

    T.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
])

eval_tf = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
])

class ImgDS(Dataset):
    def __init__(self, df_part, tfm):
        self.paths = df_part["path"].tolist()
        self.y = df_part["label"].astype(int).tolist()
        self.tfm = tfm

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        x = self.tfm(img)
        return x, self.y[i]

train_loader = DataLoader(ImgDS(train_df2, train_tf), batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(ImgDS(val_df,   eval_tf),  batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(ImgDS(test_df,  eval_tf),  batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)


# In[ ]:


import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T

# BATCH / NUM_WORKERS / DEVICE from cell-0 / cell-9
NUM_CLASSES = 4

train_tf = T.Compose([
    T.Resize((224,224)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.2),
    T.RandomRotation(degrees=15),
    T.RandomAffine(degrees=0, translate=(0.05,0.05), scale=(0.95,1.05)),
    T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
    T.ToTensor(),
    T.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
])

eval_tf = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
])

class ImgDS(Dataset):
    def __init__(self, df_part, tfm):
        self.paths = df_part["path"].tolist()
        self.y = df_part["label"].astype(int).tolist()
        self.tfm = tfm
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tfm(img), self.y[i]

train_loader = DataLoader(ImgDS(train_df2, train_tf), batch_size=BATCH, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(ImgDS(val_df,   eval_tf),  batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(ImgDS(test_df,  eval_tf),  batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)


# In[ ]:


import timm
import torch.nn as nn
from torch.optim import AdamW
from sklearn.metrics import accuracy_score
from tqdm import tqdm

EPOCHS = 10
LR = 5e-5
WD = 1e-4

vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=NUM_CLASSES, drop_rate=0.1).to(DEVICE)

criterion = nn.CrossEntropyLoss()
opt = AdamW(vit.parameters(), lr=LR, weight_decay=WD)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE=="cuda"))

def run_epoch(model, loader, train=True):
    model.train(train)
    ys, ps = [], []
    total_loss = 0.0
    for xb, yb in tqdm(loader, leave=False):
        xb = xb.to(DEVICE, non_blocking=True)
        yb = torch.tensor(yb, device=DEVICE)
        with torch.set_grad_enabled(train):
            with torch.amp.autocast("cuda", enabled=(DEVICE=="cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        total_loss += loss.item() * xb.size(0)
        ps.extend(logits.argmax(1).detach().cpu().numpy())
        ys.extend(yb.detach().cpu().numpy())
    return total_loss / len(loader.dataset), accuracy_score(ys, ps)

# best_vit_path from cell-0
best_val = -1
for ep in range(1, EPOCHS+1):
    tr_loss, tr_acc = run_epoch(vit, train_loader, train=True)
    va_loss, va_acc = run_epoch(vit, val_loader,   train=False)
    print(f"ViT Epoch {ep}/{EPOCHS} | Train Acc={tr_acc:.4f} Loss={tr_loss:.4f} | Val Acc={va_acc:.4f} Loss={va_loss:.4f}")
    if va_acc > best_val:
        best_val = va_acc
        torch.save(vit.state_dict(), best_vit_path)

print("Best ViT Val Acc:", best_val)


# In[ ]:


import torch.nn.functional as F

class ResNet50_1024(nn.Module):
    def __init__(self, num_classes=4, drop=0.1):
        super().__init__()
        self.backbone = timm.create_model("resnet50", pretrained=True, num_classes=0)
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(2048, 1024), nn.ReLU(inplace=True))
        self.head = nn.Linear(1024, num_classes)
    def forward(self, x):
        return self.head(self.proj(self.backbone(x)))

cnn1024 = ResNet50_1024(num_classes=NUM_CLASSES, drop=0.1).to(DEVICE)
opt2 = AdamW(cnn1024.parameters(), lr=LR, weight_decay=WD)
scaler2 = torch.amp.GradScaler("cuda", enabled=(DEVICE=="cuda"))

def run_epoch_cnn(model, loader, train=True):
    model.train(train)
    ys, ps = [], []
    total_loss = 0.0
    for xb, yb in tqdm(loader, leave=False):
        xb = xb.to(DEVICE, non_blocking=True)
        yb = torch.tensor(yb, device=DEVICE)
        with torch.set_grad_enabled(train):
            with torch.amp.autocast("cuda", enabled=(DEVICE=="cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            if train:
                opt2.zero_grad(set_to_none=True)
                scaler2.scale(loss).backward()
                scaler2.step(opt2)
                scaler2.update()
        total_loss += loss.item() * xb.size(0)
        ps.extend(logits.argmax(1).detach().cpu().numpy())
        ys.extend(yb.detach().cpu().numpy())
    return total_loss / len(loader.dataset), accuracy_score(ys, ps)

# best_cnn_path from cell-0
best_val2 = -1
for ep in range(1, EPOCHS+1):
    tr_loss, tr_acc = run_epoch_cnn(cnn1024, train_loader, train=True)
    va_loss, va_acc = run_epoch_cnn(cnn1024, val_loader,   train=False)
    print(f"CNN Epoch {ep}/{EPOCHS} | Train Acc={tr_acc:.4f} Loss={tr_loss:.4f} | Val Acc={va_acc:.4f} Loss={va_loss:.4f}")
    if va_acc > best_val2:
        best_val2 = va_acc
        torch.save(cnn1024.state_dict(), best_cnn_path)

print("Best CNN Val Acc:", best_val2)


# In[1]:


from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import numpy as np

K = 716
mi = mutual_info_classif(Xtr_s, ytr, random_state=SEED)
idx = np.argsort(mi)[::-1][:K]

Xtr_sel = Xtr_s[:, idx]
Xte_sel = Xte_s[:, idx]
print("Selected:", Xtr_sel.shape, Xte_sel.shape)

def eval_clf(name, clf):
    clf.fit(Xtr_sel, ytr)
    pred = clf.predict(Xte_sel)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    cm = confusion_matrix(yte, pred)
    print(f"\n=== {name} (716) ===")
    print("Accuracy:", round(acc,4), "| Macro-F1:", round(f1,4))
    print("Confusion:\n", cm)

eval_clf("Cosine KNN", KNeighborsClassifier(n_neighbors=7, metric="cosine"))
eval_clf("Gaussian SVM", SVC(kernel="rbf", C=10, gamma="scale"))
eval_clf("Boosted Trees", HistGradientBoostingClassifier(random_state=SEED))


np.save(os.path.join(CACHE_DIR, "mi.npy"), mi)
print("mi.npy cached")


# In[ ]:


print("Number of SVs:", len(clf.support_vectors_))
print("SV shape:", clf.support_vectors_.shape)
print("Gamma:", clf._gamma)


# In[ ]:


from sklearn.cluster import KMeans
import numpy as np

# تقليل كل class لـ 25 prototype = 100 total
N_PROTO = 25
prototypes = []
proto_labels = []

for cls in range(4):
    idx = np.where(ytr == cls)[0]
    X_cls = Xtr_sel[idx]  # 716 features بعد MI

    km = KMeans(n_clusters=N_PROTO, random_state=42, n_init=10)
    km.fit(X_cls)

    prototypes.append(km.cluster_centers_)
    proto_labels.extend([cls] * N_PROTO)

prototypes = np.vstack(prototypes)        # (100, 716)
proto_labels = np.array(proto_labels)     # (100,)

print("Prototypes shape:", prototypes.shape)
print("Labels:", np.unique(proto_labels, return_counts=True))

# اختبار الدقة
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=1, metric='euclidean')
knn.fit(prototypes, proto_labels)
pred_knn = knn.predict(Xte_sel)

from sklearn.metrics import accuracy_score
print("KNN-1 Accuracy:", accuracy_score(yte, pred_knn))


# In[2]:


from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Baseline: full RBF SVM accuracy on MI-selected features
from sklearn.svm import SVC
idx_full = np.argsort(mi)[::-1][:716]
svm_full = SVC(kernel="rbf", C=10, gamma="scale")
svm_full.fit(Xtr_s[:, idx_full], ytr)
baseline = accuracy_score(yte, svm_full.predict(Xte_s[:, idx_full]))
print(f"BASELINE (RBF SVM, 716 feat): {baseline:.4f}\n")

for K in [1024, 716, 512, 256, 128, 64]:
    idx_k = np.argsort(mi)[::-1][:K]
    Xtr_q = np.round(Xtr_s[:, idx_k] * 1000).astype(np.int32)
    Xte_q = np.round(Xte_s[:, idx_k] * 1000).astype(np.int32)

    protos, plabels = [], []
    for cls in range(4):  # 4 classes!
        km = KMeans(n_clusters=25, random_state=42, n_init=10)
        km.fit(Xtr_q[ytr == cls])
        protos.append(km.cluster_centers_)
        plabels.extend([cls] * 25)
    protos = np.vstack(protos)
    plabels = np.array(plabels)

    knn = KNeighborsClassifier(n_neighbors=1, metric='manhattan')
    knn.fit(protos, plabels)
    acc = accuracy_score(yte, knn.predict(Xte_q))
    bram = (100 * K * 16) / 1024
    drop = baseline - acc
    ok = "✅" if drop <= 0.02 else "❌"
    print(f"K={K:5d} | Acc={acc:.4f} | Drop={drop:+.4f} | BRAM={bram:.0f}Kb ({bram/2160*100:.0f}%) | {ok}")


# In[3]:


import numpy as np


SCALE = 1000

proto_int = np.round(prototypes * SCALE).astype(np.int32)

print("Min:", proto_int.min(), "Max:", proto_int.max())
print("Fits in 16-bit?", proto_int.min() >= -32768 and proto_int.max() <= 32767)



# In[ ]:


import numpy as np

SCALE = 1000
proto_int = np.round(prototypes * SCALE).astype(np.int32)

N_PROTO = proto_int.shape[0]
N_FEAT  = proto_int.shape[1]

lines = []
lines.append("library IEEE;")
lines.append("use IEEE.STD_LOGIC_1164.ALL;")
lines.append("use IEEE.NUMERIC_STD.ALL;")
lines.append("")
lines.append("package knn_package is")
lines.append(f"    constant N_PROTO : integer := {N_PROTO};")
lines.append(f"    constant N_FEAT  : integer := {N_FEAT};")
lines.append("")

lines.append("    type proto_array is array (0 to N_PROTO-1, 0 to N_FEAT-1) of integer range -32768 to 32767;")
lines.append("    type label_array is array (0 to N_PROTO-1) of integer range 0 to 3;")
lines.append("")

# Prototypes
lines.append("    constant PROTOTYPES : proto_array := (")
for i in range(N_PROTO):
    row = ", ".join(str(int(proto_int[i, j])) for j in range(N_FEAT))
    comma = "," if i < N_PROTO - 1 else ""
    lines.append(f"        ({row}){comma}")
lines.append("    );")
lines.append("")

# Labels
label_vals = ", ".join(str(int(proto_labels[i])) for i in range(N_PROTO))
lines.append(f"    constant PROTO_LABELS : label_array := ({label_vals});")
lines.append("")

lines.append("end package knn_package;")

with open("knn_package.vhd", "w") as f:
    f.write("\n".join(lines))

print("✅ knn_package.vhd generated!")
print(f"N_PROTO = {N_PROTO}")
print(f"N_FEAT  = {N_FEAT}")


# In[ ]:


"""
save_artifacts.py — STANDALONE DEMO VERSION
Exports 10 test samples + true labels for on-board classification.
No UART needed — samples are baked into the bitstream.

Run after cell-9 (features must be in memory).
"""

import os
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# ── Config ──────────────────────────────────────────────────────
SAVE_DIR = ARTIFACTS_DIR
K = 64
SCALE = 1000
N_CLASSES = 4
N_PROTO_PER_CLASS = 25
N_PROTO = N_CLASSES * N_PROTO_PER_CLASS  # 100
N_SAMPLES = 10  # test samples to embed in FPGA
# ────────────────────────────────────────────────────────────────

os.makedirs(SAVE_DIR, exist_ok=True)

# 1. MI indices + scaler
mi_indices = np.argsort(mi)[::-1]
idx_k = mi_indices[:K]
np.save(os.path.join(SAVE_DIR, "mi_indices.npy"), mi_indices)
np.save(os.path.join(SAVE_DIR, "selected_indices.npy"), idx_k)
joblib.dump(sc, os.path.join(SAVE_DIR, "scaler.pkl"))
print("✅ Saved scaler, MI indices")

# 2. Select + quantize
Xtr_k = Xtr_s[:, idx_k]
Xte_k = Xte_s[:, idx_k]
Xtr_q = np.round(Xtr_k * SCALE).astype(np.int32)
Xte_q = np.round(Xte_k * SCALE).astype(np.int32)

# 3. Build prototypes
prototypes, proto_labels = [], []
for cls in range(N_CLASSES):
    mask = ytr == cls
    print(f"Class {cls}: {mask.sum()} train samples → {N_PROTO_PER_CLASS} prototypes")
    km = KMeans(n_clusters=N_PROTO_PER_CLASS, random_state=42, n_init=10)
    km.fit(Xtr_q[mask])
    prototypes.append(km.cluster_centers_)
    proto_labels.extend([cls] * N_PROTO_PER_CLASS)

prototypes = np.vstack(prototypes).astype(np.int16)
proto_labels = np.array(proto_labels, dtype=np.int8)

# 4. Validate
knn = KNeighborsClassifier(n_neighbors=1, metric='manhattan')
knn.fit(prototypes.astype(np.int32), proto_labels)
acc = accuracy_score(yte, knn.predict(Xte_q))
print(f"\n✅ Accuracy: {acc:.4f}")

# 5. Save prototype ROM
rom_path = os.path.join(SAVE_DIR, "proto_rom.hex")
with open(rom_path, "w") as f:
    for p in range(N_PROTO):
        for feat in range(K):
            val = int(prototypes[p, feat]) & 0xFFFF
            f.write(f"{val:04X}\n")
print(f"✅ proto_rom.hex ({N_PROTO * K} lines)")

# 6. Pick 10 test samples — at least 2 from each class
yte_arr = np.array(yte)
sample_indices = []
for cls in range(N_CLASSES):
    cls_idx = np.where(yte_arr == cls)[0]
    # Pick first 2-3 from each class
    n_pick = 3 if cls < 2 else 2
    sample_indices.extend(cls_idx[:n_pick].tolist())
sample_indices = sample_indices[:N_SAMPLES]  # cap at 10

print(f"\n── Selected {len(sample_indices)} test samples ──")

# 7. Save test_samples.hex (10 × 64 features)
samples_path = os.path.join(SAVE_DIR, "test_samples.hex")
with open(samples_path, "w") as f:
    for i, idx in enumerate(sample_indices):
        sample_q = np.round(Xte_k[idx] * SCALE).astype(np.int16)
        true_cls = int(yte_arr[idx])
        pred_cls = int(knn.predict(Xte_q[idx:idx+1])[0])
        match = "✅" if true_cls == pred_cls else "❌"
        print(f"  SW={i}: true={true_cls}, FPGA_pred={pred_cls} {match}")
        for feat in range(K):
            val = int(sample_q[feat]) & 0xFFFF
            f.write(f"{val:04X}\n")
print(f"✅ test_samples.hex ({len(sample_indices) * K} lines)")

# 8. Save true_labels.hex (10 × 2-bit labels)
labels_path = os.path.join(SAVE_DIR, "true_labels.hex")
with open(labels_path, "w") as f:
    for idx in sample_indices:
        f.write(f"{int(yte_arr[idx]):01X}\n")
print(f"✅ true_labels.hex ({len(sample_indices)} lines)")

# 9. Summary
bram_kbit = (N_PROTO * K * 16 + N_SAMPLES * K * 16) / 1024
print(f"\n── FPGA Summary ──")
print(f"   Prototypes BRAM: {N_PROTO * K * 16 / 1024:.0f} Kbit")
print(f"   Samples BRAM:    {N_SAMPLES * K * 16 / 1024:.0f} Kbit")
print(f"   Total BRAM:      {bram_kbit:.0f} Kbit ({bram_kbit/2160*100:.1f}%)")
print(f"   Inference:       {N_PROTO * K} cycles = {N_PROTO * K / 100:.0f} μs")
print(f"   Accuracy:        {acc:.4f}")

print(f"\n🎯 Copy to ISE project folder:")
print(f"   • proto_rom.hex")
print(f"   • test_samples.hex")
print(f"   • true_labels.hex")

print(f"\n📋 Demo instructions:")
print(f"   SW[3:0] = sample number (0-{len(sample_indices)-1})")
print(f"   BTN1    = classify")
print(f"   LD[1:0] = predicted class")
print(f"   LD4     = correct prediction (should always be ON)")


# In[8]:


import numpy as np, joblib, os
# CACHE_DIR is set in cell-0
Xtr_s = np.load(os.path.join(CACHE_DIR, "Xtr_s.npy"))
Xte_s = np.load(os.path.join(CACHE_DIR, "Xte_s.npy"))
ytr   = np.load(os.path.join(CACHE_DIR, "ytr.npy"))
yte   = np.load(os.path.join(CACHE_DIR, "yte.npy"))
mi    = np.load(os.path.join(CACHE_DIR, "mi.npy"))
sc    = joblib.load(os.path.join(CACHE_DIR, "sc.pkl"))
print("Loaded:", Xtr_s.shape, "classes:", np.unique(ytr))


# In[4]:


import os, shutil, numpy as np, joblib
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# ── Config (SAVE_DIR / CACHE_DIR from cell-0) ───────────────────
K = 64
SCALE = 1000
N_CLASSES = 4
N_PROTO_PER_CLASS = 25
N_PROTO = N_CLASSES * N_PROTO_PER_CLASS   # 100
N_SAMPLES = 10
# ────────────────────────────────────────────────────────────────

os.makedirs(SAVE_DIR, exist_ok=True)

# 1. Save MI indices + scaler
mi_indices = np.argsort(mi)[::-1]
idx_k = mi_indices[:K]
np.save(os.path.join(SAVE_DIR, "mi_indices.npy"),      mi_indices)
np.save(os.path.join(SAVE_DIR, "selected_indices.npy"), idx_k)
joblib.dump(sc, os.path.join(SAVE_DIR, "scaler.pkl"))
print("Saved scaler + MI indices")

# 2. Select + quantise
Xtr_k = Xtr_s[:, idx_k]
Xte_k = Xte_s[:, idx_k]
Xtr_q = np.round(Xtr_k * SCALE).astype(np.int32)
Xte_q = np.round(Xte_k * SCALE).astype(np.int32)

# 3. Build prototypes
prototypes, proto_labels = [], []
for cls in range(N_CLASSES):
    mask = ytr == cls
    print(f"  Class {cls}: {mask.sum()} train samples → {N_PROTO_PER_CLASS} prototypes")
    km = KMeans(n_clusters=N_PROTO_PER_CLASS, random_state=42, n_init=10)
    km.fit(Xtr_q[mask])
    prototypes.append(km.cluster_centers_)
    proto_labels.extend([cls] * N_PROTO_PER_CLASS)

prototypes   = np.vstack(prototypes).astype(np.int16)
proto_labels = np.array(proto_labels, dtype=np.int8)

# 4. Validate SW accuracy
knn = KNeighborsClassifier(n_neighbors=1, metric="manhattan")
knn.fit(prototypes.astype(np.int32), proto_labels)
acc = accuracy_score(yte, knn.predict(Xte_q))
print(f"\nSW prototype-kNN accuracy: {acc:.4f}")

# 5. proto_rom.hex
rom_path = os.path.join(SAVE_DIR, "proto_rom.hex")
with open(rom_path, "w") as f:
    for p in range(N_PROTO):
        for feat in range(K):
            f.write(f"{int(prototypes[p, feat]) & 0xFFFF:04X}\n")
print(f"proto_rom.hex ({N_PROTO * K} lines)")

# 6. Pick 10 test samples (at least 2 per class)
yte_arr = np.array(yte)
sample_indices = []
for cls in range(N_CLASSES):
    cls_idx = np.where(yte_arr == cls)[0]
    sample_indices.extend(cls_idx[:3 if cls < 2 else 2].tolist())
sample_indices = sample_indices[:N_SAMPLES]

# 7. test_samples.hex
samples_path = os.path.join(SAVE_DIR, "test_samples.hex")
with open(samples_path, "w") as f:
    for i, idx in enumerate(sample_indices):
        sample_q = np.round(Xte_k[idx] * SCALE).astype(np.int16)
        true_cls = int(yte_arr[idx])
        pred_cls = int(knn.predict(Xte_q[idx:idx+1])[0])
        mark = "OK" if true_cls == pred_cls else "FAIL"
        print(f"  SW={i}: true={true_cls} pred={pred_cls} {mark}")
        for feat in range(K):
            f.write(f"{int(sample_q[feat]) & 0xFFFF:04X}\n")
print(f"test_samples.hex ({len(sample_indices) * K} lines)")

# 8. true_labels.hex
labels_path = os.path.join(SAVE_DIR, "true_labels.hex")
with open(labels_path, "w") as f:
    for idx in sample_indices:
        f.write(f"{int(yte_arr[idx]):01X}\n")
print(f"true_labels.hex ({len(sample_indices)} lines)")

# 9. Copy hex files to luke/ root (where top.v and sim/ expect them)
luke_root = os.getcwd()
for fname in ["proto_rom.hex", "test_samples.hex", "true_labels.hex"]:
    shutil.copy2(os.path.join(SAVE_DIR, fname), os.path.join(luke_root, fname))
    print(f"  Copied {fname} → {luke_root}")

bram = (N_PROTO * K * 16 + N_SAMPLES * K * 16) / 1024
print(f"\n── FPGA summary ──")
print(f"  BRAM: {bram:.0f} Kbit  ({bram/2160*100:.1f}%)")
print(f"  Inference: {N_PROTO*K} cycles = {N_PROTO*K/100:.0f} µs @ 100 MHz")
print(f"  SW accuracy: {acc:.4f}")


# In[ ]:


import numpy as np, joblib, os
# Load cached features — use this to skip cell-9 on re-runs
# (Run cell-0 first, then this cell, then cell-10 onward)
Xtr_s = np.load(os.path.join(CACHE_DIR, "Xtr_s.npy"))
Xte_s = np.load(os.path.join(CACHE_DIR, "Xte_s.npy"))
ytr   = np.load(os.path.join(CACHE_DIR, "ytr.npy"))
yte   = np.load(os.path.join(CACHE_DIR, "yte.npy"))
sc    = joblib.load(os.path.join(CACHE_DIR, "sc.pkl"))
print("Loaded from cache:", Xtr_s.shape, "  classes:", np.unique(ytr))
print("Now run cell-10 to recompute MI (~30 s), then continue.")


# In[ ]:




