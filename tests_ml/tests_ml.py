"""
tests_ml.py - scientific test suite for the ALL classifier (run on Colab, pairs with FPGA.py)
=============================================================================================
These are the Part B/C tests from the project test plan. None of them run on the FPGA host
machine - they need the dataset, the ViT/ResNet features, torch/timm, and scikit-learn, i.e.
the Colab environment. Each function's docstring states which FPGA.py variables it consumes.

Quick wiring (paste FPGA.py up to the dataframe `df`, then):

    from tests_ml import *

    # --- B7: replace the cell-6 split with a leakage-free grouped split ---
    train_df, test_df, groups = make_grouped_split(df)          # asserts no patient leakage
    # ...re-run FPGA.py feature-extraction cells (8/9/17) with these train_df/test_df...

    # after you have fused features Xtr(1792), Xte(1792), ytr, yte:
    res = frozen_pipeline(Xtr, Xte, ytr, yte, k=716)            # scaler->MI->{KNN,SVM,GBT}
    print(per_class_report(yte, res['Gaussian SVM']['pred']))
    lo, hi = bootstrap_ci(yte, res['Gaussian SVM']['pred'])

Sections: B7 split | B8 ablation | B9 quantization | B10 seed sweep |
          C11 CIs + McNemar | C12 per-class + calibration | C13 NUMBERS sync.
"""
import os, re
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)
from scipy import stats

SEED = 42
CLASS_NAMES = ["Benign", "Early Pre-B", "Pre-B", "Pro-B"]


# =============================================================================
# B7 - Patient/slide-grouped split  (THE accuracy-claim fix)
#   Needs: df  (columns 'path','label' as built in FPGA.py cell 2/3)
# =============================================================================
def patient_group_key(path):
    """Group key = filename stem before the '(field)' index.
       'Sap_013 (21).jpg' -> 'Sap_013';  'Snap_002.jpg' -> 'Snap_002'.
       Multiple fields/crops of one smear share a key, so they cannot be split apart."""
    name = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r'^(.*?)\s*\(\s*\d+\s*\)\s*$', name)
    return (m.group(1) if m else name).strip()


def make_grouped_split(df, test_size=0.2, seed=SEED):
    """Leakage-free holdout: every patient's images go entirely to train OR test.
       Returns (train_df, test_df, groups) and ASSERTS the groups are disjoint."""
    groups = df["path"].map(patient_group_key)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, df["label"], groups))
    g_tr, g_te = set(groups.iloc[tr_idx]), set(groups.iloc[te_idx])
    assert g_tr.isdisjoint(g_te), f"PATIENT LEAKAGE: {g_tr & g_te}"
    print(f"[grouped split] patients: {len(g_tr)} train / {len(g_te)} test  | "
          f"images: {len(tr_idx)} train / {len(te_idx)} test")
    print("  train class dist:", np.bincount(df['label'].iloc[tr_idx], minlength=4).tolist())
    print("  test  class dist:", np.bincount(df['label'].iloc[te_idx], minlength=4).tolist())
    return (df.iloc[tr_idx].reset_index(drop=True),
            df.iloc[te_idx].reset_index(drop=True), groups)


def grouped_cv_indices(df, n_splits=5, seed=SEED):
    """StratifiedGroupKFold indices for robust grouped CV (use to re-extract features per fold)."""
    groups = df["path"].map(patient_group_key)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(df, df["label"], groups)), groups


# =============================================================================
# Shared downstream pipeline:  StandardScaler -> MI(k) -> classifier
#   Fit on TRAIN ONLY (no leakage). Mirrors FPGA.py cells 9/10/18.
#   Needs: fused features Xtr/Xte (N,1792 raw, NOT yet scaled), ytr, yte
# =============================================================================
def _scale_and_select(Xtr, Xte, ytr, k, seed=SEED):
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    mi = mutual_info_classif(Xtr_s, ytr, random_state=seed)
    idx = np.argsort(mi)[::-1][:k]
    return Xtr_s[:, idx], Xte_s[:, idx], idx, mi


def _metrics(yte, pred):
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    return dict(acc=accuracy_score(yte, pred), macro_p=p, macro_r=r, macro_f1=f1,
                cm=confusion_matrix(yte, pred), pred=pred)


def frozen_pipeline(Xtr, Xte, ytr, yte, k=716, seed=SEED):
    """Run the three classical classifiers after scale+MI(k). Returns {name: metrics}."""
    Xtr_sel, Xte_sel, idx, mi = _scale_and_select(Xtr, Xte, ytr, k, seed)
    clfs = {
        "Cosine KNN":   KNeighborsClassifier(n_neighbors=7, metric="cosine"),
        "Gaussian SVM": SVC(kernel="rbf", C=10, gamma="scale"),
        "Boosted Trees": HistGradientBoostingClassifier(random_state=seed),
    }
    out = {}
    for name, clf in clfs.items():
        clf.fit(Xtr_sel, ytr)
        m = _metrics(yte, clf.predict(Xte_sel))
        out[name] = m
        print(f"  {name:13s} acc={m['acc']:.4f}  macroF1={m['macro_f1']:.4f}")
    out["_idx"], out["_mi"] = idx, mi
    return out


# =============================================================================
# B8 - Ablations:  modality (ViT/CNN/fusion) x feature budget (716/64)
#   Needs: separate vit_tr/vit_te (768) and cnn_tr/cnn_te (1024, post-PCA), ytr, yte
# =============================================================================
def ablation(vit_tr, vit_te, cnn_tr, cnn_te, ytr, yte, ks=(716, 64)):
    feats = {
        "ViT-768":   (vit_tr, vit_te),
        "CNN-1024":  (cnn_tr, cnn_te),
        "Fusion-1792": (np.concatenate([cnn_tr, vit_tr], 1),
                        np.concatenate([cnn_te, vit_te], 1)),
    }
    table = {}
    for fname, (Xtr, Xte) in feats.items():
        for k in ks:
            if k > Xtr.shape[1]:
                continue
            print(f"[ablation] {fname} | MI k={k}")
            res = frozen_pipeline(Xtr, Xte, ytr, yte, k=k)
            table[(fname, k)] = {n: res[n]["acc"] for n in
                                 ("Cosine KNN", "Gaussian SVM", "Boosted Trees")}
    return table


# =============================================================================
# B9 - Quantization impact for the FPGA prototype-kNN (float vs int16 vs int8)
#   Needs: MI-selected, scaled train/test features Xtr_sel/Xte_sel (e.g. k=64), ytr, yte
#   Mirrors FPGA.py cell 24 (per-class KMeans 25 -> manhattan 1-NN), adds int8.
# =============================================================================
def _proto_knn_acc(Xtr_q, Xte_q, ytr, yte, dtype, seed=SEED):
    protos, labels = [], []
    for cls in range(4):
        km = KMeans(n_clusters=25, random_state=seed, n_init=10).fit(Xtr_q[ytr == cls])
        protos.append(km.cluster_centers_)
        labels += [cls] * 25
    protos = np.vstack(protos).astype(dtype).astype(np.int64)
    knn = KNeighborsClassifier(n_neighbors=1, metric="manhattan").fit(protos, np.array(labels))
    return accuracy_score(yte, knn.predict(Xte_q.astype(np.int64)))


def quantization_impact(Xtr_sel, Xte_sel, ytr, yte, scale=1000):
    """Compare prototype-kNN accuracy at float / int16(SCALE) / int8(symmetric per-matrix)."""
    out = {}
    # float reference (round-trip through KMeans, euclidean-free: still manhattan 1-NN)
    out["float"] = _proto_knn_acc(np.round(Xtr_sel * scale), np.round(Xte_sel * scale),
                                  ytr, yte, np.float64)
    # int16 @ fixed SCALE (the deployed scheme)
    q16_tr = np.round(Xtr_sel * scale).astype(np.int16)
    q16_te = np.round(Xte_sel * scale).astype(np.int16)
    out["int16@%d" % scale] = _proto_knn_acc(q16_tr, q16_te, ytr, yte, np.int16)
    # int8 with a fitted symmetric scale so the range fits [-127,127]
    s8 = 127.0 / np.abs(Xtr_sel).max()
    q8_tr = np.clip(np.round(Xtr_sel * s8), -127, 127).astype(np.int8)
    q8_te = np.clip(np.round(Xte_sel * s8), -127, 127).astype(np.int8)
    out["int8@fit"] = _proto_knn_acc(q8_tr, q8_te, ytr, yte, np.int8)
    for k, v in out.items():
        print(f"  {k:12s} proto-kNN acc = {v:.4f}")
    return out


# =============================================================================
# B10 - Seed sensitivity under grouped split
#   Needs: a callable extract_pipeline(train_df, test_df) -> (Xtr,Xte,ytr,yte)
#          (wrap FPGA.py cells 8/9/17). Expensive: re-extracts features per seed.
# =============================================================================
def seed_sweep(df, extract_pipeline, seeds=(1, 7, 21, 42, 100), k=716, clf="Gaussian SVM"):
    accs = []
    for s in seeds:
        tr, te, _ = make_grouped_split(df, seed=s)
        Xtr, Xte, ytr, yte = extract_pipeline(tr, te)
        res = frozen_pipeline(Xtr, Xte, ytr, yte, k=k, seed=s)
        accs.append(res[clf]["acc"])
    accs = np.array(accs)
    print(f"[seed sweep] {clf} grouped acc = {accs.mean():.4f} +/- {accs.std():.4f}  {accs}")
    return accs


# =============================================================================
# C11 - Confidence intervals + significance
# =============================================================================
def bootstrap_ci(y_true, y_pred, n=10000, alpha=0.05, seed=SEED):
    """Percentile bootstrap 95% CI for accuracy."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    N = len(y_true)
    accs = [(y_true[idx] == y_pred[idx]).mean()
            for idx in (rng.integers(0, N, N) for _ in range(n))]
    lo, hi = np.percentile(accs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    print(f"  accuracy {(y_true == y_pred).mean():.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    return lo, hi


def mcnemar(y_true, pred_a, pred_b):
    """Exact-binomial McNemar test between two classifiers' predictions."""
    y_true = np.asarray(y_true)
    a_ok, b_ok = (np.asarray(pred_a) == y_true), (np.asarray(pred_b) == y_true)
    b01 = int(np.sum(~a_ok & b_ok))   # a wrong, b right
    b10 = int(np.sum(a_ok & ~b_ok))   # a right, b wrong
    p = stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if (b01 + b10) else 1.0
    print(f"  McNemar: b01={b01} b10={b10}  p={p:.4f}  "
          f"({'significant' if p < 0.05 else 'n.s.'})")
    return b01, b10, p


# =============================================================================
# C12 - Per-class metrics + calibration (ECE)
# =============================================================================
def per_class_report(y_true, y_pred):
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2, 3],
                                                    zero_division=0)
    print("  class          prec   rec    f1    n")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:13s} {p[i]:.3f}  {r[i]:.3f}  {f1[i]:.3f}  {sup[i]}")
    return dict(precision=p, recall=r, f1=f1, support=sup)


def expected_calibration_error(y_true, proba, n_bins=10):
    """ECE for a probabilistic classifier (e.g. SVC(probability=True).predict_proba)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    conf, pred = proba.max(1), proba.argmax(1)
    acc = (pred == y_true)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    print(f"  ECE = {ece:.4f}")
    return ece


# =============================================================================
# C13 - NUMBERS.md sync check (lightweight)
#   Compares your freshly computed metrics against the values you keep in NUMBERS.md.
#   Pass a dict {label: (computed, expected)}; flags any drift > tol.
# =============================================================================
def sync_check(pairs, tol=1e-3):
    bad = 0
    for label, (got, exp) in pairs.items():
        ok = abs(got - exp) <= tol
        bad += (not ok)
        print(f"  [{'OK ' if ok else 'DRIFT'}] {label}: computed={got:.4f} numbers={exp:.4f}")
    print("  sync:", "all match" if bad == 0 else f"{bad} drifted")
    return bad == 0
