# Scientific test suite (`luke/tests_ml/`) — Part B/C

Colab-side tests that pair with `FPGA.py`. They **cannot run on the FPGA host** — they need
the dataset, the ViT/ResNet features, torch/timm and scikit-learn. Everything lives in
[tests_ml.py](tests_ml.py); each function's docstring names the `FPGA.py` variables it needs.

```python
# after running FPGA.py up to the dedup'd dataframe `df`:
from tests_ml import *
```

## B7 — Patient-grouped split (leakage control)
`FPGA.py` cell 6 originally used an **image-level** split (`train_test_split`), which lets
multiple fields of the same smear land in both train and test. The grouped results reported in
the [main README](../README.md) use this split instead:

```python
train_df, test_df, groups = make_grouped_split(df)   # asserts patients are disjoint
```
Then re-run the feature-extraction cells (8 / 9 / 17) with these `train_df`/`test_df`, and
re-evaluate:
```python
res = frozen_pipeline(Xtr, Xte, ytr, yte, k=716)     # scaler -> MI -> KNN/SVM/GBT (train-only fit)
```
The grouped accuracy is the **honest, reportable** number; the gap vs the image-level number
*is* the leakage result. For a robust figure use grouped CV:
```python
folds, groups = grouped_cv_indices(df, n_splits=5)   # re-extract features per fold
```

> ⚠️ **Caveat you must verify on the full filename list.** `patient_group_key` groups by the
> stem before the `(field)` index: `Sap_013 (21).jpg → Sap_013`. This only removes leakage if
> `Sap_xxx` stems actually repeat across many images (multiple fields per patient). Files like
> `Snap_002.jpg` become their own singleton group — if most of the dataset is `Snap_xxx`
> singletons, grouping changes little and you should instead group by the dataset's real
> patient ID (or fall back to an **external** validation set: ALL-IDB / C-NMC). Print
> `groups.value_counts()` to check group sizes before trusting the result.

## B8 — Ablations
```python
ablation(vit_tr, vit_te, cnn_tr, cnn_te, ytr, yte, ks=(716, 64))
```
Modality (ViT / CNN / fusion) × feature budget, all under the grouped split.

## B9 — Quantization impact (float / int16 / int8)
```python
quantization_impact(Xtr_sel, Xte_sel, ytr, yte, scale=1000)   # Xtr_sel = MI-selected, e.g. k=64
```
Reproduces the deployed int16@SCALE=1000 prototype-kNN and adds a fitted-scale int8 variant
(tests the REVIEW D3 idea: int8 halves BRAM). Note int8 needs the fitted symmetric scale —
SCALE=1000 would overflow int8.

## B10 — Seed sensitivity (grouped)
```python
def extract_pipeline(tr, te):           # wrap FPGA.py cells 8/9/17
    ...; return Xtr, Xte, ytr, yte
seed_sweep(df, extract_pipeline, seeds=(1,7,21,42,100), k=716)
```

## C11 — Confidence intervals + significance
```python
bootstrap_ci(yte, res['Gaussian SVM']['pred'])                       # 95% CI on accuracy
mcnemar(yte, res['Gaussian SVM']['pred'], res['Cosine KNN']['pred']) # are they different?
```

## C12 — Per-class metrics + calibration
```python
per_class_report(yte, res['Gaussian SVM']['pred'])
# for calibration, fit SVC(..., probability=True) and pass predict_proba:
expected_calibration_error(yte, clf.predict_proba(Xte_sel))
```

## C13 — NUMBERS.md sync
```python
sync_check({
    "4class SVM acc": (res['Gaussian SVM']['acc'], 0.9969),   # (computed, value in NUMBERS.md)
})
```

## Status
- `patient_group_key` unit-tested locally (6/6 filename patterns).
- Full module passes `python -m py_compile`. The rest is verified by running on Colab against
  the real features (not possible on the FPGA host). Dependencies: numpy, scipy, scikit-learn.
