# NUMBERS.md — single source of truth

Every value below is copied verbatim from a notebook output/code cell. Cell refs are
`<notebook> cell N`. Notebooks: **A** = `ALLIDB2 (1).py` (binary task), **F** = `FPGA.py`
(4-class + hardware), **P** = `PBS (1).py` (4-class, fine-tuned features).

> ⚠️ DO NOT invent or round differently. If a number is not here, it is "to be filled".

---

## 1. Datasets

### 1a. 4-class subtype task — "Blood Cells Cancer (ALL)" (Taleqani Hospital)  *(confirm citation)*
- Classes & raw counts (F cell 2 / P cell 1):
  - Benign: **511**
  - [Malignant] early Pre-B: **978**
  - [Malignant] Pre-B: **951**
  - [Malignant] Pro-B: **796**
  - **Total raw: 3236**
- Deduplication by MD5 hash on 128×128 resized image (F cell 3):
  - Before dedup: **3236** → After dedup: **3196** (40 duplicates removed)
  - Post-dedup Pro-B drops 796 → **756**; others unchanged.
- Split: stratified 80/20, `random_state=42`, **image-level** (F cell 6):
  - Train **2556** / Test **640**
  - Train dist: earlyPreB 782, PreB 760, ProB 605, Benign 409
  - Test dist: earlyPreB 196, PreB 191, ProB 151, Benign 102
- Fine-tune variant adds a 10% val split from train (F cell 12 / P cell 10):
  - Train **2300** / Val **256** / Test **640**

### 1b. Binary task — Cancer vs Non-cancer (A cell 1)
- Cancer **130**, Non-cancer **130**, Total **260**
- Split stratified 80/20 `random_state=42`: Train **208** / Test **52**

---

## 2. Preprocessing & augmentation (A cell 4/6/19/20; F cell 8/13; P cell 5/11)
- Resize **224×224** (INTER_AREA); CustomCNN path uses 128/224 variants.
- ImageNet normalization mean=(0.485,0.456,0.406) std=(0.229,0.224,0.225).
- CLAHE (optional): `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))` applied on the
  **I (intensity) channel of HSI** color space.
- Dedup: MD5 of 128×128 resized image bytes.
- Fine-tune augmentation (F/P cell 13/11): `RandomAffine(degrees=0, translate=(0.05,0.05),
  scale=(0.95,1.05))`, `ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02)`.
- Seeds: `SEED=42` (numpy/torch/random all seeded).

---

## 3. Feature extraction & fusion
- ViT: `timm vit_base_patch16_224` pretrained, num_classes=0 → **768-d** (frozen extractor).
- CNN: `timm resnet50` pretrained, num_classes=0 → **2048-d**.
- PCA on CNN to **1024-d** (`PCA(n_components=1024, random_state=42)`) (F/P cell 9/6).
- Bottleneck (binary A) CNN→1024 via trained `BottleneckNet` (A cell 13, Adam lr=1e-3, 30 ep).
- Fusion dims: ViT768 + CNN2048 = **2816** (A cell 8); ViT768 + CNN1024 = **1792** (A/F/P).

---

## 4. Feature selection
- 4-class: `mutual_info_classif(random_state=42/SEED)` rank → top **716** of 1792 (F/P).
- Binary: genetic-algorithm wrapper over StratifiedKFold CV, 25 generations, best CV-acc
  1.0000, **Selected features: 716 out of 1792** (A cell 15).

---

## 5. Classifiers (hyperparameters)
- Cosine KNN: `KNeighborsClassifier(n_neighbors=7, metric="cosine")` (4-class);
  `n_neighbors=5` (binary).
- Gaussian SVM: `SVC(kernel="rbf", C=10, gamma="scale")`. Fitted gamma=**0.000558**,
  #support vectors=**1310**, SV shape (1310,1792) (F/P cell 19/17).
- Boosted Trees: `HistGradientBoostingClassifier(random_state=SEED)`.
- StandardScaler (z-score) before all classical classifiers.

---

## 6. RESULTS — 4-class subtype (test n=640)

### 6a. ViT features + SVM (F cell 8 / P cell 5)
| Setting | Acc | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| ViT + Gaussian SVM, CLAHE=False | **0.9969** | 0.9975 | 0.9951 | 0.9963 |
| ViT + Gaussian SVM, CLAHE=True  | 0.9938 | 0.9926 | 0.9922 | 0.9924 |

CM (CLAHE=False): `[[100,2,0,0],[0,196,0,0],[0,0,191,0],[0,0,0,151]]`

### 6b. Fusion(1792) + SVM (F cell 9 / P cell 6)
Acc **0.9844**, Macro-P 0.9787, Macro-R 0.9852, Macro-F1 0.9817.
CM `[[101,1,0,0],[4,192,0,0],[2,0,188,1],[2,0,0,149]]`

### 6c. After MI-716 selection — frozen-feature pipeline (P cell 7)
| Classifier | Acc | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| Cosine KNN  | 0.9844 | 0.9869 | 0.9766 | 0.9812 |
| Gaussian SVM| **0.9969** | 0.9975 | 0.9951 | 0.9963 |
| Boosted Trees| 0.9891 | 0.9883 | 0.9863 | 0.9873 |

### 6d. After MI-716 selection — fine-tuned-feature pipeline (F cell 18; 2300-train)
All three classifiers: **Acc 0.9984, Macro-F1 0.9985**.
CM `[[102,0,0,0],[0,196,0,0],[0,0,190,1],[0,0,0,151]]`

### 6e. After MI-716 — fully fine-tuned ViT features (P cell 16)
Cosine KNN / SVM / Boosted: **Acc 1.0, Macro-F1 1.0** (perfect; flag in Discussion).

---

## 7. RESULTS — end-to-end fine-tuning (4-class, val acc)
- ViT-B/16 fine-tune (F cell 14): AdamW lr=5e-5, wd, drop_rate=0.1, 10 epochs, AMP.
  Best Val Acc **1.0** (epochs 3,7,8 =1.0000; final epoch 0.9961).
- CustomCNN/ResNet50-1024 fine-tune (F cell 15/16): Best Val Acc **0.9921875 / 0.99609375**.
- ViT fine-tune (P cell 12): Best Val Acc **1.0** (final epoch train 1.0000 / val 1.0000).

## 7b. RESULTS — binary task (test n=52, A)
- Cosine KNN (Fusion 2816): Acc 0.9808, P 0.963, R 1.0, F1 0.9811 (A cell 8)
- Gaussian SVM (Fusion 2816): Acc 0.9615, P 1.0, R 0.9231, F1 0.96 (A cell 8)
- 5-seed CV (seeds 1,7,21,42,100), CLAHE=False (A cell 11):
  - Cosine KNN: Acc **0.9885 ± 0.0094**, P 0.9852±0.0181, R 0.9923±0.0154, F1 0.9885±0.0094
  - Gaussian SVM: Acc 0.9423 ± 0.0122
  - Boosted Trees: Acc 0.9346 ± 0.0357
  - Best seed (KNN) = 42, Acc 1.0
- After MI-716 (A cell 17): Cosine KNN 0.9808, SVM 0.9808, Boosted 0.9615
- ViT fine-tune (A cell 19, 4 epochs, AdamW lr=3e-5 wd=1e-2): Val Acc **0.9844**
- CustomCNN (A cell 20, 9 epochs, Adam lr=1e-3): Val Acc up to 0.9531

---

## 8. FPGA deployment (F cells 20–24)
> ⚠️ Two distinct configs live in cells 20–24; do not conflate them. **(i) Software
> exploration** (F cell 20 / VHDL gen cell 23): **716** features, **float** prototypes,
> **euclidean** 1-NN. **(ii) Deployed hardware** (F cell 24 + `top.v`): **64** features,
> **int16** prototypes, **manhattan (L1)** 1-NN. The headline hardware number and all
> RTL artifacts are config (ii); the generated `knn_package.vhd` (716, VHDL) is **dead /
> superseded** by the deployed Verilog(64)+hex path.

- Prototype generation: per-class **KMeans** (`n_clusters=25, n_init=10, random_state=42`)
  → **100 prototypes total (25 × 4 classes)**.
- Prototype-KNN: `KNeighborsClassifier(n_neighbors=1)`; **hardware = metric='manhattan'**
  (L1, multiplier-free). Note: the software check in cell 20 used euclidean — a *different*
  metric, so its number is exploratory, not the deployed result.
- **(i) Exploration** KNN-1 accuracy (100 prototypes, **716** feat, **euclidean, float**):
  **0.9984375** (F cell 20).
- **(ii) Deployed** KNN-1 accuracy (100 prototypes, **64** feat, **manhattan, int16**):
  **0.9984** image-level (F cell 24); **0.9594** slide-grouped (FPGA_v2 §11e). The grouped
  number is the honest/T1 value; 0.9984 reflects image-level leakage.
- Quantization: `SCALE=1000`, round → **int16**. Range Min **-3506** Max **4055**, fits 16-bit
  (F cell 22). (P notebook variant: Min -4117 Max 4911.) NB: cell 24 casts prototype centers
  with `.astype(int16)` (truncates) while queries use `round` — minor sw/hw quantization gap.
- Generated `knn_package.vhd`: N_PROTO=100, N_FEAT=**716** (F cell 23) — **superseded**, not
  deployed (see banner above).
- Deployed ROM/test files (F cell 24, K=64): `proto_rom.hex` (**6400** lines = 100×64),
  `test_samples.hex` (640 lines = 10×64), `true_labels.hex` (10 lines).
- On-board verification: 10 test samples (SW=0..9), **all 10 predictions correct** (100%).
- FPGA summary (F cell 24):
  - Prototypes BRAM: **100 Kbit**; Samples BRAM: 10 Kbit; **Total BRAM: 110 Kbit (5.1%)**
  - Inference: **6400 cycles = 64 µs** (notebook estimate = N_PROTO×N_FEAT). The deployed
    `knn_classifier.v` FSM adds per-prototype overhead → **~6700 cycles ≈ 67 µs** actual.
  - Accuracy: **0.9984**
  - Demo I/O: SW[3:0]=sample 0–9, BTN1=classify, LD[1:0]=class, LD4=correct.

## 9. Feature-dimension vs accuracy vs BRAM sweep
Two runs: image-level (old) and slide-grouped (new, §11d).

### Image-level sweep (F cell 21) — baseline SVM 0.9984
| K | Acc | Drop | BRAM (Kbit) | BRAM % |
|---|---|---|---|---|
| 1024 | 0.9984 | +0.0000 | 1600 | 74% |
| 716  | 0.9984 | +0.0000 | 1119 | 52% |
| 512  | 0.9969 | +0.0016 | 800  | 37% |
| 256  | 0.9984 | +0.0000 | 400  | 19% |
| 128  | 0.9984 | +0.0000 | 200  | 9%  |
| 64   | 0.9984 | +0.0000 | 100  | 5%  |

### Grouped sweep (FPGA_v2.ipynb) — baseline SVM 0.9938
| K | Acc | Drop | BRAM (Kbit) | BRAM % |
|---|---|---|---|---|
| 1024 | 0.9672 | +0.0266 | 1600 | 74% |
| 716  | 0.9609 | +0.0328 | 1119 | 52% |
| 512  | 0.9609 | +0.0328 | 800  | 37% |
| 256  | 0.9594 | +0.0344 | 400  | 19% |
| 128  | 0.9594 | +0.0344 | 200  | 9%  |
| 64   | 0.9594 | +0.0344 | 100  | 5%  |

---

## 9b. Deployed FPGA RTL (added: top.v, uart_rx.v, uart_tx.v, top.ucf)
- Board: **Digilent Genesys**, Xilinx **Virtex-5 XC5VLX50T-1FF1136**, clock **100 MHz**
  (top.ucf: 10 ns period; clk LOC AG18).
- Language: **Verilog** (the notebook emitted VHDL; the final hardware is this Verilog).
- Deployed feature budget: **N_FEAT=64**, **N_PROTO=100** (top.v parameters) — i.e. the
  64-feature point from the sweep (§9), ~100 Kbit BRAM ≈ 5%, 6400 cycles = 64 µs.
- Host interface: **UART RS-232, 115200 baud**. PC→FPGA = 128 bytes (64 feats × 2-byte
  big-endian signed int16); FPGA→PC = 1 byte (class 0–3).
- Control FSM: receive → classify → respond → wait. knn_classifier core does L1 1-NN.
- Outputs: 16×2 char **LCD** ("LEUKEMIA KNN / S#: <class> / OK") + LEDs (LD[1:0]=class,
  LD2=done, LD7=receiving). Class map: 00 Benign, 01 Early Pre-B, 10 Pre-B, 11 Pro-B.
  ⚠️ The present RTL set (`top.v`) drives **LEDs only**; the LCD seen in the photos is from a
  separate display module not included in this folder — add it or drop the LCD claim.
- Photos (HEIC → paper/common/figures/photos/): setup = IMG_8952/8954; full board =
  IMG_8947/8949; LCD close-ups = IMG_8950 (S1 Benign), IMG_8948 (S3 E.Pre-B),
  IMG_8956 (S7 Pre-B) — all "OK".
- **Implementation (ISE, XC5VLX50T-1FF1136):** Slice LUTs **479**, Slice Registers **302**,
  Block RAM/FIFO **5** (of 60 → ~8%), DSP48E **0**, Fmax **103.53 MHz** (min period 9.659 ns,
  i.e. meets the 100 MHz target).
- **Power (XPower Analyzer, vector-less activity, 50°C ambient, typical process):**
  Dynamic **61 mW**, Static (quiescent) **455 mW**, Total on-chip **516 mW**.
  Note: static dominates — expected for Virtex-5 65 nm leakage. Dynamic is a vector-less
  estimate (default 12.5% toggle rate); real switching activity would refine it.

## 10. Environment
- Python 3.12, Google Colab, GPU (CUDA, `DEVICE: cuda`).
- Libraries: PyTorch, timm, torchvision, scikit-learn, OpenCV (cv2), numpy, pandas,
  matplotlib, PIL, joblib, KMeans. FPGA target: Xilinx ISE flow (proto/test .hex copied
  to ISE project), ~2160 Kbit BRAM device (implied by 110 Kbit = 5.1%).
- **To be filled (not in notebooks):** synthesis tool version (ISE 14.7 — confirm),
  dataset DOI (confirm Blood Cells Cancer ALL Kaggle/Taleqani citation).
  (All FPGA metrics now reported — LUT/FF/DSP/BRAM/Fmax/power — see §9b.)

---

## 11. Slide-grouped (leakage-controlled) evaluation — 4-class  ← FULLY MEASURED
Run locally on GTX 1050 via `FPGA_v2.ipynb`. Artifacts in `artifacts_grouped/`.

**Split method:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`.
Group key = `str(class_label) + "::" + slide_stem` where stem strips the `(field)` suffix
(`Sap_013 (21).jpg → Sap_013`) or `- Copy` suffix (`Snap_002 - Copy.jpg → Snap_002`).
The class label is in the key so that `Pre-B/Snap_001` and `Pro-B/Snap_001` never merge.

- **Split:** Train **2556** / Test **640** (first fold of 5)
- **Groups:** train **1675** / test **389** (assert: no group on both sides ✓)
- Test class dist: Benign **103**, early Pre-B **196**, Pre-B **190**, Pro-B **151**
- Features cached at `artifacts_grouped/cache/` (Xtr_s.npy, Xte_s.npy, ytr.npy, yte.npy, mi.npy, sc.pkl)
- Hex files for FPGA at `artifacts_grouped/` and copied to `luke/` root:
  `proto_rom.hex` (6400 lines = 100×64), `test_samples.hex` (640 lines = 10×64),
  `true_labels.hex` (10 lines). 9/10 demo samples correct.

### 11a. MEASURED — ViT-768 + RBF-SVM (FPGA_v2.ipynb cells 8/9)
| Setting | Acc | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|
| ViT-768 + RBF-SVM, CLAHE=False | **0.9938** | 0.9927 | 0.9937 | 0.9931 |
| ViT-768 + RBF-SVM, CLAHE=True  | **0.9969** | 0.9975 | 0.9970 | 0.9972 |

CM (CLAHE=False): `[[102,1,0,0],[1,195,0,0],[1,1,188,0],[0,0,0,151]]`
CM (CLAHE=True):  `[[103,0,0,0],[0,196,0,0],[0,1,189,0],[0,1,0,150]]`

**CLAHE direction:** image-level CLAHE hurts (0.9969→0.9938); grouped CLAHE helps (0.9938→0.9969).
This confirms CLAHE suppresses slide-specific artefacts that inflate image-level accuracy.

### 11b. MEASURED — Fusion(1792) + SVM (cell 10)
Acc **0.9828**, Macro-P 0.9762, Macro-R 0.9854, Macro-F1 0.9802.
CM: `[[103,0,0,0],[6,190,0,0],[3,0,186,1],[1,0,0,150]]`

### 11c. MEASURED — MI-716 classifiers (cell 17)
| Classifier | Acc | Macro-F1 |
|---|---|---|
| Cosine k-NN (k=7) | **0.9703** | 0.9664 |
| Gaussian SVM (C=10) | **0.9938** | 0.9931 |
| HistGradBoosting | **0.9812** | 0.9803 |

### 11d. MEASURED — Prototype sweep (int16, manhattan, grouped) (cell 20 logic)
Baseline grouped SVM (716 feat) = **0.9938**.
| K | Acc | ΔAcc | BRAM |
|---|---|---|---|
| 1024 | 0.9672 | +0.0266 | 1600 Kbit / 74% |
| 716  | 0.9609 | +0.0328 | 1119 Kbit / 52% |
| 512  | 0.9609 | +0.0328 | 800 Kbit / 37%  |
| 256  | 0.9594 | +0.0344 | 400 Kbit / 19%  |
| 128  | 0.9594 | +0.0344 | 200 Kbit / 9%   |
| **64**  | **0.9594** | **+0.0344** | **100 Kbit / 5%** |

Note: unlike image-level, the grouped prototype accuracy is NOT flat vs K — the prototype
compression introduces a fixed ~3.4 pp gap below the SVM baseline, regardless of K.
This gap is the quantization+compression penalty on the harder grouped split.

### 11e. MEASURED — T1 (honest FPGA accuracy) (cell 25)
**Grouped proto-kNN (K=64, int16, manhattan, 100 prototypes): 0.9594**
int16 range: [-3000, 2409] — fits 16-bit ✓.
Demo: 9/10 sample predictions correct (SW=7: true=2 pred=3 fail, all others OK).

### 11f. Hardware verification (simulation) — CONFIRMED LOCAL RUN
Run via `cd luke/sim && .\run_tests.ps1` (synth) and `.\run_tests.ps1 -Real` (real).
- `tb_uart.v` loopback: **PASS 16/16** bytes round-tripped.
- `tb_knn.v` core: **PASS 32/32** synthetic queries match NumPy L1 1-NN.
- `tb_knn.v` core (real, **full grouped set**): **PASS 640/640**, 0 mismatches — the complete
  hardware-equivalence run (see §9c). Accuracy 95.94% (614/640) = software int16.
- `tb_top.v` UART chain (synthetic): **PASS 32/32** end-to-end through UART.
- `tb_top.v` UART chain (real hex): **PASS 10/10** on grouped `proto_rom.hex`/`test_samples.hex`.
  SW vs ground truth (real mode): 9/10 (0.9000) — one Pre-B classified as Pro-B (SW=7).
- FPGA resources/latency are data-independent (N_PROTO=100, N_FEAT=64): unchanged by split.

## 9c. Full RTL batch simulation — COMPLETE 640/640 LOCAL RUN  ← FULLY MEASURED
Run via `python scripts/export_full_640.py` (exports all 640 grouped-test samples to
`artifacts_grouped/full/`) then `cd sim && python gen_vectors.py --real --src
../artifacts_grouped/full` + `iverilog -g2012 -o tb_knn.vvp tb_knn.v ../rtl/knn_classifier.v`
+ `vvp tb_knn.vvp`. Reproducible, no ISim/GUI, no timeout.

- **Hardware accuracy vs. ground truth: 95.94% (614/640), the FULL grouped test set.**
  This equals the software int16 accuracy (§11e) **exactly** — as it must: the deployed
  datapath (`rtl/knn_classifier.v`) is pure int16 L1 arg-min with lowest-index tie-break,
  reading the same `proto_rom.hex` the software exports, so it is bit-exact by construction.
- **Empirical equivalence proof:** `tb_knn.v` over **all 640** queries → **PASS 640/640**,
  **0 mismatches** vs the NumPy L1 1-NN reference (`expected.hex`). i.e. **zero
  hardware-induced errors** across the entire test set, not just a spot check.
- **Per-class hardware recall (confusion matrix, rows=true, cols=pred):**
  |            | Benign | e.Pre-B | Pre-B | Pro-B | Recall |
  |---|---|---|---|---|---|
  | Benign     | 90  | 11  | 1   | 1   | **0.8738** (90/103) |
  | early Pre-B| 9   | 185 | 2   | 0   | **0.9439** (185/196) |
  | Pre-B      | 0   | 1   | 188 | 1   | **0.9895** (188/190) |
  | Pro-B      | 0   | 0   | 0   | 151 | **1.0000** (151/151) |
  Dominant error is Benign↔early-Pre-B (11+9 of 26 total errors) — matches the R2
  cytomorphology confusion (see status.md TODO).
- **Superseded:** the earlier **91.27% (575/630)** figure was a *truncated* ISE/ISim run
  (timed out at 630/640) compared against a differently-quantized reference — a measurement
  artifact, **not** a hardware effect. The "4.67 pp hardware-attributable drop" is retracted.
- Reported claim in the paper: hardware reproduces the software int16 classifier with **no
  accuracy loss** (functional equivalence, verified over all 640), reported alongside the
  §9b efficiency figures (LUT/FF/BRAM/DSP/Fmax/power).
