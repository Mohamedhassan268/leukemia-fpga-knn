# Leukemia FPGA k-NN — FPGA-Deployable ALL Subtype Classification

Code and hardware artifacts for the paper:

> **Accurate and FPGA-Deployable Acute Lymphoblastic Leukemia Classification via Hybrid ViT–CNN Feature Fusion, Mutual-Information Selection and Quantized Prototype Inference**
> Mohamed Hussien Moharam, Mohamed Hassan, Mohamed Esam — MUST, Giza, Egypt.

A hardware–software co-design for four-class Acute Lymphoblastic Leukemia (ALL) subtype
classification (Benign / early Pre-B / Pre-B / Pro-B). Frozen ViT-B/16 (768-d) and ResNet-50
(2048→1024-d) features are fused (1792-d), pruned by mutual information, and classified by an
SVM / k-NN / boosted-tree head. For deployment, the head is compressed to **100 k-means
prototypes**, quantized to **int16**, and implemented as a **multiplier-free L1 1-nearest-prototype
core in Verilog** on a Xilinx Virtex-5. The feature extractor runs upstream on a host; the FPGA
implements the **classifier head** only.

## Key results

| Split | Classifier | Accuracy |
|---|---|---|
| Image-level (n=640) | ViT + RBF-SVM | 99.69% |
| Image-level (n=640) | Fine-tuned + MI, prototype int16 | 99.84% |
| **Slide-grouped** (leakage-controlled, n=640) | ViT + RBF-SVM | 99.38% |
| **Slide-grouped** (n=640) | **Prototype int16 L1 1-NN (deployed)** | **95.94%** |

Compression cost (SVM → prototype, same 640 grouped set) is statistically significant
(McNemar χ²(1)=16.96, p≈4×10⁻⁵).

**FPGA (Virtex-5 XC5VLX50T, ISE 14.7):** 479 LUTs, 302 FFs, **0 DSPs**, 5/60 BRAMs
(~8% by primitive; ~100 Kbit ≈ 5% capacity), Fmax 103.5 MHz, 516 mW total, 64 µs compute.
The synthesised Verilog core reproduces the int16 software model **bit-exactly in RTL
simulation over all 640 grouped-test samples (640/640, 0 hardware-induced errors)**; physical
on-board operation was confirmed on a 10-sample subset across all four subtypes.

See [`NUMBERS.md`](NUMBERS.md) for every metric with its source cell.

## Repository layout

```
notebooks/        Software pipeline (feature extraction, fusion, MI, classifiers, quantization, hex export)
  FPGA.py/.ipynb        Image-level 4-class + prototype/quantization + FPGA export
  FPGA_v2.py/.ipynb     Slide-grouped (leakage-controlled, n=640) pipeline
  ALLIDB2 / PBS         Binary-task and fine-tuned-feature variants
scripts/          export_full_640.py (export all 640 grouped-test samples to hex) + local run configs
rtl/              Verilog: knn_classifier.v, top.v, uart_rx/tx.v, lcd_ctrl.v, top.ucf (+ legacy knn_package.vhd)
sim/              Icarus Verilog test benches (tb_knn / tb_top / tb_uart), gen_vectors.py, run_tests.ps1/.sh
artifacts_grouped/full/   640-sample proto_rom / test_samples / true_labels hex (full-set equivalence run)
proto_rom.hex, test_samples.hex, true_labels.hex   Deployed 10-sample demo ROM/vectors (board)
NUMBERS.md        Single source of truth for every reported metric
```

## Dataset

Not redistributed here. The four-class subtype dataset **Blood Cells Cancer (ALL)**
(Eshraghi & Ghaderzadeh, 2023) is publicly available on Kaggle:
<https://www.kaggle.com/datasets/mohammadamireshraghi/blood-cell-cancer-all-4class>.
The binary task uses the **ALL-IDB** collection (Labati, Piuri & Scotti). Point `DATA_ROOT`
(see `scripts/local_config.py`) at the unzipped dataset root.

## Reproduce

**Software pipeline** (Python 3.12, PyTorch + timm + scikit-learn + OpenCV):
```bash
# edit scripts/local_config.py -> DATA_ROOT, then run the notebook / script
python notebooks/FPGA_v2.py       # slide-grouped pipeline -> exports proto_rom/test_samples/true_labels hex
```

**Export all 640 grouped-test samples** (for the full hardware-equivalence run):
```bash
python scripts/export_full_640.py     # writes artifacts_grouped/full/*.hex
```

**RTL simulation** (Icarus Verilog):
```bash
cd sim
./run_tests.ps1            # synthetic vectors: tb_uart / tb_knn / tb_top
./run_tests.ps1 -Real      # validate deployed ../proto_rom.hex / ../test_samples.hex
# Full 640-sample equivalence:
python gen_vectors.py --real --src ../artifacts_grouped/full
iverilog -g2012 -o tb_knn.vvp tb_knn.v ../rtl/knn_classifier.v && vvp tb_knn.vvp   # PASS 640/640
```

## Hardware

Digilent Genesys board, Xilinx Virtex-5 **XC5VLX50T-1FF1136**, 100 MHz. Host↔FPGA over
UART RS-232 (115200 baud): 128 bytes in (64 × int16 features), 1 byte out (class 0–3).
L1 (Manhattan) distance to 100 int16 prototypes in BRAM, arg-min → class; multiplier-free (0 DSP).

## Citation

If you use this code, please cite the paper above. A BibTeX entry will be added on publication.

## License

MIT — see [`LICENSE`](LICENSE).
