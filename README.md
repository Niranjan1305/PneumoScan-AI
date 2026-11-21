# PneumoScan AI: Explainable Chest X-Ray Pneumonia Detection
**Department of Computer Science & Engineering, RNS Institute of Technology, Bengaluru - 98**  
**V Semester Mini-Project Work Phase-1 & Phase-2 (2026 - 2027)**

---

## 👥 Project Team & Mentorship
- **Niranjan M** (1RX24CS162) - *Project Lead & Core ML/Systems Architect*
- **Medha R Sindhe** (1RX24CS143)
- **Pranava Swaroop Mahesh** (1RX24CS176)
- **Manith S Shetty** (1RX24CS139)
- **Internal Guide:** Ms. Poornima H M, Assistant Professor, Dept. of CSE, RNSIT

---

## 🎯 Global SDG Alignment
- **SDG 3: Good Health and Well-being** — Target 3.2: Reducing preventable deaths in infants and children from acute respiratory infections.
- **SDG 10: Reduced Inequalities** — Delivering low-cost, AI-assisted screening to primary health centers without on-site radiologists.

---

## 🔬 Core Methodological Standards

1. **Zero Data Leakage via Patient-Aware Splitting:**
   - Manifest: `data/patient_aware_splits.csv` (Grouped strictly by patient ID extracted via regex from acquisition filenames).
   - Zero patient overlap across Train, Validation, and Test sets.
2. **Strict Test Set Isolation:**
   - The test partition is evaluated **only once** by `scripts/evaluate.py` on the final checkpoint.
   - All hyperparameter tuning, model checkpoint selection, and threshold calibration ($T_{\text{low}}, T_{\text{high}}$) are performed strictly on the validation partition (`val`).
3. **No Estimated or Hardcoded Numbers:**
   - Every metric reported in documentation, reports, or the UI is computed by a script and loaded directly from saved JSON records in `results/`.
4. **Reproducibility:**
   - Fixed random seeds across all scripts.
   - Experiment configurations defined declaratively in `configs/*.yaml`.
5. **Shortcut Learning Mitigation:**
   - Automated 5% border margin suppression to remove radiopaque scanner tokens (`"PORTABLE"`, `"AP"`, `"L"`, `"R"`).
   - Contrast Limited Adaptive Histogram Equalization (CLAHE) for cross-scanner normalization.
6. **Interpretability:**
   - Grad-CAM++ with second-order gradient weighting hooked into DenseNet-121's `denseblock4`.

---

## 📁 Repository Structure

```text
d:\mini project\
├── configs/
│   └── densenet121.yaml          # Declarative configuration (seeds, paths, hyperparameters)
├── data/
│   ├── chest_xray/               # Raw image repository
│   └── patient_aware_splits.csv  # Patient-grouped master manifest
├── demo_samples/                 # Curated test samples for live demonstration
├── models/                       # Model weight checkpoints
├── results/                      # Computed, verifiable JSON metrics (no hardcoding)
│   ├── thresholds.json           # Tuned on validation split
│   ├── test_metrics.json         # Evaluated on test split
│   ├── confusion_matrix.json     # Test confusion matrix counts
│   └── latency_benchmark.json    # Measured CPU inference latency
├── scripts/
│   ├── split_data.py             # Generates patient_aware_splits.csv
│   ├── train.py                  # Trains on train split, checkpoints on val split
│   ├── tune_thresholds.py        # Tunes T_low and T_high on validation split
│   ├── evaluate.py               # Final one-pass evaluation on test split
│   └── curate_demo_samples.py    # Test sample curation utility
├── app/
│   ├── app.py                    # Streamlit clinical dashboard (reads from results/)
│   └── engine.py                 # Core inference, DICOM parsing & Grad-CAM++
├── run_app.bat                   # Windows batch launcher
├── run_app.ps1                   # PowerShell launcher
└── requirements.txt              # Environment dependencies
```

---

## 🚀 Execution Workflow

### Step 1: Generate Patient-Aware Splits
```powershell
python scripts/split_data.py
```
Outputs `data/patient_aware_splits.csv` with zero patient overlap.

### Step 2: Train Model (Train on Train, Checkpoint on Val)
```powershell
python scripts/train.py --config configs/densenet121.yaml
```
Saves the best checkpoint to `models/best_densenet.pth` based on validation loss, and logs validation trajectory to `results/training_history.json`.

### Step 3: Tune Dual Thresholds on Validation Split
```powershell
python scripts/tune_thresholds.py --config configs/densenet121.yaml
```
Derives $T_{\text{low}}$ and $T_{\text{high}}$ strictly from validation ROC statistics and writes `results/thresholds.json`.

### Step 4: Evaluate Final Model on Test Split
```powershell
python scripts/evaluate.py --config configs/densenet121.yaml
```
Evaluates the final checkpoint on the held-out test split, saving:
- `results/test_metrics.json`
- `results/confusion_matrix.json`
- `results/latency_benchmark.json`

### Step 5: Launch the Clinical Dashboard
```powershell
.\run_app.bat
```
The UI starts at `http://localhost:8501`, loading thresholds and benchmarks dynamically from `results/`.
