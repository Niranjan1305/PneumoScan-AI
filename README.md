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
5. **Image Preprocessing:**
   - 5% border crop + CLAHE preprocessing applied to standardise image margins and normalise local contrast across heterogeneous acquisitions.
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

---

## 📊 Measured Results (Strictly from `results/*.json`)

All quantitative metrics reported below are loaded directly from verifiable JSON files generated on the held-out test partition (`split == 'test'`). In accordance with project governance standards, no numbers are estimated, extrapolated, or hardcoded.

### 1. Test Split Primary Metrics (DenseNet-121)
- **Source:** [`results/test_metrics.json`](file:///d:/mini%20project/results/test_metrics.json)
- **Test Partition Size:** 961 chest radiographs across 463 unique patients (746 Pneumonia, 215 Normal)
- **Calibrated Operational Cutoff:** $0.5672$ (derived strictly on validation split)
- **Confidence Intervals:** 1,000-replicate patient-level bootstrap (cluster-resampling by patient ID)

| Metric | Point Estimate | 95% Patient Bootstrap CI |
| :--- | :---: | :---: |
| **ROC-AUC** | **0.9967** | [0.9941, 0.9989] |
| **Sensitivity / Recall** | **0.9799** | [0.9689, 0.9898] |
| **Specificity** | **0.9674** | [0.9428, 0.9900] |
| **Precision (PPV)** | **0.9905** | [0.9832, 0.9972] |
| **F1-Score** | **0.9852** | [0.9782, 0.9911] |

### 2. Confusion Matrix at Operating Cutoff (0.5672)
- **Source:** [`results/confusion_matrix.json`](file:///d:/mini%20project/results/confusion_matrix.json)

| | Predicted Normal ($\hat{y} = 0$) | Predicted Pneumonia ($\hat{y} = 1$) | Total Actual |
| :--- | :---: | :---: | :---: |
| **Actual Normal ($y = 0$)** | **208** (TN) | **7** (FP) | 215 |
| **Actual Pneumonia ($y = 1$)** | **15** (FN) | **731** (TP) | 746 |
| **Total Predicted** | 223 | 738 | **961** |

### 3. Etiological Subtype Breakdown
- **Source:** Computed from [`results/test_predictions.csv`](file:///d:/mini%20project/results/test_predictions.csv) at operating cutoff $0.5672$:
  - **Bacterial Pneumonia Recall:** $485 / 490 = \mathbf{98.98\%}$
  - **Viral Pneumonia Recall:** $246 / 256 = \mathbf{96.09\%}$
  - **Normal Specificity:** $208 / 215 = \mathbf{96.74\%}$
  - **Overall Accuracy:** $939 / 961 = \mathbf{97.71\%}$

### 4. Spatial Shortcut Audit (Statistical Baseline vs. DenseNet-121)
- **Sources:** [`results/shortcut_stats_baseline.json`](file:///d:/mini%20project/results/shortcut_stats_baseline.json), [`results/shortcut_audit.json`](file:///d:/mini%20project/results/shortcut_audit.json)
- Evaluates whether non-biological spatial markers (outer border ring containing scanner artifacts) allow classification above chance without thoracic anatomy:

| Model / Configuration | Input Region | Test ROC-AUC | Status |
| :--- | :--- | :---: | :--- |
| **Stats-LR Baseline (Whole Image)** | Full 224×224 (34 intensity stats) | 0.8624 | Evaluated |
| **Stats-LR Baseline (Border Ring)** | Outer 10% Border Ring Only (34 stats) | 0.8306 | Evaluated |
| **DenseNet-121 (Border Only)** | Outer 10% Ring (Interior Zeroed) | *Pending* | Pending Colab Run |
| **DenseNet-121 (Center Only)** | Interior Field (Border Zeroed) | *Pending* | Pending Colab Run |
| **DenseNet-121 (Full Image)** | Full Image (5% border crop + CLAHE) | **0.9967** [0.9941, 0.9989] | Evaluated |

---

## ⚠️ Limitations & Governance

1. **Pediatric Single-Source Cohort:**
   - The dataset consists exclusively of pediatric patients aged 1–5 years from Guangzhou Women and Children's Medical Center. Pediatric thoracic anatomy differs substantially from adult chest anatomy (e.g., cardiothoracic ratios, thymic shadows, rib orientation). Findings cannot be assumed to generalize to adult populations or other clinical demographics without transfer fine-tuning.
2. **Dual-Threshold Band Empty (`band_empty: true`):**
   - Validation threshold calibration against ROC curves targeting $\ge 95\%$ recall and $\ge 90\%$ specificity determined $T_{\text{low}} \ge T_{\text{high}}$ ($0.5672$). The model satisfies both operational constraints at a single cutoff. Consequently, no intermediate "Inconclusive / Referral" tier exists; triage operates as a single threshold binary referral system.
3. **Absence of External Multi-Center Clinical Validation:**
   - The model has been evaluated strictly on held-out internal test splits from the same acquisition site. It has not undergone external validation against multi-center cohorts (e.g., CheXpert, NIH ChestX-ray14) or real-time prospective clinical trials.
4. **Interpretability & Saliency Map Bounds:**
   - Grad-CAM++ visualizations reflect coarse $7 \times 7$ feature activation patterns upscaled via bilinear interpolation to $224 \times 224$. They indicate areas of associative model focus rather than precise anatomical lesion margins. Saliency maps are screening aids and must not replace formal radiologist review.

---

## 📌 Project Status

| Component | Status | Evidence / Artifact |
| :--- | :---: | :--- |
| Patient-Aware Master Splitting | **Done** | `data/patient_aware_splits.csv` (zero patient leakage across 5,856 images) |
| DenseNet-121 2-Stage Training | **Done** | `models/best_densenet.pth`, `models/best_densenet.json` (Val AUC 0.9959) |
| Operational Threshold Calibration | **Done** | `results/thresholds.json` ($T = 0.5672$, `band_empty: true`) |
| Test Partition One-Pass Evaluation | **Done** | `results/test_metrics.json` (Test AUC 0.9967, Recall 97.99%, Spec 96.74%) |
| Confusion Matrix & Subtype Analysis | **Done** | `results/confusion_matrix.json`, `results/test_predictions.csv` |
| Image Statistics Shortcut Baseline | **Done** | `results/shortcut_stats_baseline.json` (Whole: 0.8546, Border: 0.8285) |
| Grad-CAM++ Error & Correct Analysis | **Done** | `results/error_analysis/`, `results/gradcam_correct/` (16 correct overlays) |
| Clinical Dashboard Application | **Done** | `app/app.py`, `app/engine.py` (Streamlit interactive UI) |
| DenseNet-121 Masked Audits (Border/Center) | **Pending** | `notebooks/shortcut_audit_colab.ipynb` (Requires GPU execution on Colab) |
| External Multi-Center Cohort Validation | **Pending** | Requires external hospital imaging datasets |
