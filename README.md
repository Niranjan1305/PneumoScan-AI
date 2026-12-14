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

### Step 5: Launch User Interfaces & APIs

#### Option A: Streamlit Diagnostic Dashboard (Legacy / Clinical Prototype)
```powershell
.\run_app.bat
# Or manually:
streamlit run app/app.py
```
Starts at `http://localhost:8501`.

#### Option B: PACS Radiology Workstation Frontend & FastAPI Backend
```powershell
# Terminal 1 - FastAPI Backend:
.venv\Scripts\uvicorn.exe app.backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 - React PACS Workstation Frontend:
cd app/frontend
npm run preview
# (Or npm run dev for development)
```
Starts at `http://localhost:5173`, providing a dark-PACS / Daylight radiology workstation with `Split` / `Compare` / `Overlay` / `Heatmap` / `Raw` Grad-CAM++ inspection views, PACS `W/L` and invert windowing, `.dcm` VOI LUT ingestion (PHI stripped), age-cohort routing, 5-pass TTA uncertainty, 6-zone lung localization, `Batch` worklist triage, SQLite clinician sign-off (`POST /feedback`), printable triage summaries (`Model output, requires radiologist review`), and live calibration/fairness/ONNX benchmark views backed strictly by `GET /metrics`.

![PneumoScan AI v3.0 PACS Radiology Workstation](results/v3/ui_pacs_workstation_v3.png)

#### Option C: Production Docker & Weight Mounting Notes
```bash
docker compose up --build
```
Builds the CPU container and serves the FastAPI backend (`8000`) and Vite frontend (`5173`).

> [!IMPORTANT]
> **Deployment Weight Mounting:** Binary model weights (`models/best_*.pth`, `models/v2/densenet_unified.pth`, and exported ONNX graphs `models/v3/*.onnx`) as well as raw datasets and `data/clinical_audit.db` are intentionally `.gitignore`d. When deploying from a clean git checkout (cloud VM, Kubernetes, or CI/CD runner), mount or copy the trained `models/` directory into `/app/models` inside the backend container (whereas local builds copy your workspace `models/` via `COPY models /app/models` in `Dockerfile`), and ensure `onnxruntime` is installed alongside `requirements-backend.txt` if enabling ONNX FP32 acceleration. Model output, requires radiologist review.

---

## 📊 Measured Results (Strictly from `results/*.json` & `results/comparison.csv`)

All quantitative metrics reported below are loaded directly from verifiable JSON and CSV records generated on the held-out test partition (`split == 'test'`). In accordance with project governance standards, no numbers are estimated, extrapolated, or hardcoded.

### 1. Multi-Architecture Benchmark Comparison
- **Source:** [`results/comparison.csv`](file:///d:/mini%20project/results/comparison.csv)
- **Evaluation:** Evaluated on the held-out test split (961 images, 463 unique patients) under identical split definitions (Seed 42).
- **Latency:** Benchmarked on CPU (batch size 1, 50 iterations).

| Architecture | Parameters | CPU Latency | Operating Cutoff | Test ROC-AUC [95% CI] | Sensitivity (Recall) [95% CI] | Specificity [95% CI] | F1-Score [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet-121** | 6,955,906 | 172.5 ms | 0.5672 | **0.9967** [0.9941, 0.9989] | 0.9799 [0.9689, 0.9898] | 0.9674 [0.9428, 0.9900] | 0.9852 [0.9782, 0.9911] |
| **Custom Small CNN** | **422,050** | **14.0 ms** | 0.2879 | 0.9886 [0.9817, 0.9942] | 0.9705 [0.9583, 0.9818] | 0.9070 [0.8685, 0.9442] | 0.9718 [0.9629, 0.9799] |
| **EfficientNet-B0** | 4,010,110 | 34.2 ms | 0.5251 | 0.9943 [0.9903, 0.9978] | 0.9732 [0.9606, 0.9838] | **0.9767** [0.9555, 0.9953] | 0.9831 [0.9761, 0.9895] |
| **ResNet-50** | 23,512,130 | 83.8 ms | 0.4229 | 0.9944 [0.9889, 0.9982] | **0.9879** [0.9792, 0.9948] | 0.9535 [0.9196, 0.9795] | **0.9873** [0.9808, 0.9929] |

### 2. Primary Production Model Metrics (DenseNet-121)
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

### 3. Confusion Matrix at Operating Cutoff (0.5672)
- **Source:** [`results/confusion_matrix.json`](file:///d:/mini%20project/results/confusion_matrix.json)

| | Predicted Normal ($\hat{y} = 0$) | Predicted Pneumonia ($\hat{y} = 1$) | Total Actual |
| :--- | :---: | :---: | :---: |
| **Actual Normal ($y = 0$)** | **208** (TN) | **7** (FP) | 215 |
| **Actual Pneumonia ($y = 1$)** | **15** (FN) | **731** (TP) | 746 |
| **Total Predicted** | 223 | 738 | **961** |

### 4. Etiological Subtype Breakdown
- **Source:** Computed from [`results/test_predictions.csv`](file:///d:/mini%20project/results/test_predictions.csv) at operating cutoff $0.5672$:
  - **Bacterial Pneumonia Recall:** $485 / 490 = \mathbf{98.98\%}$
  - **Viral Pneumonia Recall:** $246 / 256 = \mathbf{96.09\%}$
  - **Normal Specificity:** $208 / 215 = \mathbf{96.74\%}$
  - **Overall Accuracy:** $939 / 961 = \mathbf{97.71\%}$

### 5. Spatial Shortcut Audit (Statistical Baseline vs. DenseNet-121)
- **Sources:** [`results/shortcut_stats_baseline.json`](file:///d:/mini%20project/results/shortcut_stats_baseline.json), [`results/shortcut_audit.json`](file:///d:/mini%20project/results/shortcut_audit.json), [`results/shortcut_audit_auc_comparison.png`](file:///d:/mini%20project/results/shortcut_audit_auc_comparison.png)
- Evaluates performance across whole-image statistics, outer 10% border ring, interior center field, and full-image DenseNet-121:

| Model / Configuration | Input Region | Cutoff | Test ROC-AUC [95% CI] | Recall | Specificity | F1-Score | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stats-LR Baseline (Whole Image)** | Full 224×224 (34 intensity stats) | — | 0.8624 | — | — | — | Evaluated |
| **Stats-LR Baseline (Border Ring)** | Outer 10% Border Ring Only (34 stats) | — | 0.8306 | — | — | — | Evaluated |
| **DenseNet-121 (Border Only)** | Outer 10% Ring (Interior Zeroed) | 0.6665 | 0.9886 [0.9806, 0.9949] | 0.9692 | 0.9442 | 0.9764 | Completed |
| **DenseNet-121 (Center Only)** | Interior Field (Border Zeroed) | 0.5561 | 0.9958 [0.9926, 0.9984] | 0.9839 | 0.9581 | 0.9859 | Completed |
| **DenseNet-121 (Full Image)** | Full Image (5% border crop + CLAHE) | 0.5672 | **0.9967** [0.9941, 0.9989] | 0.9799 | 0.9674 | 0.9852 | Evaluated |

### 6. EfficientNet-B0 Ablation Study (Loss Function & CLAHE)
- **Source:** [`results/ablations/ablation_summary.json`](file:///d:/mini%20project/results/ablations/ablation_summary.json), [`results/ablations/ablation_summary.csv`](file:///d:/mini%20project/results/ablations/ablation_summary.csv)
- Single-factor ablations against the `EfficientNet-B0` baseline (`Focal Loss + CLAHE`, Seed 42, evaluated once on the 961-image test split):

| Variant | Loss Function | CLAHE | Val Cutoff | Test ROC-AUC [95% CI] | Sensitivity (Recall) [95% CI] | Specificity [95% CI] | F1-Score [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Focal + CLAHE)** | Focal ($\alpha=0.35, \gamma=2.0$) | Yes (`2.0`) | 0.5251 | 0.9943 [0.9903, 0.9978] | **0.9732** [0.9606, 0.9838] | **0.9767** [0.9555, 0.9953] | **0.9831** [0.9761, 0.9895] |
| **Arm 1 (Weighted BCE + CLAHE)** | Weighted BCE/CE (`w0=1.0, w1=0.3802`) | Yes (`2.0`) | 0.4894 | **0.9954** [0.9923, 0.9980] | 0.9638 [0.9486, 0.9769] | 0.9674 [0.9420, 0.9894] | 0.9769 [0.9685, 0.9843] |
| **Arm 2 (Focal + No CLAHE)** | Focal ($\alpha=0.35, \gamma=2.0$) | No (`0.0`) | 0.3962 | 0.9924 [0.9859, 0.9972] | 0.9718 [0.9571, 0.9836] | 0.9488 [0.9174, 0.9768] | 0.9784 [0.9699, 0.9862] |

*Takeaway:* Switching to Weighted BCE yields a comparable Test ROC-AUC (0.9954 vs. 0.9943, overlapping CIs) with lower operating-point Recall (0.9638 vs. 0.9732) and Specificity (0.9674 vs. 0.9767). Removing CLAHE reduces Test ROC-AUC (0.9924) and drops Specificity to 0.9488 (false positives increase from 5 to 11), supporting Focal Loss + CLAHE as the best-calibrated configuration.

---

## 🚀 PneumoScan AI v2.0 (Adult RSNA Cohort, Quantitative Grad-CAM++ Localization & Clinical Capabilities)

- **Adult RSNA Cohort Integration ([`results/v2/rsna_dataset_summary.json`](file:///d:/mini%20project/results/v2/rsna_dataset_summary.json)):** Filtered `25,408` adult (`>= 18y`, mean age `48.79y`; `1,276` pediatric records excluded) RSNA radiographs (`17,785` train / `3,811` val / `3,812` test, `0` patient overlap), including `844` positive adult test cases with `1,335` radiologist bounding boxes.
- **Cross-Age Domain Shift & Unified Dual-Cohort Performance ([`results/v2/domain_shift_summary.json`](file:///d:/mini%20project/results/v2/domain_shift_summary.json), [`results/v2/unified_thresholds.json`](file:///d:/mini%20project/results/v2/unified_thresholds.json)):**

| Model | Test Cohort | Cutoff / Band | ROC-AUC [95% CI] | Recall [95% CI] | Specificity [95% CI] | Inconclusive % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **V1 Pediatric-Only** | Pediatric Test (961) | 0.5672 | **0.9967** [0.9941, 0.9989] | 0.9799 [0.9689, 0.9898] | 0.9674 [0.9428, 0.9900] | 0.0% |
| **V1 Pediatric-Only** | Adult RSNA Test (3,812) | 0.5672 | 0.7861 [0.7704, 0.8023] | 0.9645 [0.9524, 0.9766] | 0.3113 [0.2938, 0.3287] | 0.0% |
| **V2 Unified DenseNet-121** | Pediatric Test (961) | 0.4705 | 0.9941 [0.9900, 0.9977] | **0.9839** [0.9741, 0.9921] | 0.9442 [0.9112, 0.9730] | 0.0% |
| **V2 Unified DenseNet-121** | Adult RSNA Test (3,812) | 0.2226–0.4338 | **0.8560** [0.8432, 0.8693] | 0.5841 [0.5528, 0.6170] | **0.8925** [0.8817, 0.9035] | 36.02% |
| **V2 Unified DenseNet-121** | Combined Test (4,773) | 0.2579–0.4306 | **0.9235** [0.9145, 0.9317] | 0.7761 [0.7490, 0.8005] | **0.8929** [0.8825, 0.9037] | 23.17% |

*Measured Dual-Cohort Gains:* Adult Test ROC-AUC improves by **+0.0699** (`0.7861` -> `0.8560`) and Adult Specificity at $T_{\text{high}}$ improves by **+58.12%** (`31.13%` -> `89.25%`), while Pediatric Test AUC shifts by `-0.0026`.

- **Quantitative Grad-CAM++ Localization ([`results/v2/gradcam_localization_metrics.json`](file:///d:/mini%20project/results/v2/gradcam_localization_metrics.json), [`results/v2/gradcam_localization_samples.png`](file:///d:/mini%20project/results/v2/gradcam_localization_samples.png)):** Evaluated on all `844` bounding-box-annotated positive adult test cases (`1,335` ground-truth boxes):
  - **Pointing Game Strict Accuracy:** `21.09%` (`178/844`, V1 Zero-Shot) -> **`40.05%`** (`338/844`, V2 Unified, **+18.96%**)
  - **Pointing Game 15px Tolerance:** `24.05%` (`203/844`, V1 Zero-Shot) -> **`44.19%`** (`373/844`, V2 Unified, **+20.14%**)
  - **Mean Heatmap IoU ($\tau=0.50$ / $\tau=0.65$):** `0.0842` -> **`0.1008`** (`+0.0166`) and `0.0534` -> **`0.0667`** (`+0.0133`)
- **Clinical Backend & UI Upgrade (`v2.0.0`):** Multi-model registry (`GET /models` serving `densenet_unified`, `densenet121`, `efficientnet_b0`, `resnet50`, `custom_cnn`), DICOM (`.dcm`) VOI LUT + `MONOCHROME1` ingestion with PHI stripping, age-routed cohort thresholds, 5-pass TTA epistemic uncertainty (`mean ± std`, 95% CI, confidence tier), 6-zone anatomical lung localization, structured preliminary screening notes, and up to 20-scan priority batch triage (`POST /predict-batch`). **Model output, requires radiologist review.**

---

## 🛡️ PneumoScan AI v3.0 (Calibration, Subgroup Fairness, ONNX FP32 & External NIH Confounder Stress Test)

- **L-BFGS Temperature Scaling ([`models/v3/calibration_params.json`](file:///d:/mini%20project/models/v3/calibration_params.json), [`results/v3/calibration_and_fairness.json`](file:///d:/mini%20project/results/v3/calibration_and_fairness.json), [`results/v3/reliability_diagram.png`](file:///d:/mini%20project/results/v3/reliability_diagram.png)):**
  - Temperatures fitted strictly on `split == 'val'`: `T_adult = 0.526498`, `T_pediatric = 0.355794`, `T_overall = 0.507238` (mapped adult cutoffs: `T_low = 0.0851`, `T_high = 0.3762`; pediatric cutoff: `0.4177`).
  - **Combined Test (`n=4,773`):** 15-bin ECE improves `0.0881` -> **`0.0163`** (`-0.0718`), Brier `0.1086` -> **`0.0988`**, NLL `0.3577` -> **`0.3132`**.
  - **Adult Test (`n=3,812`):** ECE `0.0885` -> **`0.0177`** (`-0.0708`), Brier `0.1276` -> **`0.1183`**.
  - **Pediatric Test (`n=961`):** ECE `0.0971` -> **`0.0147`** (`-0.0824`), Brier `0.0332` -> **`0.0215`**.
- **Adult Subgroup Fairness & Confounder Analysis ([`results/v3/calibration_and_fairness.json`](file:///d:/mini%20project/results/v3/calibration_and_fairness.json)):**
  - *RSNA Detailed Classes:* Clean `Normal` specificity **0.9951** (`6/1,230` FP, `0.49%` FPR), vs. `No Lung Opacity / Not Normal` specificity `0.8199` (`313/1,738` FP, `18.01%` FPR), confirming `313/319` (`98.1%`) of adult false positives occur on non-pneumonia thoracic abnormalities.
  - *Projection View Parity:* `PA` (`n=2,093`, AUC `0.8074`, Recall `0.2073`, Specificity `0.9705`, ECE `0.0224`) vs. `AP` (`n=1,719`, AUC `0.8034`, Recall `0.6959`, Specificity `0.7537`, ECE `0.0381`).
  - *Sex & Age Parity:* Female AUC `0.8706` vs. Male AUC `0.8442`; Age `18–39` AUC `0.8753` (`Recall=0.6423`), `40–59` AUC `0.8657` (`Recall=0.6072`), `60+` AUC `0.8132` (`Recall=0.4692`).
- **ONNX FP32 vs. Dynamic INT8 CPU Benchmark ([`results/v3/onnx_benchmark.json`](file:///d:/mini%20project/results/v3/onnx_benchmark.json)):**
  - *DenseNet Unified (`OMP_NUM_THREADS=4`):* ONNX FP32 (`26.91 MB`) cuts single-scan P50 latency `71.67 ms` -> **`20.83 ms`** (**3.44x speedup**), 5-pass TTA P50 `262.07 ms` -> **`119.94 ms`** (**2.19x**), Combined Test AUC **0.9235** (`max_abs_prob_drift = 4e-6`).
  - *EfficientNet-B0:* ONNX FP32 (`15.27 MB`) cuts single-scan P50 `27.32 ms` -> **`6.87 ms`** (**3.98x speedup**), 5-pass TTA P50 `115.27 ms` -> **`43.34 ms`** (**2.66x**), Pediatric Test AUC **0.9943** (`max_abs_prob_drift = 5.4e-5`).
  - *Safety Block on Uncalibrated Dynamic INT8:* Despite compressing disks to `7.47 MB` / `4.11 MB`, dynamic `QUInt8` degrades Test AUC to `0.6407` / `0.5247` (`max_abs_prob_drift >= 0.94`) and runs slower on x86 CPU (`50.58 ms` / `36.54 ms`), so INT8 is blocked in serving runtime.
- **External NIH ChestX-ray14 Stress Test ([`results/v3/nih_confounder_audit.json`](file:///d:/mini%20project/results/v3/nih_confounder_audit.json), [`results/v3/nih_confounder_rates.png`](file:///d:/mini%20project/results/v3/nih_confounder_rates.png)):**
  - Evaluated zero-shot across `5,313` adult NIH scans (`293` pediatric excluded) with `T_adult = 0.526498`: External Pneumonia vs. `No Finding` ROC-AUC **0.7765** (`0.7016` vs. all non-pneumonia).
  - Clean `No Finding` (`n=2,886`) rule-in specificity **92.55%** (`7.45%` FP at calibrated `T_high`), rule-out specificity **68.75%** (`23.80%` gray-zone referral); true `Pneumonia` (`n=55`) flagged-or-uncertain sensitivity **69.09%**. Highest false-positive confounders: `Consolidation` (`41.21%`), `Edema` (`41.05%`), `Infiltration` (`28.99%`), `Effusion` (`26.19%`).
- **V3 API & Clinical Audit Telemetry:** Added `runtime="onnx"` FP32 acceleration, temperature-scaled probabilities (`calibrated_probability`, `raw_probability`, `temperature_applied`), clinician feedback endpoints (`POST /feedback`, `GET /feedback/summary` persisted to `data/clinical_audit.db`), and printable clinical triage summaries. **Model output, requires radiologist review.**

---

## 📄 Model Card
For comprehensive model documentation adhering to Mitchell et al. (2019), see [MODEL_CARD.md](file:///d:/mini%20project/MODEL_CARD.md).

---

## ⚠️ Limitations & Governance

1. **Pediatric Single-Source Cohort:**
   - The dataset consists exclusively of pediatric patients aged 1–5 years from Guangzhou Women and Children's Medical Center. Pediatric thoracic anatomy differs substantially from adult chest anatomy (e.g., cardiothoracic ratios, thymic shadows, rib orientation). Findings cannot be assumed to generalize to adult populations or other clinical demographics without transfer fine-tuning.
2. **Dual-Threshold Band Empty (`band_empty: true`):**
   - Validation threshold calibration against ROC curves targeting $\ge 95\%$ recall and $\ge 90\%$ specificity determined $T_{\text{low}} \ge T_{\text{high}}$ ($0.5672$). The model satisfies both operational constraints at a single cutoff. Consequently, no intermediate "Inconclusive / Referral" tier exists; triage operates as a single threshold binary referral system.
3. **Absence of External Multi-Center Clinical Validation:**
   - The model has been evaluated strictly on held-out internal test splits from the same acquisition site. It has not undergone external validation against multi-center cohorts (e.g., CheXpert, NIH ChestX-ray14) or real-time prospective clinical trials.
4. **Interpretability & Saliency Map Bounds:**
   - Grad-CAM++ visualizations reflect coarse $7 \times 7$ feature activation patterns upscaled via bilinear interpolation to $224 \times 224$. They indicate areas of associative model focus rather than precise anatomical lesion margins. **Model output, requires radiologist review** — screening aid only; not for autonomous diagnosis.

---

## 📌 Project Status

| Component | Status | Evidence / Artifact |
| :--- | :---: | :--- |
| Patient-Aware Master Splitting | **Done** | `data/patient_aware_splits.csv` (zero patient leakage across 5,856 images) |
| DenseNet-121 2-Stage Training | **Done** | `models/best_densenet.pth`, `models/best_densenet.json` (Val AUC 0.9959) |
| Operational Threshold Calibration | **Done** | `results/thresholds.json` ($T = 0.5672$, `band_empty: true`) |
| Test Partition One-Pass Evaluation | **Done** | `results/test_metrics.json` (Test AUC 0.9967, Recall 97.99%, Spec 96.74%) |
| Confusion Matrix & Subtype Analysis | **Done** | `results/confusion_matrix.json`, `results/test_predictions.csv` |
| Image Statistics Shortcut Baseline | **Done** | `results/shortcut_stats_baseline.json` (Whole: 0.8624, Border: 0.8306) |
| Multi-Architecture Comparison | **Done** | `results/comparison.csv`, `results/model_comparison.png` (DenseNet, CNN, EfficientNet, ResNet) |
| Grad-CAM++ Saliency Maps & Analysis | **Done** | `results/error_analysis/`, `results/gradcam_correct/` (16 correct overlays) |
| Streamlit Clinical Dashboard | **Done** | `app/app.py`, `app/engine.py` (Streamlit interactive UI) |
| FastAPI REST Inference Service | **Done** | `app/backend/main.py`, `app/backend/audit_db.py`, `tests/test_backend.py` (V3 ONNX FP32 + calibration + SQLite audit) |
| PACS Radiology Workstation Frontend | **Done** | `app/frontend/`, [results/v3/ui_pacs_workstation_v3.png](results/v3/ui_pacs_workstation_v3.png) (Dark/Daylight PACS UI, interactive Grad-CAM++, batch triage, V3 benchmarks) |
| Docker Containerization | **Done** | `Dockerfile`, `docker-compose.yml`, `requirements-backend.txt` |
| CI/CD Pipeline Automation | **Done** | `.github/workflows/ci.yml` (Lint, compile, pytest, Docker dry-run) |
| Model Reporting Standardization | **Done** | `MODEL_CARD.md` (Following Mitchell et al. 2019 guidelines) |
| DenseNet-121 Masked Audits (Border/Center) | **Done** | `results/shortcut_audit.json` (Border-only AUC: 0.9886, Center-only AUC: 0.9958) |
| EfficientNet-B0 Ablations (Loss & CLAHE) | **Done** | `results/ablations/ablation_summary.json` (Weighted BCE AUC: 0.9954, No-CLAHE AUC: 0.9924) |
| External Multi-Center Cohort Validation | **Done** | `results/v3/nih_confounder_audit.json` (`5,313` adult NIH CXRs, Clean Spec `92.55%`, AUC `0.7765`) |
