# Model Card: PneumoScan AI (Pediatric Pneumonia Decision Support)

Following the framework proposed by Mitchell et al. (2019), *Model Cards for Model Reporting*.

---

## 1. Model Details
- **Model Name:** PneumoScan AI (DenseNet-121 Backbone)
- **Model Version:** 1.0.0
- **Model Date:** November 2026
- **Architecture:** DenseNet-121 (Huang et al., 2017) with 6,955,906 trainable parameters, trained using a two-stage transfer learning schedule (classifier head training followed by full backbone fine-tuning).
- **Developers:** PneumoScan Research & Engineering Team.
- **License:** Open Academic / Research Use.
- **Contact:** Repository issues and discussions.
- **Framework:** PyTorch 2.5.1 with mixed-precision FP16 (CUDA 12.1).

---

## 2. Intended Use
- **Primary Intended Use:** Computer-aided triage and clinical decision support for screening pediatric chest radiographs for pulmonary consolidation indicative of pneumonia.
- **Intended Users:** Board-certified pediatric radiologists, general radiologists, and emergency triage clinicians reviewing pediatric pulmonary imaging.
- **Out-of-Scope Use Cases:**
  - Autonomous diagnosis or automated triage without clinician-in-the-loop sign-off.
  - Adult pulmonary screening (the model was trained exclusively on pediatric cohorts aged 1–5 years).
  - Out-of-hospital or unverified point-of-care mobile phone photo triage.
  - ICU bedside anteroposterior (AP) emergency radiograph evaluation without prior cross-institutional domain validation.

---

## 3. Factors and Demographics
- **Demographic Context:** Pediatric cohort aged 1–5 years admitted for suspected pulmonary infections at Guangzhou Women and Children’s Medical Center.
- **Pathological Variations:** Evaluated on bacterial lobar consolidations and viral interstitial bronchopneumonia manifestations against verified healthy normal controls.
- **Potential Confounders:** Scanner collimation edge markings, high pediatric pneumonia prevalence relative to general screening populations, and hospital-specific border artifacts.

---

## 4. Evaluation Data & Split Integrity
- **Source Cohort:** Pediatric Chest X-Ray Dataset (Kermany et al., 2018).
- **Splitting Strategy:** Patient-aware split strictly preventing data leakage across train, validation, and test partitions:
  - **Training Split:** 4,037 images (69.2%)
  - **Validation Split:** 858 images (14.7%) — used exclusively for model selection and threshold calibration.
  - **Test Split:** 961 images (16.5%) across 463 unique patients (746 Pneumonia, 215 Normal) — evaluated strictly ONCE.
- **Preprocessing Pipeline:**
  1. Standardized 5% margin border crop to mitigate collimator artifact shortcuts.
  2. Contrast-Limited Adaptive Histogram Equalization (CLAHE, `clipLimit=2.0`, `tileGridSize=(8,8)`).
  3. Spatial resizing to $224 \times 224$ pixels.
  4. Channel replication (1 to 3 channels) and ImageNet RGB normalization.

---

## 5. Decision Threshold Calibration
Thresholds were tuned strictly on the validation split (`results/thresholds.json`) targeting clinical safety guarantees of $\ge 95\%$ recall (sensitivity) and $\ge 90\%$ specificity:
- **Target Sensitivity:** $\ge 0.95$
- **Target Specificity:** $\ge 0.90$
- **Operating Cutoff ($T_{\text{operating}}$):** $0.5672$
- **Dual-Threshold Band Status:** `band_empty: true` ($T_{\text{low}} \ge T_{\text{high}}$). Because the validation ROC curve clears both criteria at a single cutoff, indeterminate referral tiers are empty, simplifying clinical triage into elevated versus low probability scores.

---

## 6. Quantitative Test Results
*All values reported below are computed from one single saved probability array across the held-out test split (961 images, 463 patients) as recorded in `results/test_metrics.json` and `results/confusion_matrix.json`.*

### Primary Performance Metrics (1,000 Patient-Level Bootstrap Replicates)
| Metric | Point Estimate | 95% Patient-Level Bootstrap CI |
| :--- | :---: | :---: |
| **ROC AUC** | **0.9967** | [0.9941, 0.9989] |
| **Sensitivity (Recall)** | **0.9799** | [0.9689, 0.9898] |
| **Specificity** | **0.9674** | [0.9428, 0.9900] |
| **Precision (PPV)** | **0.9905** | [0.9832, 0.9972] |
| **F1-Score** | **0.9852** | [0.9782, 0.9911] |

### Confusion Matrix at Operating Cutoff (0.5672)
| Actual \ Predicted | Predicted Normal (Low Score) | Predicted Pneumonia (Elevated Score) | Total |
| :--- | :---: | :---: | :---: |
| **Normal Control** | **208** (TN) | **7** (FP) | 215 |
| **Pneumonia** | **15** (FN) | **731** (TP) | 746 |
| **Total Triaged** | **223** (23.2%) | **738** (76.8%) | **961** |

### Etiological Subtype Breakdown
- **Bacterial Pneumonia Recall:** 98.98% (485 / 490; 5 false negatives)
- **Viral Pneumonia Recall:** 96.09% (246 / 256; 10 false negatives)
- **Normal Specificity:** 96.74% (208 / 215; 7 false positives)

---

## 7. Multi-Architecture Comparison Benchmark
*All models evaluated under identical conditions (seed 42, patient-aware split, test evaluated strictly once; metrics from `results/comparison.csv`):*

| Architecture | Parameters | CPU Latency (ms/img) | Operating Cutoff | Test ROC AUC [95% CI] | Sensitivity (Recall) [95% CI] | Specificity [95% CI] | Test F1-Score [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DenseNet-121** | 6,955,906 | 172.5 ms | 0.5672 | **0.9967** [0.9941, 0.9989] | 0.9799 [0.9689, 0.9898] | 0.9674 [0.9428, 0.9900] | 0.9852 [0.9782, 0.9911] |
| **Custom Small CNN** | **422,050** | **14.0 ms** | 0.2879 | 0.9886 [0.9817, 0.9942] | 0.9705 [0.9583, 0.9818] | 0.9070 [0.8685, 0.9442] | 0.9718 [0.9629, 0.9799] |
| **EfficientNet-B0** | 4,010,110 | 34.2 ms | 0.5251 | 0.9943 [0.9903, 0.9978] | 0.9732 [0.9606, 0.9838] | **0.9767** [0.9555, 0.9953] | 0.9831 [0.9761, 0.9895] |
| **ResNet-50** | 23,512,130 | 83.8 ms | 0.4229 | 0.9944 [0.9889, 0.9982] | **0.9879** [0.9792, 0.9948] | 0.9535 [0.9196, 0.9795] | **0.9873** [0.9808, 0.9929] |

### EfficientNet-B0 Single-Factor Ablation Study
*Measured from `results/ablations/ablation_summary.json` (Seed 42, 961 test images):*

| Variant | Loss Function | CLAHE | Val Cutoff | Test ROC AUC [95% CI] | Sensitivity [95% CI] | Specificity [95% CI] | Test F1-Score [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Focal + CLAHE)** | Focal ($\alpha=0.35, \gamma=2.0$) | Yes (`2.0`) | 0.5251 | 0.9943 [0.9903, 0.9978] | **0.9732** [0.9606, 0.9838] | **0.9767** [0.9555, 0.9953] | **0.9831** [0.9761, 0.9895] |
| **Arm 1 (Weighted BCE + CLAHE)** | Weighted BCE/CE | Yes (`2.0`) | 0.4894 | **0.9954** [0.9923, 0.9980] | 0.9638 [0.9486, 0.9769] | 0.9674 [0.9420, 0.9894] | 0.9769 [0.9685, 0.9843] |
| **Arm 2 (Focal + No CLAHE)** | Focal ($\alpha=0.35, \gamma=2.0$) | No (`0.0`) | 0.3962 | 0.9924 [0.9859, 0.9972] | 0.9718 [0.9571, 0.9836] | 0.9488 [0.9174, 0.9768] | 0.9784 [0.9699, 0.9862] |

*Takeaway:* Removing CLAHE lowers test specificity (0.9767 to 0.9488, raising false positives from 5 to 11), while Weighted BCE achieves higher ranking AUC (0.9954 vs. 0.9943, overlapping CIs) but lower operating-point recall (0.9638) and F1 (0.9769) than Focal Loss + CLAHE.

---

## 8. Dataset Shortcut Audit
To evaluate whether non-biological spatial markers or peripheral image regions can separate classes independently of the central lung field, spatial masking and statistical baseline audits were executed on the held-out test split (961 images, 463 patients) as recorded in `results/shortcut_stats_baseline.json` and `results/shortcut_audit.json`:

| Model & Spatial Input Condition | Cutoff | Test ROC AUC [95% CI] | Recall | Specificity | F1-Score | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Image-Stats Logistic Regression (Whole Image)** | — | 0.8624 | — | — | — | Evaluated (`C = 10000.0`) |
| **Image-Stats Logistic Regression (Outer 10% Border Ring)** | — | 0.8306 | — | — | — | Evaluated (`C = 1000.0`) |
| **DenseNet-121 (Border-Only Input, Interior Zeroed)** | 0.6665 | 0.9886 [0.9806, 0.9949] | 0.9692 | 0.9442 | 0.9764 | Completed |
| **DenseNet-121 (Center-Only Input, Outer Ring Zeroed)** | 0.5561 | 0.9958 [0.9926, 0.9984] | 0.9839 | 0.9581 | 0.9859 | Completed |
| **DenseNet-121 (Full Image with 5% Border Crop + CLAHE)** | 0.5672 | **0.9967** [0.9941, 0.9989] | 0.9799 | 0.9674 | 0.9852 | Evaluated |

*Summary of Measured Findings:* Center-only input (outer 10% border ring zeroed) achieves 0.9958 Test AUC [0.9926, 0.9984], closely matching full-image DenseNet-121 (0.9967 [0.9941, 0.9989]). However, both Stats-LR on the outer 10% border ring (0.8306 AUC) and DenseNet-121 trained exclusively on the outer 10% ring (0.9886 AUC [0.9806, 0.9949]) remain strongly above chance, indicating that peripheral/acquisition signals persist outside the central 80% crop window and must be accounted for in external clinical validation.

---

## 9. PneumoScan AI v2.0 (Adult RSNA Cohort, Quantitative Grad-CAM++ Localization & Clinical Capabilities)
*Measured from `results/v2/rsna_dataset_summary.json`, `results/v2/unified_thresholds.json`, `results/v2/domain_shift_summary.json`, and `results/v2/gradcam_localization_metrics.json`:*

- **Dual-Cohort Adult Expansion:** Incorporates `25,408` adult (`>= 18y`) RSNA chest radiographs (`17,785` train / `3,811` val / `3,812` test; `0` pediatric overlap) alongside the Kermany pediatric dataset (`data/unified_splits.csv`), retaining cohort-calibrated thresholds (`Adult >=18y`: `T_low=0.2226`, `T_high=0.4338`; `Pediatric <18y`: single cutoff `0.4705`; `Unified Overall`: `T_low=0.2579`, `T_high=0.4306`).
- **Cross-Age Domain Shift Benchmark:**
  - *V1 Pediatric-Only Zero-Shot on Adult Test (3,812 images):* ROC-AUC **0.7861** `[0.7704, 0.8023]`, Recall **0.9645** `[0.9524, 0.9766]`, Specificity **0.3113** `[0.2938, 0.3287]`.
  - *V2 Unified DenseNet-121 on Adult Test (3,812 images):* ROC-AUC **0.8560** `[0.8432, 0.8693]` (**+0.0699**), Specificity **0.8925** `[0.8817, 0.9035]` (**+58.12%**), Recall at $T_{\text{high}}$ **0.5841** `[0.5528, 0.6170]`, Indeterminate Band **36.02%**.
  - *V2 Unified DenseNet-121 on Pediatric Test (961 images):* ROC-AUC **0.9941** `[0.9900, 0.9977]` (`-0.0026`), Recall **0.9839**, Specificity **0.9442**.
  - *V2 Unified DenseNet-121 Combined Test (4,773 images / 4,275 patients):* ROC-AUC **0.9235** `[0.9145, 0.9317]`, Recall **0.7761**, Specificity **0.8929**.
- **Quantitative Grad-CAM++ Localization (844 Positive Adult Test Cases, 1,335 GT Boxes):**
  - *Pointing Game Strict Accuracy:* `21.09%` (`178/844`) -> **`40.05%`** (`338/844`, **+18.96%**).
  - *Pointing Game 15px Tolerance:* `24.05%` (`203/844`) -> **`44.19%`** (`373/844`, **+20.14%**).
  - *Mean Heatmap IoU:* `0.0842` -> **`0.1008`** at `0.50` threshold (`+0.0166`); `0.0534` -> **`0.0667`** at `0.65` threshold (`+0.0133`).
- **Clinical Inference Capabilities:** Supports `.dcm` ingestion (`apply_voi_lut` + `MONOCHROME1` inversion, PHI stripping), `PatientAge`-routed cohort thresholds, 5-pass TTA epistemic uncertainty (`mean ± std`, 95% interval, confidence tier), 6-zone lung activation quantification, structured preliminary notes, and priority-sorted batch triage (`POST /predict-batch`).

---

## 10. PneumoScan AI v3.0 (Calibration, Fairness, ONNX FP32 & External NIH Confounder Audit)
*Measured strictly from `models/v3/calibration_params.json`, `results/v3/calibration_and_fairness.json`, `results/v3/onnx_benchmark.json`, and `results/v3/nih_confounder_audit.json`:*

- **L-BFGS Temperature Scaling Calibration:** Temperatures fitted strictly on `val` (`T_adult=0.526498`, `T_pediatric=0.355794`, `T_overall=0.507238`) cut 15-bin Combined Test (`n=4,773`) ECE from `0.0881` to **`0.0163`** (`-0.0718`, Brier `0.1086` -> **`0.0988`**), Adult Test (`n=3,812`) ECE `0.0885` -> **`0.0177`**, and Pediatric Test (`n=961`) ECE `0.0971` -> **`0.0147`**.
- **Adult Fairness & Subgroup Parity (`n=3,812`):** Clean `Normal` specificity **0.9951** (`0.49%` FPR) vs. `No Lung Opacity / Not Normal` FPR `0.1801`; `PA` view AUC `0.8074` (`Recall=0.2073`, `Spec=0.9705`) vs. `AP` view AUC `0.8034` (`Recall=0.6959`, `Spec=0.7537`); `60+` age AUC `0.8132` (`Recall=0.4692`) vs. `18–39` AUC `0.8753` (`Recall=0.6423`).
- **ONNX Runtime Benchmark (`OMP_NUM_THREADS=4`):** Opset-17 ONNX FP32 achieves **3.44x** speedup on `densenet_unified` (`71.67 ms -> 20.83 ms`, Combined AUC `0.9235`, `max_abs_prob_drift = 4e-6`) and **3.98x** speedup on `efficientnet_b0` (`27.32 ms -> 6.87 ms`, Pediatric AUC `0.9943`, `max_abs_prob_drift = 5.4e-5`). Dynamic `QUInt8` quantization is rejected in serving runtime due to severe AUC collapse (`0.6407` / `0.5247`).
- **External NIH ChestX-ray14 Stress Test (`5,313` Adult Scans):** Pneumonia vs. `No Finding` ROC-AUC **0.7765**; clean `No Finding` rule-in specificity **92.55%** (`7.45%` FP); top airspace mimics: `Consolidation` (`41.21%` FP), `Edema` (`41.05%` FP), `Infiltration` (`28.99%` FP), `Effusion` (`26.19%` FP).

---

## 11. Ethical Considerations & Operational Guardrails
1. **Model output, requires radiologist review:** PneumoScan AI is an auxiliary screening aid. It is not approved as an independent diagnostic medical device.
2. **Pediatric Generalizability:** The dataset originates from a single pediatric referral center in southern China. Pre-clinical validation across international and community healthcare systems is mandatory before widespread deployment.
3. **Grad-CAM++ Interpretability:** Saliency maps visualize convolutional gradient magnitudes. They indicate model attention, not tissue histology or bacterial etiologies.
4. **False Negative Awareness:** 15 false negative cases occurred at the operating cutoff, primarily involving diffuse, low-contrast viral opacities. Routine radiologist over-reading remains indispensable.
