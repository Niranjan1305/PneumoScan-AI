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

## 🔬 Core Innovations & Engineering Highlights

1. **Strict Patient-Aware Splitting (0% Data Leakage):**
   - Automatically parsed patient identifiers from Kermany Mendeley filenames.
   - Guaranteed that no patient appears across Train, Validation, and Test partitions.
2. **Shortcut Learning Defense:**
   - Automated 5% border margin suppression to eliminate radiopaque corner markers ("PORTABLE", "AP", "L", "R").
   - Contrast Limited Adaptive Histogram Equalization (CLAHE) to standardize contrast across hospital scanners.
3. **Calibrated Three-Tier Triage ($T_{\text{low}}, T_{\text{high}}$):**
   - 🟢 **Normal** ($p < 0.25$): High-confidence negative.
   - 🟡 **Inconclusive / Refer** ($0.25 \le p \le 0.75$): Equivocal lung opacity flagged for priority specialist review.
   - 🔴 **Pneumonia Detected** ($p > 0.75$): Rule-in consolidation / infiltrate.
4. **Grad-CAM++ Explainability:**
   - Second-order gradient-weighted localization targeting DenseNet-121's `denseblock4`.
5. **Interactive Clinical Dashboard:**
   - Drag-and-drop before-and-after split comparison slider.
   - Sub-120ms CPU inference latency.
   - Support for standard image formats (JPEG, PNG) and medical DICOM (`.dcm`) files.

---

## 🚀 How to Run the Application

### Method 1: Double-click
Simply double-click `run_app.bat` in Windows Explorer.

### Method 2: PowerShell
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/app.py
```
Your browser will open `http://localhost:8501`.

---

## 🧪 Live Presentation Demo Instructions (For Viva)

1. Open the dashboard via `run_app.bat` or `streamlit run app/app.py`.
2. In the left sidebar under **"🧪 Live Presentation Demo Pack"**, choose any pre-loaded test case:
   - `DEMO_NORMAL_P171327.jpeg`: Demonstrates clean, bilateral aeration.
   - `DEMO_BACTERIA_P1514320.jpeg`: Demonstrates focal consolidation opacity.
   - `DEMO_VIRUS_P131422.jpeg`: Demonstrates diffuse interstitial opacities.
3. Slide the interactive divider back and forth to show the panel how **Grad-CAM++** highlights the exact lung pathology while ignoring bones and background markers.
4. Click **"Download Clinical Triage Report"** to export the structured audit summary.

---

## 📁 Repository Directory Structure

```text
d:\mini project\
├── app/
│   ├── app.py                     # Interactive Streamlit Web Dashboard
│   └── engine.py                  # Core inference, DICOM parsing & Grad-CAM++
├── data/
│   ├── chest_xray/                # Raw unzipped dataset
│   └── patient_aware_splits.csv   # Leakage-free master manifest
├── demo_samples/                  # 12 Curated demo images for live viva presentation
├── models/                        # Saved checkpoints, ROC curves, confusion matrices
├── scripts/
│   ├── split_data.py              # Patient ID parsing & GroupShuffleSplit
│   ├── train.py                   # PyTorch DenseNet training with Focal Loss
│   └── curate_demo_samples.py     # Demo sample extraction utility
├── run_app.bat                    # One-click Windows launcher
├── run_app.ps1                    # PowerShell launcher
└── requirements.txt               # Locked dependencies
```
