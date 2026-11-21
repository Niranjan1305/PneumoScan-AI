import json
import os
import sys
import time
from PIL import Image
import streamlit as st
from streamlit_image_comparison import image_comparison

# Add current directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from engine import PneumoScanEngine

st.set_page_config(
    page_title="PneumoScan AI | Clinical Decision Support",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main { background-color: #0b0f19; color: #e2e8f0; }
    .stAlert { border-radius: 10px; }
    div[data-testid="stMetricValue"] { font-size: 1.8rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


# Helper function to load computed metrics strictly from results/
def load_results_json(filepath):
  if os.path.exists(filepath):
    try:
      with open(filepath, "r") as f:
        return json.load(f)
    except Exception:
      return None
  return None


thresholds_data = load_results_json("results/thresholds.json")
test_metrics_data = load_results_json("results/test_metrics.json")
latency_data = load_results_json("results/latency_benchmark.json")

# ----------------- SIDEBAR -----------------
with st.sidebar:
  st.image("https://img.icons8.com/fluency/96/lungs.png", width=70)
  st.title("PneumoScan AI")
  st.caption("Dept. of Computer Science & Engineering\nRNS Institute of Technology, Bengaluru")
  st.markdown("---")

  st.subheader("⚙️ System Status")

  if thresholds_data:
    st.success("Tuned Thresholds: Loaded from results/thresholds.json")
    t_low_default = float(thresholds_data["t_low"])
    t_high_default = float(thresholds_data["t_high"])
    st.caption(f"Val ROC-AUC: {thresholds_data.get('val_roc_auc', 'N/A')}")
  else:
    st.warning("results/thresholds.json not found.\nUsing fallback [0.25, 0.75]. Run scripts/tune_thresholds.py.")
    t_low_default = 0.25
    t_high_default = 0.75

  st.markdown("**Dual-Threshold Band**")
  t_low = st.slider(
      "T_low (Rule-out Normal)",
      0.01,
      0.49,
      t_low_default,
      0.01,
      help="Scores below this threshold are triaged as Normal.",
  )
  t_high = st.slider(
      "T_high (Rule-in Pneumonia)",
      0.51,
      0.99,
      t_high_default,
      0.01,
      help="Scores above this threshold are triaged as Pneumonia.",
  )

  st.markdown("---")
  st.subheader("🧪 Live Presentation Demo Pack")
  demo_dir = "demo_samples"
  demo_files = []
  if os.path.exists(demo_dir):
    demo_files = [f for f in os.listdir(demo_dir) if f.endswith((".jpeg", ".jpg", ".png", ".dcm"))]

  selected_demo = st.selectbox(
      "Load Pre-verified Test X-Ray",
      ["None (Upload Manually)"] + demo_files,
      index=0,
  )

  st.markdown("---")
  st.caption("🛡️ **SDG Alignment:**\n- SDG 3: Good Health & Well-being\n- SDG 10: Reduced Inequalities")
  st.caption("👥 **Project Team:** Niranjan M, Medha R Sindhe, Pranava Swaroop Mahesh, Manith S Shetty\n**Internal Guide:** Ms. Poornima H M")


# ----------------- INITIALIZE ENGINE -----------------
@st.cache_resource
def load_engine():
  return PneumoScanEngine(config_path="configs/densenet121.yaml")


engine = load_engine()
engine.t_low = t_low
engine.t_high = t_high

# ----------------- MAIN VIEW -----------------
col_title, col_stat = st.columns([3, 1])
with col_title:
  st.title("🫁 PneumoScan AI: Explainable Chest X-Ray Triage")
  st.write("Lightweight, explainable deep learning screening aid detecting pneumonia opacities and localizing pathology via Grad-CAM++.")
with col_stat:
  if latency_data:
    st.markdown(
        f"""
        <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255,255,255,0.1); padding: 12px; border-radius: 10px; text-align: center;">
            <span style="font-size: 0.85rem; color: #94a3b8;">Mean CPU Latency (from results/)</span><br>
            <span style="font-size: 1.4rem; font-weight: 700; color: #38bdf8;">{latency_data['mean_ms']} ms</span>
            <span style="font-size: 0.75rem; color: #4ade80;">({latency_data['throughput_fps']} FPS)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
  else:
    st.markdown(
        """
        <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255,255,255,0.1); padding: 12px; border-radius: 10px; text-align: center;">
            <span style="font-size: 0.85rem; color: #94a3b8;">CPU Benchmark</span><br>
            <span style="font-size: 0.95rem; font-weight: 500; color: #f59e0b;">Not computed yet</span><br>
            <span style="font-size: 0.75rem; color: #94a3b8;">Run scripts/evaluate.py</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.warning("⚠️ **ASSISTIVE SCREENING AID:** This system is designed as a second-opinion triage filter for rural and resource-constrained clinics. It is not an automated replacement for a licensed radiologist's formal diagnosis.")

# Upload Area
file_bytes = None
filename = ""
is_dicom = False

if selected_demo != "None (Upload Manually)" and demo_files:
  demo_path = os.path.join(demo_dir, selected_demo)
  with open(demo_path, "rb") as f:
    file_bytes = f.read()
  filename = selected_demo
  st.info(f"Loaded demo image: **{selected_demo}**")
else:
  uploaded_file = st.file_uploader(
      "Upload Frontal Chest Radiograph (DICOM .dcm, JPEG, or PNG)",
      type=["dcm", "jpeg", "jpg", "png"],
  )
  if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    filename = uploaded_file.name
    is_dicom = filename.endswith(".dcm")

if file_bytes is not None:
  t0 = time.perf_counter()
  with st.spinner("Analyzing lung parenchyma and generating Grad-CAM++ feature weights..."):
    results = engine.predict(file_bytes, is_dicom=is_dicom)
  run_latency_ms = (time.perf_counter() - t0) * 1000.0

  st.markdown("---")

  # Triage Result Row
  res_col1, res_col2, res_col3 = st.columns([1.5, 1, 1])
  with res_col1:
    st.markdown(
        f"""
            <div style="background: {results['color']}22; border: 2px solid {results['color']}; padding: 16px; border-radius: 10px; text-align: center;">
                <span style="font-size: 1.3rem; font-weight: 800; color: {results['color']};">{results['badge']}</span><br>
                <span style="font-size: 0.85rem; color: #cbd5e1;">Operating Band: T_low={engine.t_low:.3f}, T_high={engine.t_high:.3f}</span>
            </div>
            """,
        unsafe_allow_html=True,
    )
  with res_col2:
    st.metric(
        label="Pneumonia Probability",
        value=f"{results['probability']*100:.1f}%",
        delta=f"{results['probability'] - 0.5:+.2f} vs 0.5",
    )
  with res_col3:
    st.metric(
        label="Single Run Latency",
        value=f"{run_latency_ms:.1f} ms",
        help="End-to-end CPU time including Grad-CAM++ computation and heatmap rendering.",
    )

  st.info(f"**Clinical Recommendation:** {results['recommendation']}")

  # Visualizer
  st.subheader("🔍 Explainable AI: Grad-CAM++ Pulmonary Focus")
  st.caption("Drag the interactive divider to inspect which radiographic features influenced the neural network's triage.")

  img_orig = Image.fromarray(results["original_image"])
  img_overlay = Image.fromarray(results["overlay_image"])

  col_view, col_info = st.columns([2, 1])
  with col_view:
    image_comparison(
        img1=img_orig,
        img2=img_overlay,
        label1="Preprocessed X-Ray (CLAHE)",
        label2="Grad-CAM++ Attention Overlay",
        width=580,
        starting_position=50,
    )
  with col_info:
    st.markdown("### 📋 Interpretability Audit")
    if results["tier"] == "PNEUMONIA_DETECTED":
      st.error("🔴 **Pathology Focus Detected**\nWarm zones (red/orange) correspond to regions of consolidation, air bronchograms, or hazy alveolar infiltrates.")
    elif results["tier"] == "NORMAL":
      st.success("🟢 **Bilateral Aeration Intact**\nHeatmap displays diffuse, low-amplitude background activations across clear lung volumes without focal density.")
    else:
      st.warning("🟡 **Equivocal Opacity**\nActivations hover in the indeterminate band; manual verification of bronchovascular markings is mandatory.")

    st.markdown(f"""
        **System Provenance:**
        - **Model Weights:** `{results['weights_source']}`
        - **Thresholds Source:** `{results['thresholds_source']}`
        - **Grad-CAM++ Layer:** `features.denseblock4`
        """)

  # Section: Computed Test Set Benchmarks (Read strictly from results/test_metrics.json)
  st.markdown("---")
  st.subheader("📊 Official Evaluation Benchmarks (Computed from Test Split)")
  if test_metrics_data:
    b_metrics = test_metrics_data["binary_metrics_at_0_5"]
    cm = test_metrics_data["confusion_matrix_at_0_5"]
    triage_stats = test_metrics_data["three_tier_triage"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Test ROC-AUC", f"{b_metrics['roc_auc']:.4f}")
    m2.metric("Sensitivity (Recall)", f"{b_metrics['sensitivity_recall']*100:.2f}%")
    m3.metric("Specificity", f"{b_metrics['specificity']*100:.2f}%")
    m4.metric("Precision", f"{b_metrics['precision']*100:.2f}%")
    m5.metric("F1-Score", f"{b_metrics['f1_score']:.4f}")

    st.caption(
        f"Evaluated on {test_metrics_data['test_samples_total']} independent test samples "
        f"({test_metrics_data['test_pneumonia_cases']} Pneumonia, {test_metrics_data['test_normal_cases']} Normal) "
        f"with 0% patient leakage. Tuned referral rate: {triage_stats['uncertain_referral_percentage']}%."
    )
  else:
    st.info("No test set evaluation records found in `results/test_metrics.json`. Run `python scripts/evaluate.py` to populate.")

  # Download Report
  st.markdown("---")
  st.subheader("📄 Clinical Summary Export")
  summary_text = f"""==================================================
PNEUMOSCAN AI - RADIOLOGICAL TRIAGE SUMMARY REPORT
==================================================
Input Filename:      {filename}
Model Backbone:      DenseNet-121
Weights Source:      {results['weights_source']}
Thresholds Source:   {results['thresholds_source']}
Single Run Latency:  {run_latency_ms:.1f} ms

TRIAGE CLASSIFICATION: {results['badge']}
Pneumonia Probability: {results['probability']*100:.2f}%
Normal Probability:    {results['normal_probability']*100:.2f}%

ACTIVE THRESHOLDS:
- T_low  (Rule-out Normal):   {engine.t_low:.4f}
- T_high (Rule-in Pneumonia): {engine.t_high:.4f}

CLINICAL RECOMMENDATION:
{results['recommendation']}

COMPUTED TEST SET METRICS (from results/test_metrics.json):
{json.dumps(test_metrics_data, indent=2) if test_metrics_data else 'Test set evaluation pending.'}

DISCLAIMER:
This screening aid was developed under SDG 3 (Good Health & Well-being)
by the Department of CSE, RNSIT. It provides assistive prioritization
and must be validated by a registered radiologist.
=================================================="""

  st.download_button(
      label="📥 Download Clinical Triage Report (.txt)",
      data=summary_text,
      file_name=f"PneumoScan_Report_{filename}.txt",
      mime="text/plain",
  )
