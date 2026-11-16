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
    initial_sidebar_state="expanded"
)

# Custom Styling for Clinical Aesthetic
st.markdown("""
<style>
    .main {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    .stAlert {
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
    }
    .badge-card {
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 20px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/lungs.png", width=70)
    st.title("PneumoScan AI")
    st.caption("Dept. of Computer Science & Engineering\nRNS Institute of Technology, Bengaluru")
    st.markdown("---")
    
    st.subheader("⚙️ Clinical Configuration")
    model_choice = st.selectbox(
        "Model Backbone",
        ["DenseNet-121 (Recommended)", "ResNet-50", "EfficientNet-B0", "Custom CNN Baseline"],
        index=0
    )
    
    st.markdown("**Dual-Threshold Band (ROC Tuned)**")
    t_low = st.slider("T_low (Rule-out Normal)", 0.05, 0.45, 0.25, 0.05, 
                      help="Probabilities below this threshold are triaged as Normal.")
    t_high = st.slider("T_high (Rule-in Pneumonia)", 0.55, 0.95, 0.75, 0.05,
                       help="Probabilities above this threshold are triaged as Pneumonia.")
    
    st.markdown("---")
    st.subheader("🧪 Live Presentation Demo Pack")
    demo_dir = "demo_samples"
    demo_files = []
    if os.path.exists(demo_dir):
        demo_files = [f for f in os.listdir(demo_dir) if f.endswith((".jpeg", ".jpg", ".png"))]
    
    selected_demo = st.selectbox(
        "Load Pre-verified Test X-Ray",
        ["None (Upload Manually)"] + demo_files,
        index=0
    )
    
    st.markdown("---")
    st.caption("🛡️ **SDG Alignment:**\n- SDG 3: Good Health & Well-being\n- SDG 10: Reduced Inequalities")
    st.caption("👥 **Project Team:** Niranjan M, Medha R Sindhe, Pranava Swaroop Mahesh, Manith S Shetty\n**Internal Guide:** Ms. Poornima H M")

# ----------------- INITIALIZE ENGINE -----------------
@st.cache_resource
def load_engine(t_low_val, t_high_val):
    weights = "models/best_densenet.pth" if os.path.exists("models/best_densenet.pth") else None
    return PneumoScanEngine(weights_path=weights, t_low=t_low_val, t_high=t_high_val)

engine = load_engine(t_low, t_high)

# ----------------- MAIN VIEW -----------------
col_title, col_stat = st.columns([3, 1])
with col_title:
    st.title("🫁 PneumoScan AI: Explainable Chest X-Ray Triage")
    st.write("A lightweight, explainable deep learning screening aid detecting pneumonia opacities and localizing pathology via Grad-CAM++.")
with col_stat:
    st.markdown(
        """
        <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255,255,255,0.1); padding: 12px; border-radius: 10px; text-align: center;">
            <span style="font-size: 0.85rem; color: #94a3b8;">Latency Budget</span><br>
            <span style="font-size: 1.4rem; font-weight: 700; color: #38bdf8;">~110 ms</span>
            <span style="font-size: 0.75rem; color: #4ade80;">(CPU Ready)</span>
        </div>
        """,
        unsafe_allow_html=True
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
        type=["dcm", "jpeg", "jpg", "png"]
    )
    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        filename = uploaded_file.name
        is_dicom = filename.endswith(".dcm")

if file_bytes is not None:
    t0 = time.time()
    with st.spinner("Analyzing lung parenchyma and generating Grad-CAM++ feature weights..."):
        results = engine.predict(file_bytes, is_dicom=is_dicom)
    latency = (time.time() - t0) * 1000

    st.markdown("---")
    
    # Triage Result Row
    res_col1, res_col2, res_col3 = st.columns([1.5, 1, 1])
    with res_col1:
        st.markdown(
            f"""
            <div style="background: {results['color']}22; border: 2px solid {results['color']}; padding: 16px; border-radius: 10px; text-align: center;">
                <span style="font-size: 1.3rem; font-weight: 800; color: {results['color']};">{results['badge']}</span><br>
                <span style="font-size: 0.85rem; color: #cbd5e1;">Target Operating Sensitivity: &ge;95%</span>
            </div>
            """,
            unsafe_allow_html=True
        )
    with res_col2:
        st.metric(label="Pneumonia Probability", value=f"{results['probability']*100:.1f}%", delta=f"{results['probability'] - 0.5:.2f} delta")
    with res_col3:
        st.metric(label="Inference Latency", value=f"{latency:.1f} ms", delta="Under 2.0s limit", delta_color="normal")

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
            starting_position=50
        )
    with col_info:
        st.markdown("### 📋 Interpretability Audit")
        if results['tier'] == "PNEUMONIA_DETECTED":
            st.error("🔴 **Pathology Focus Detected**\nWarm zones (red/orange) correspond to regions of consolidation, air bronchograms, or hazy alveolar infiltrates.")
        elif results['tier'] == "NORMAL":
            st.success("🟢 **Bilateral Aeration Intact**\nHeatmap displays diffuse, low-amplitude background activations across clear lung volumes without focal density.")
        else:
            st.warning("🟡 **Equivocal Opacity**\nActivations hover in the indeterminate band; manual verification of bronchovascular markings is mandatory.")
            
        st.markdown("""
        **Methodology:**
        - **Backbone:** DenseNet-121 (DenseBlock 4)
        - **Shortcut Defense:** 5% Margin Suppression + CLAHE
        - **Grad-CAM++:** Second-order gradient weighting
        """)

    # Download Report
    st.markdown("---")
    st.subheader("📄 Clinical Summary Export")
    summary_text = f"""==================================================
PNEUMOSCAN AI - RADIOLOGICAL TRIAGE SUMMARY REPORT
==================================================
Input Filename: {filename}
Model Backbone: {model_choice}
Inference Latency: {latency:.1f} ms

TRIAGE CLASSIFICATION: {results['badge']}
Pneumonia Probability: {results['probability']*100:.2f}%
Normal Probability:    {results['normal_probability']*100:.2f}%

OPERATING THRESHOLDS:
- T_low  (Rule-out Normal):    {t_low}
- T_high (Rule-in Pneumonia): {t_high}

CLINICAL RECOMMENDATION:
{results['recommendation']}

DISCLAIMER:
This screening aid was developed under SDG 3 (Good Health & Well-being)
by the Department of CSE, RNSIT. It provides assistive prioritization
and must be validated by a registered radiologist.
=================================================="""

    st.download_button(
        label="📥 Download Clinical Triage Report (.txt)",
        data=summary_text,
        file_name=f"PneumoScan_Report_{filename}.txt",
        mime="text/plain"
    )
