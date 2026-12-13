"""
==============================================================================
CardioScan AI — ECG Signal Extraction & Diagnostic Classification
==============================================================================
Final Year Project Prototype:
- Workflow:
  1. Upload ECG image (PNG/JPG/JPEG) or select clinical test strips.
  2. OpenCV image preprocessing (denoise, adaptive thresholding).
  3. Extract ECG waveform pixel trajectory from image.
  4. Convert extracted waveform into calibrated 1D numerical signal.
  5. Interactive visual display of extracted waveform with detected R-peaks.
  6. Calculate and display clinical parameters:
     • Estimated Heart Rate (BPM)
     • Signal Length
     • Number of detected R-Peaks
  7. 1D CNN Inference on PTB-XL diagnostic superclasses.
  8. Display Predicted Disease, Clinical Confidence Score, and Probability Distribution.
==============================================================================
"""

import os
import io
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import importlib
import ecg_processor
importlib.reload(ecg_processor)
from ecg_processor import ECGProcessor

import predictor
importlib.reload(predictor)
from predictor import (
    ECGPredictor,
    DISEASE_NAMES,
    DISEASE_DESCRIPTIONS,
    IMAGE_DISEASE_NAMES,
    IMAGE_DISEASE_DESCRIPTIONS,
)

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="CardioScan AI — ECG Signal Analysis",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CUSTOM STYLING (Modern Medical Dark & Glassmorphism Theme)
# ==============================================================================
CUSTOM_CSS = """
<style>
    /* Global Base */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Top Header Banner */
    .hero-container {
        background: linear-gradient(135deg, rgba(20, 26, 40, 0.95) 0%, rgba(13, 17, 28, 0.98) 100%);
        border: 1px solid rgba(59, 130, 246, 0.25);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    .hero-title {
        color: #F8FAFC;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .hero-subtitle {
        color: #94A3B8;
        font-size: 0.98rem;
        margin-top: 6px;
        line-height: 1.5;
    }
    
    /* Status Badges */
    .badge-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    .badge-success {
        background: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .badge-danger {
        background: rgba(239, 68, 68, 0.15);
        color: #EF4444;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }
    .badge-warning {
        background: rgba(245, 158, 11, 0.15);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .badge-info {
        background: rgba(59, 130, 246, 0.15);
        color: #3B82F6;
        border: 1px solid rgba(59, 130, 246, 0.35);
    }

    /* Parameter Metric Cards */
    .metric-card {
        background: linear-gradient(145deg, #161B26, #11151F);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 20px;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(59, 130, 246, 0.4);
    }
    .metric-label {
        color: #94A3B8;
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    .metric-value {
        color: #F8FAFC;
        font-size: 2.2rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
        margin: 0;
    }
    .metric-sub {
        color: #64748B;
        font-size: 0.78rem;
        margin-top: 6px;
    }

    /* Diagnosis Result Card */
    .diagnosis-card {
        background: linear-gradient(145deg, #182032, #0F1422);
        border-radius: 16px;
        padding: 24px 28px;
        border-left: 6px solid #3B82F6;
        box-shadow: 0 8px 30px rgba(0,0,0,0.3);
        margin-bottom: 20px;
    }
    .diagnosis-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
    }
    .disease-name {
        color: #FFFFFF;
        font-size: 1.7rem;
        font-weight: 800;
        letter-spacing: -0.01em;
    }
    .confidence-large {
        font-size: 2.2rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# SINGLETON CACHED RESOURCES
# ==============================================================================
@st.cache_resource
def _get_cached_predictor():
    return ECGPredictor()

def get_predictor():
    """Get the predictor, auto-loading the image model if newly available."""
    p = _get_cached_predictor()
    if not p.use_image_model and os.path.exists(p.image_model_path):
        p.load()
    return p


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
def render_sidebar():
    st.sidebar.markdown("### ⚙️ Pipeline Controls")

    # Sample ECG Directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sample_dir = os.path.join(base_dir, "sample_ecg")
    sample_options = ["None (Upload Own ECG)"]
    if os.path.exists(sample_dir):
        files = [f for f in os.listdir(sample_dir) if f.endswith((".png", ".jpg", ".jpeg"))]
        sample_options += sorted(files)

    selected_sample = st.sidebar.selectbox(
        "📁 Load Sample Clinical Strip",
        options=sample_options,
        index=0,
        help="Quickly evaluate sample ECGs without needing to upload your own."
    )

    uploaded_file = None
    if selected_sample == "None (Upload Own ECG)":
        uploaded_file = st.sidebar.file_uploader(
            "📤 Upload ECG Image",
            type=["png", "jpg", "jpeg"],
            help="Upload a standard single or 12-lead ECG strip image."
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎛️ Extraction Parameters")
    
    sampling_rate = st.sidebar.slider(
        "Assumed Sampling Rate (Hz)",
        min_value=50, max_value=500, value=100, step=10,
        help="Standard clinical monitor or paper digitization sampling rate."
    )
    
    r_peak_distance = st.sidebar.slider(
        "Min R-R Distance (ms)",
        min_value=200, max_value=800, value=350, step=25,
        help="Minimum refractory period between adjacent R-peaks (prevents false double-counting)."
    )

    st.sidebar.markdown("---")
    # Model status info
    predictor = get_predictor()
    st.sidebar.markdown("### 🧠 Diagnostic Model")
    if predictor.model_loaded:
        info = predictor.get_model_info()
        mode = info.get("mode", "")
        if "Image" in mode:
            st.sidebar.success("✅ Image CNN Active (MobileNetV2)")
        else:
            st.sidebar.warning("⚠️ Signal model active")
        st.sidebar.caption(f"**Mode:** {mode}")
        st.sidebar.caption(f"**Classes:** {', '.join(info.get('classes', []))}")
        st.sidebar.caption(f"**Parameters:** {info.get('total_params', 0):,}")
    else:
        st.sidebar.error("❌ No model loaded.")

    if st.sidebar.button("🔄 Reload Model"):
        st.cache_resource.clear()
        p = get_predictor()
        p.load()
        st.rerun()

    return uploaded_file, selected_sample, sample_dir, sampling_rate, r_peak_distance


# ==============================================================================
# HELPER FUNCTIONS FOR RENDERING
# ==============================================================================
def load_image_input(uploaded_file, selected_sample, sample_dir):
    """Loads image from either uploaded file buffer or pre-saved sample file."""
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        return img, uploaded_file.name
    elif selected_sample != "None (Upload Own ECG)":
        img_path = os.path.join(sample_dir, selected_sample)
        img = cv2.imread(img_path)
        return img, selected_sample
    return None, None


def plot_extracted_signal(signal: np.ndarray, r_peaks: np.ndarray, sampling_rate: int):
    """
    Renders an aesthetically styled waveform graph with red R-peak indicators.
    """
    fig, ax = plt.subplots(figsize=(12, 3.8), dpi=150)
    
    time_axis = np.arange(len(signal)) / sampling_rate
    
    # Modern dark medical grid aesthetic
    fig.patch.set_facecolor("#0F1420")
    ax.set_facecolor("#0F1420")
    
    # Grid lines
    ax.grid(True, which="major", color="#1F293D", linestyle="-", linewidth=0.8, alpha=0.9)
    ax.minorticks_on()
    ax.grid(True, which="minor", color="#162032", linestyle=":", linewidth=0.5, alpha=0.6)
    
    # Zero baseline
    ax.axhline(0, color="#334155", linestyle="--", linewidth=0.9, alpha=0.7)
    
    # Extracted ECG Waveform
    ax.plot(time_axis, signal, color="#38BDF8", linewidth=1.5, label="Extracted ECG Signal", zorder=4)
    
    # Highlight R-peaks
    if len(r_peaks) > 0:
        peak_times = time_axis[r_peaks]
        peak_vals = signal[r_peaks]
        ax.scatter(
            peak_times, peak_vals,
            color="#EF4444", s=55, zorder=6,
            edgecolors="#FFFFFF", linewidths=1.2,
            label=f"Detected R-Peaks ({len(r_peaks)})"
        )
        for t_p, val in zip(peak_times, peak_vals):
            ax.annotate(
                "R", (t_p, val),
                textcoords="offset points", xytext=(0, 7),
                ha="center", fontsize=8, fontweight="bold", color="#F87171"
            )

    ax.set_title("Digitized Numerical Waveform & R-Peak Detection", fontsize=11, fontweight="bold", color="#F8FAFC", pad=10)
    ax.set_xlabel("Time (seconds)", fontsize=9, color="#94A3B8")
    ax.set_ylabel("Normalized Amplitude", fontsize=9, color="#94A3B8")
    ax.tick_params(colors="#94A3B8", labelsize=8)
    
    for spine in ax.spines.values():
        spine.set_color("#334155")
        
    ax.legend(facecolor="#161F30", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8, loc="upper right")
    plt.tight_layout()
    return fig


def plot_probability_distribution(all_probs: dict, predicted_class: str):
    """
    Renders horizontal probability breakdown for all 5 diagnostic superclasses.
    """
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=140)
    fig.patch.set_facecolor("#0F1420")
    ax.set_facecolor("#0F1420")
    
    classes = list(all_probs.keys())
    probs = [all_probs[c] * 100 for c in classes]
    
    # Resolve descriptive name from IMAGE_DISEASE_NAMES or DISEASE_NAMES
    labels = []
    for c in classes:
        disp_name = IMAGE_DISEASE_NAMES.get(c, DISEASE_NAMES.get(c, c))
        labels.append(f"{c} — {disp_name}" if c != disp_name else c)
    
    # Colors: Highlight predicted class (green if Normal/NORM, red if pathological), others muted
    colors = []
    for c in classes:
        if c == predicted_class:
            colors.append("#10B981" if c in ("NORM", "Normal") else "#F43F5E")
        else:
            colors.append("#334155")
            
    y_pos = np.arange(len(classes))
    bars = ax.barh(y_pos, probs, color=colors, height=0.55, edgecolor="#1E293B", linewidth=1.0)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5, color="#F8FAFC", fontweight="500")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Diagnostic Confidence (%)", fontsize=8.5, color="#94A3B8")
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(axis="x", color="#1F293D", linestyle="--", alpha=0.7)
    
    for spine in ax.spines.values():
        spine.set_color("#334155")
        
    # Data labels on bars
    for bar, p in zip(bars, probs):
        ax.text(
            bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
            f"{p:.1f}%", va="center", ha="left",
            fontsize=8, fontweight="bold", color="#F8FAFC"
        )
        
    plt.tight_layout()
    return fig


# ==============================================================================
# MAIN APPLICATION INTERFACE
# ==============================================================================
def main():
    # Hero Title Banner
    st.markdown("""
    <div class="hero-container">
        <h1 class="hero-title">🫀 CardioScan AI</h1>
        <div class="hero-subtitle">
            Automated ECG Waveform Digitization (OpenCV), R-Peak Feature Extraction & Deep Learning Diagnostic Classification
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Render Sidebar and retrieve inputs
    uploaded_file, selected_sample, sample_dir, sampling_rate, r_peak_dist_ms = render_sidebar()

    # Load Image
    image_bgr, filename = load_image_input(uploaded_file, selected_sample, sample_dir)

    if image_bgr is None:
        # Welcome Guide when no image is loaded
        st.info("👈 **Get Started:** Please upload an ECG image (.png, .jpg, .jpeg) or select one of the pre-loaded clinical sample strips from the sidebar.")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            ### 📸 1. Image Digitization
            - Reads raw paper strips or digital monitor captures
            - OpenCV adaptive noise filtering & binarization
            - Continuous 1D pixel trajectory extraction
            """)
        with col2:
            st.markdown("""
            ### 📐 2. Parameter Extraction
            - Accurately detects **R-peaks** & refractory intervals
            - Measures **Signal Length** & sample count
            - Computes real-time **Estimated Heart Rate (BPM)**
            """)
        with col3:
            st.markdown("""
            ### 🩺 3. ML Diagnosis
            - Trained on **PTB-XL** 12-lead ECG dataset
            - 5 Diagnostic Superclasses (NORM, MI, STTC, CD, HYP)
            - Returns primary diagnosis & clinical confidence %
            """)
        return

    # Process Image with ECGProcessor
    processor = ECGProcessor(sampling_rate=sampling_rate, target_length=1000)
    
    with st.spinner("⚡ Digitizing ECG strip and extracting clinical features..."):
        # Image processing pipeline
        results = processor.process(image_bgr)
        
        # Use resampled 100Hz clinical strip (signal_model) for consistent 10-second timing & ML
        signal = results["signal_model"]

        # Override R-peak distance if adjusted in sidebar (e.g. 350ms refractory period)
        min_distance = int((r_peak_dist_ms / 1000.0) * sampling_rate)
        custom_r_peaks = processor.detect_r_peaks(signal, min_distance=min_distance)
        custom_params = processor.calculate_parameters(signal, custom_r_peaks)
        
        r_peaks = custom_r_peaks
        heart_rate = custom_params["heart_rate"]
        signal_length = custom_params["signal_length"]
        num_r_peaks = custom_params["num_r_peaks"]

    # Predict with ECGPredictor — pass raw image for image model (MODE 1)
    predictor = get_predictor()
    pred_result = predictor.predict(signal, image_bgr=image_bgr)

    # ==============================================================================
    # SECTION 1: CLINICAL PARAMETERS (3 Mandatory Parameters from Spec)
    # ==============================================================================
    st.markdown("### 📊 Extracted ECG Clinical Parameters")
    
    col_hr, col_len, col_peaks, col_status = st.columns(4)
    
    with col_hr:
        hr_str = f"{heart_rate:.1f}" if heart_rate is not None else "N/A"
        hr_status = "Normal Sinus"
        hr_badge_color = "#10B981"
        if heart_rate is not None:
            if heart_rate < 60:
                hr_status = "Bradycardia (<60 BPM)"
                hr_badge_color = "#F59E0B"
            elif heart_rate > 100:
                hr_status = "Tachycardia (>100 BPM)"
                hr_badge_color = "#EF4444"
                
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Estimated Heart Rate</div>
            <div class="metric-value" style="color: {hr_badge_color};">{hr_str} <span style="font-size: 1.1rem; font-weight: 500;">BPM</span></div>
            <div class="metric-sub">{hr_status}</div>
        </div>
        """, unsafe_allow_html=True)

    with col_len:
        duration_sec = signal_length / sampling_rate
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Signal Length</div>
            <div class="metric-value">{signal_length} <span style="font-size: 1.1rem; font-weight: 500;">pts</span></div>
            <div class="metric-sub">Duration: ~{duration_sec:.2f} seconds ({sampling_rate} Hz)</div>
        </div>
        """, unsafe_allow_html=True)

    with col_peaks:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Detected R-Peaks</div>
            <div class="metric-value" style="color: #38BDF8;">{num_r_peaks}</div>
            <div class="metric-sub">R-R Peak Count Across Strip</div>
        </div>
        """, unsafe_allow_html=True)

    with col_status:
        pred_label = pred_result.get("predicted_class", "PENDING") if pred_result["success"] else "ATTENTION"
        pred_color = "#10B981" if pred_label == "NORM" else "#F43F5E"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Classification</div>
            <div class="metric-value" style="color: {pred_color};">{pred_label}</div>
            <div class="metric-sub">Superclass Category</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # ==============================================================================
    # SECTION 2: DIAGNOSTIC PREDICTION & CONFIDENCE
    # ==============================================================================
    st.markdown("### 🩺 Diagnostic Prediction & Model Confidence")
    
    if pred_result["success"]:
        disease_name = pred_result["predicted_disease"]
        confidence_pct = pred_result["confidence_pct"]
        description = pred_result["description"]
        predicted_class = pred_result["predicted_class"]

        is_normal = predicted_class in ("NORM", "Normal")
        accent_color = "#10B981" if is_normal else "#EF4444"
        badge_type = "badge-success" if is_normal else "badge-danger"
        model_badge = "MobileNetV2 Image CNN" if pred_result.get("mode") == "image_model" else "PTB-XL Signal CNN"

        st.markdown(f"""
        <div class="diagnosis-card" style="border-left-color: {accent_color};">
            <div class="diagnosis-header">
                <div>
                    <span class="badge-pill {badge_type}">{model_badge}</span>
                    <div class="disease-name" style="margin-top: 8px;">{disease_name} ({predicted_class})</div>
                </div>
                <div style="text-align: right;">
                    <div style="color: #94A3B8; font-size: 0.8rem; text-transform: uppercase; font-weight: 600;">Model Confidence</div>
                    <div class="confidence-large" style="color: {accent_color};">{confidence_pct:.1f}%</div>
                </div>
            </div>
            <div style="color: #CBD5E1; font-size: 0.95rem; line-height: 1.5; margin-top: 8px;">
                <strong>Clinical Context:</strong> {description}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Show Horizontal Probability Distribution
        if pred_result.get("all_probs"):
            with st.expander("📈 View All Diagnostic Class Probabilities", expanded=True):
                fig_prob = plot_probability_distribution(pred_result["all_probs"], predicted_class)
                st.pyplot(fig_prob)
                plt.close(fig_prob)
    else:
        st.error(f"❌ Inference Warning: {pred_result.get('error', 'Unable to complete inference.')}")

    # ==============================================================================
    # SECTION 3: VISUAL WAVEFORM & IMAGE INSPECTION
    # ==============================================================================
    st.markdown("### 📈 Waveform Inspection & OpenCV Pipeline")
    
    # Render Matplotlib Extracted Waveform Plot
    fig_signal = plot_extracted_signal(signal, r_peaks, sampling_rate)
    st.pyplot(fig_signal)
    plt.close(fig_signal)

    # Side-by-side: Raw Upload vs Preprocessed Image
    with st.expander("🖼️ View Raw vs. Preprocessed Image", expanded=False):
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.markdown("**Original Uploaded ECG Image**")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            st.image(image_rgb, use_container_width=True)
            
        with img_col2:
            st.markdown("**OpenCV Adaptive Preprocessed Image**")
            st.image(results["preprocessed"], use_container_width=True, clamp=True)

    # ==============================================================================
    # SECTION 4: NUMERICAL SIGNAL EXPORT
    # ==============================================================================
    st.markdown("---")
    export_col1, export_col2 = st.columns([3, 1])
    with export_col1:
        st.caption(f"Active file: `{filename}` | Extracted {len(signal)} digital data points.")
    with export_col2:
        # Convert signal to downloadable CSV
        csv_buffer = io.StringIO()
        time_vals = np.arange(len(signal)) / sampling_rate
        df_export = pd.DataFrame({
            "time_sec": np.round(time_vals, 4),
            "amplitude": np.round(signal, 5)
        })
        df_export.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Export Signal (CSV)",
            data=csv_buffer.getvalue(),
            file_name=f"digitized_{filename.split('.')[0]}.csv",
            mime="text/csv",
            use_container_width=True
        )


if __name__ == "__main__":
    main()
