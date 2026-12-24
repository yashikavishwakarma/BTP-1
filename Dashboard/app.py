
import streamlit as st
import numpy as np
import os
import cv2
import xarray as xr
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="SatFrameAI — ISRO PS-12",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

DATA_DIR = "goes_data"
RIFE_DIR = "rife_predictions"
SLOMO_DIR = "slomo_predictions"

BLUE = "#4da8e8"
GREEN = "#3fa65a"
RED = "#e84d6a"
PURPLE = "#9d7ae8"
BG = "#07111e"
PANEL = "#0c1e30"
BORDER = "#183048"

PATCH_Y = 640
PATCH_X = 128
PATCH_SIZE = 256

# ============================================================
# THEME
# ============================================================

st.markdown("""
<style>
* { box-sizing: border-box; }

.stApp {
    background: #07111e;
    color: #d0dce8;
    font-family: Inter, sans-serif;
}

.block-container {
    padding: .6rem 1.5rem 2rem;
    max-width: 100%;
}

header, footer, #MainMenu, [data-testid="stToolbar"],
.stDeployButton {
    display: none !important;
}

h1, h2, h3 {
    color: #4da8e8 !important;
}

div[data-testid="stTabs"] button {
    color: #5a7a9a !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    background: transparent !important;
    letter-spacing: .3px;
    text-transform: uppercase;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #4da8e8 !important;
    border-bottom: 2px solid #4da8e8 !important;
}

.stSelectbox > div > div {
    background: #0c1e30 !important;
    border: 1px solid #183048 !important;
    color: #d0dce8 !important;
    border-radius: 6px !important;
}

.stSelectbox label {
    color: #7a9ab8 !important;
    font-size: 11px !important;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD REAL GOES-19 DATA
# ============================================================

@st.cache_data
def load_satellite_sequence():
    files = sorted(
        os.path.join(DATA_DIR, f)
        for f in os.listdir(DATA_DIR)
        if f.endswith(".nc")
    )

    if len(files) < 12:
        raise FileNotFoundError(
            f"Expected the 12 GOES-19 C13 files in '{DATA_DIR}'. "
            f"Found {len(files)}."
        )

    frames = []

    for path in files[:12]:
        ds = xr.open_dataset(path)
        arr = ds["Rad"].values.astype(np.float32)
        frames.append(arr)
        ds.close()

    frames = np.stack(frames)

    valid = frames[~np.isnan(frames)]
    p1 = np.percentile(valid, 1)
    p99 = np.percentile(valid, 99)

    frames = np.nan_to_num(frames, nan=p1)
    frames = np.clip((frames - p1) / (p99 - p1), 0, 1)

    patch_seq = frames[
        :,
        PATCH_Y:PATCH_Y + PATCH_SIZE,
        PATCH_X:PATCH_X + PATCH_SIZE
    ]

    return patch_seq


@st.cache_data
def load_rife_predictions():
    predictions = []

    for i in range(10):
        path = os.path.join(RIFE_DIR, f"pred_{i:02d}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing RIFE prediction: {path}"
            )

        predictions.append(np.load(path).astype(np.float32))

    return np.stack(predictions)


@st.cache_data
def load_slomo_predictions():
    predictions = []

    for i in range(10):
        path = os.path.join(SLOMO_DIR, f"pred_{i:02d}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing Super SloMo prediction: {path}"
            )

        predictions.append(np.load(path).astype(np.float32))

    return np.stack(predictions)


try:
    patch_seq = load_satellite_sequence()
    rife_preds = load_rife_predictions()
    slomo_preds = load_slomo_predictions()
except Exception as e:
    st.error(str(e))
    st.stop()


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(gt, pred):
    mse = float(np.mean((gt - pred) ** 2))
    mae = float(np.mean(np.abs(gt - pred)))
    rmse = float(np.sqrt(mse))
    psnr = float(10 * np.log10(1.0 / mse)) if mse > 0 else 99.0

    gt_mean = gt - np.mean(gt)
    pred_mean = pred - np.mean(pred)
    denom = np.sqrt(np.sum(gt_mean ** 2) * np.sum(pred_mean ** 2))
    correlation = (
        float(np.sum(gt_mean * pred_mean) / denom)
        if denom > 0 else 0.0
    )

    return {
        "MSE": mse,
        "MAE": mae,
        "RMSE": rmse,
        "PSNR": psnr,
        "Correlation": correlation
    }


# 10 hidden-middle experiments:
# pred_00 -> GT frame 1, pred_01 -> GT frame 2, ..., pred_09 -> GT frame 10
gt_all = patch_seq[1:11]

linear_all = (patch_seq[:10] + patch_seq[2:12]) / 2.0

rife_metrics = [
    calculate_metrics(gt_all[i], rife_preds[i])
    for i in range(10)
]

slomo_metrics = [
    calculate_metrics(gt_all[i], slomo_preds[i])
    for i in range(10)
]

linear_metrics = [
    calculate_metrics(gt_all[i], linear_all[i])
    for i in range(10)
]


# ============================================================
# IMAGE HELPERS
# ============================================================

def to_uint8(img):
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def frame_bytes(img):
    _, encoded = cv2.imencode(".png", to_uint8(img))
    return encoded.tobytes()


# ============================================================
# TOP NAVBAR
# ============================================================

st.markdown(f"""
<div style="
display:flex;
align-items:center;
justify-content:space-between;
background:{PANEL};
border:1px solid {BORDER};
border-radius:10px;
padding:10px 20px;
margin-bottom:10px;
">

<div style="
display:flex;
align-items:center;
gap:12px;
">

<div style="
width:38px;
height:38px;
border-radius:6px;
background:#071828;
border:1px solid {BORDER};
display:flex;
align-items:center;
justify-content:center;
color:{BLUE};
font-size:11px;
font-weight:700;
">
ISRO
</div>

<div>
<div style="
font-size:17px;
font-weight:700;
color:{BLUE};
">
SatFrameAI
</div>

<div style="
font-size:9px;
color:#4a6a8a;
text-transform:uppercase;
letter-spacing:.4px;
">
Temporal Resolution Enhancement · PS-12
</div>
</div>

</div>

<div style="
font-size:10px;
color:#3fa65a;
">
● REAL GOES-19 DATA
</div>

</div>
""", unsafe_allow_html=True)


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "Satellite Viewer",
    "Model Comparison",
    "Analytics & Metrics"
])


# ============================================================
# TAB 1 — SATELLITE VIEWER
# ============================================================

with tab1:

    c1, c2, c3 = st.columns([1, 1, 2])

    with c1:
        st.selectbox("Satellite", ["GOES-19"])

    with c2:
        st.selectbox("Channel", ["C13 · Thermal IR"])

    with c3:
        selected_model = st.selectbox("Interpolation Model", ["RIFE", "Super SloMo", "Linear"])

    st.markdown(f"""
    <div style="
    display:flex;
    gap:6px;
    margin:8px 0 12px;
    ">
    <span style="
    background:#0f2d4a;
    color:{BLUE};
    padding:4px 10px;
    border-radius:4px;
    font-size:10px;
    ">GOES-19</span>

    <span style="
    background:#0d2e1c;
    color:{GREEN};
    padding:4px 10px;
    border-radius:4px;
    font-size:10px;
    ">C13 THERMAL IR</span>

    <span style="
    background:#1a0d2e;
    color:{PURPLE};
    padding:4px 10px;
    border-radius:4px;
    font-size:10px;
    ">{selected_model.upper()}</span>
    </div>
    """, unsafe_allow_html=True)

    # Exactly THREE frames:
    # Predicted: pred_00, pred_01, pred_02
    # Ground truth: corresponding middle observations
    if selected_model == "Linear":
        predicted_three = linear_all[:3]
    elif selected_model == "Super SloMo":
        predicted_three = slomo_preds[:3]
    else:
        predicted_three = rife_preds[:3]

    gt_three = gt_all[:3]

    import base64

    pred_b64 = [
        base64.b64encode(frame_bytes(x)).decode("utf-8")
        for x in predicted_three
    ]

    gt_b64 = [
        base64.b64encode(frame_bytes(x)).decode("utf-8")
        for x in gt_three
    ]

    pred_json = str(pred_b64).replace("'", '"')
    gt_json = str(gt_b64).replace("'", '"')

    viewer_html = f"""
    <style>
    * {{
        box-sizing:border-box;
        margin:0;
        padding:0;
    }}

    body {{
        background:transparent;
        font-family:Arial,sans-serif;
    }}

    .outer {{
        background:#0c1e30;
        border:1px solid #183048;
        border-radius:12px;
        padding:14px;
    }}

    .header {{
        display:flex;
        justify-content:space-between;
        align-items:center;
        margin-bottom:12px;
    }}

    .title {{
        color:#7a9ab8;
        font-size:11px;
        font-weight:700;
        text-transform:uppercase;
    }}

    .badge {{
        color:#4da8e8;
        background:#071828;
        border:1px solid #183048;
        border-radius:5px;
        padding:5px 10px;
        font-size:10px;
    }}

    .dual {{
        display:grid;
        grid-template-columns:1fr 1fr;
        gap:14px;
    }}

    .panel-title {{
        color:#5a7a9a;
        font-size:10px;
        font-weight:700;
        margin-bottom:7px;
        text-transform:uppercase;
    }}

    .viewer {{
        position:relative;
        background:#050d16;
        border-radius:8px;
        overflow:hidden;
        width:100%;
        height:520px;
    }}

    .viewer img {{
        width:100%;
        height:100%;
        object-fit:contain;
        display:block;
    }}

    .label {{
        position:absolute;
        top:8px;
        left:8px;
        padding:4px 8px;
        border-radius:4px;
        font-size:9px;
        font-weight:700;
    }}

    .pred {{
        background:rgba(10,50,20,.9);
        color:#3fa65a;
    }}

    .gt {{
        background:rgba(10,40,80,.9);
        color:#4da8e8;
    }}

    .controls {{
        margin-top:14px;
        background:#071828;
        border:1px solid #102030;
        border-radius:8px;
        padding:12px;
    }}

    .control-row {{
        display:flex;
        align-items:center;
        gap:8px;
    }}

    button {{
        width:38px;
        height:36px;
        border-radius:6px;
        border:1px solid #183048;
        background:#07111e;
        color:#7a9ab8;
        cursor:pointer;
        font-size:14px;
    }}

    .play {{
        width:48px;
        height:42px;
        color:#4da8e8;
        border-color:#2a6090;
        background:#102f4f;
        font-size:17px;
    }}

    button:hover {{
        border-color:#4da8e8;
        color:#4da8e8;
    }}

    input[type=range] {{
        flex:1;
        accent-color:#4da8e8;
    }}

    .counter {{
        color:#5a7a9a;
        font-family:monospace;
        font-size:10px;
        min-width:45px;
        text-align:right;
    }}
    </style>

    <div class="outer">

        <div class="header">
            <div class="title">
                Synchronized Dual View — Prediction vs Ground Truth
            </div>

            <div class="badge">
                GOES-19 · C13 · THERMAL IR · 256×256
            </div>
        </div>

        <div class="dual">

            <div>
                <div class="panel-title">{selected_model} Prediction</div>

                <div class="viewer">
                    <img id="pred">
                    <div class="label pred">{selected_model.upper()} PREDICTION</div>
                </div>
            </div>

            <div>
                <div class="panel-title">Ground Truth</div>

                <div class="viewer">
                    <img id="gt">
                    <div class="label gt">GROUND TRUTH</div>
                </div>
            </div>

        </div>

        <div class="controls">
            <div class="control-row">

                <button onclick="step(-1)">◀</button>

                <button
                    class="play"
                    id="play"
                    onclick="togglePlay()">
                    ▶
                </button>

                <button onclick="step(1)">▶</button>

                <input
                    type="range"
                    id="slider"
                    min="0"
                    max="2"
                    value="0"
                    oninput="goTo(Number(this.value))"
                />

                <div class="counter" id="counter">
                    1 / 3
                </div>

            </div>
        </div>

    </div>

    <script>
    const PRED = {pred_json};
    const GT = {gt_json};

    let current = 0;
    let playing = false;
    let timer = null;

    function render(i) {{
        document.getElementById("pred").src =
            "data:image/png;base64," + PRED[i];

        document.getElementById("gt").src =
            "data:image/png;base64," + GT[i];

        document.getElementById("slider").value = i;

        document.getElementById("counter").innerText =
            (i + 1) + " / 3";
    }}

    function goTo(i) {{
        current = Math.max(0, Math.min(2, i));
        render(current);
    }}

    function step(direction) {{
        goTo((current + direction + 3) % 3);
    }}

    function togglePlay() {{
        playing = !playing;

        const button = document.getElementById("play");
        button.innerText = playing ? "Ⅱ" : "▶";

        if (playing) {{
            timer = setInterval(() => {{
                current++;

                if (current >= 3) {{
                    current = 0;
                }}

                render(current);
            }}, 850);
        }} else {{
            clearInterval(timer);
        }}
    }}

    render(0);
    </script>
    """

    import streamlit.components.v1 as components

    components.html(
        viewer_html,
        height=690,
        scrolling=False
    )


# ============================================================
# ============================================================
# TAB 2 — MODEL COMPARISON
# ============================================================

with tab2:

    st.subheader("Temporal Frame Interpolation Comparison")

    st.markdown(
        """
        <div style="
            background:#0c1e30;
            border:1px solid #183048;
            border-radius:10px;
            padding:12px 16px;
            margin-bottom:14px;
            color:#8da7bf;
            font-size:12px;
            line-height:1.55;
        ">
        <b style="color:#4da8e8;">Interpolation task:</b>
        reconstruct the middle observation <b style="color:#d0dce8;">T</b>
        from the surrounding satellite observations <b style="color:#d0dce8;">T−1</b>
        and <b style="color:#d0dce8;">T+1</b>.
        The three methods are evaluated against the actual Ground Truth at T.
        </div>
        """,
        unsafe_allow_html=True
    )

    selected = st.slider(
        "Select temporal experiment",
        min_value=1,
        max_value=10,
        value=1
    )

    idx = selected - 1
    input_prev = patch_seq[idx]
    ground_truth = gt_all[idx]
    input_next = patch_seq[idx + 2]

    st.markdown("#### Temporal Context")
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.markdown("**T−1 · Previous Observation**")
        st.image(input_prev, clamp=True, use_container_width=True)
    with ic2:
        st.markdown("**T · Ground Truth**")
        st.image(ground_truth, clamp=True, use_container_width=True)
    with ic3:
        st.markdown("**T+1 · Next Observation**")
        st.image(input_next, clamp=True, use_container_width=True)

    st.markdown("#### Model Reconstruction")

    model_rows = [
        ("Linear Interpolation", linear_all[idx], linear_metrics[idx]),
        ("Super SloMo", slomo_preds[idx], slomo_metrics[idx]),
        ("RIFE", rife_preds[idx], rife_metrics[idx]),
    ]

    for model_name, prediction, metrics in model_rows:
        st.markdown(
            f"""
            <div style="
                color:#4da8e8;
                font-size:13px;
                font-weight:700;
                margin:14px 0 6px;
                text-align:center;
            ">{model_name}</div>
            """,
            unsafe_allow_html=True
        )

        # Temporal sequence: T−1 → model output at T → T+1.
        c1, c2, c3 = st.columns(3)
        with c1:
            st.caption("Previous Observation · T−1")
            st.image(input_prev, clamp=True, use_container_width=True)
        with c2:
            st.caption(f"{model_name} Output · T")
            st.image(prediction, clamp=True, use_container_width=True)
        with c3:
            st.caption("Next Observation · T+1")
            st.image(input_next, clamp=True, use_container_width=True)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("MSE", f"{metrics['MSE']:.6f}")
        m2.metric("MAE", f"{metrics['MAE']:.6f}")
        m3.metric("RMSE", f"{metrics['RMSE']:.6f}")
        m4.metric("PSNR", f"{metrics['PSNR']:.2f} dB")
        m5.metric("Correlation", f"{metrics['Correlation']:.4f}")

    st.caption(
        "Each model reconstructs the middle frame T from the surrounding observations T−1 and T+1. "
        "The actual Ground Truth at T is shown once in the Temporal Context above and is used as the reference for evaluation."
    )


# ============================================================
# TAB 3 — ANALYTICS & METRICS
# ============================================================

with tab3:

    st.subheader("Analytics & Metrics")

    metric_names = ["MSE", "MAE", "RMSE", "PSNR", "Correlation"]
    avg_linear = {k: float(np.mean([m[k] for m in linear_metrics])) for k in metric_names}
    avg_slomo = {k: float(np.mean([m[k] for m in slomo_metrics])) for k in metric_names}
    avg_rife = {k: float(np.mean([m[k] for m in rife_metrics])) for k in metric_names}

    try:
        from skimage.metrics import structural_similarity
        linear_ssim = [structural_similarity(gt_all[i], linear_all[i], data_range=1.0) for i in range(10)]
        slomo_ssim = [structural_similarity(gt_all[i], slomo_preds[i], data_range=1.0) for i in range(10)]
        rife_ssim = [structural_similarity(gt_all[i], rife_preds[i], data_range=1.0) for i in range(10)]
    except Exception:
        linear_ssim = [np.nan] * 10
        slomo_ssim = [np.nan] * 10
        rife_ssim = [np.nan] * 10


    st.markdown("### Quantitative Comparison")
    comparison = {
        "Metric": ["MSE", "MAE", "RMSE", "PSNR", "SSIM", "Correlation"],
        "Linear": [avg_linear["MSE"], avg_linear["MAE"], avg_linear["RMSE"], avg_linear["PSNR"], np.nanmean(linear_ssim), avg_linear["Correlation"]],
        "Super SloMo": [avg_slomo["MSE"], avg_slomo["MAE"], avg_slomo["RMSE"], avg_slomo["PSNR"], np.nanmean(slomo_ssim), avg_slomo["Correlation"]],
        "RIFE": [avg_rife["MSE"], avg_rife["MAE"], avg_rife["RMSE"], avg_rife["PSNR"], np.nanmean(rife_ssim), avg_rife["Correlation"]]
    }
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    x = np.arange(1, 11)
    st.markdown("### Performance Visualizations")

    # Compact 2 × 2 analytics grid.
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**PSNR Across Experiments**")
        fig, ax = plt.subplots(figsize=(5.0, 2.9))
        ax.plot(x, [m["PSNR"] for m in linear_metrics], marker="o", markersize=3, linewidth=1.5, label="Linear")
        ax.plot(x, [m["PSNR"] for m in slomo_metrics], marker="o", markersize=3, linewidth=1.5, label="Super SloMo")
        ax.plot(x, [m["PSNR"] for m in rife_metrics], marker="o", markersize=3, linewidth=1.5, label="RIFE")
        ax.set_xlabel("Experiment", fontsize=8)
        ax.set_ylabel("PSNR (dB)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with g2:
        st.markdown("**SSIM Across Experiments**")
        fig, ax = plt.subplots(figsize=(5.0, 2.9))
        ax.plot(x, linear_ssim, marker="o", markersize=3, linewidth=1.5, label="Linear")
        ax.plot(x, slomo_ssim, marker="o", markersize=3, linewidth=1.5, label="Super SloMo")
        ax.plot(x, rife_ssim, marker="o", markersize=3, linewidth=1.5, label="RIFE")
        ax.set_xlabel("Experiment", fontsize=8)
        ax.set_ylabel("SSIM", fontsize=8)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    g3, g4 = st.columns(2)
    with g3:
        st.markdown("**Average PSNR**")
        fig, ax = plt.subplots(figsize=(5.0, 2.9))
        ax.bar(["Linear", "SloMo", "RIFE"], [avg_linear["PSNR"], avg_slomo["PSNR"], avg_rife["PSNR"]])
        ax.set_ylabel("PSNR (dB)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with g4:
        st.markdown("**Average Reconstruction Error**")
        error_names = ["MSE", "MAE", "RMSE"]
        linear_errors = [avg_linear["MSE"], avg_linear["MAE"], avg_linear["RMSE"]]
        slomo_errors = [avg_slomo["MSE"], avg_slomo["MAE"], avg_slomo["RMSE"]]
        rife_errors = [avg_rife["MSE"], avg_rife["MAE"], avg_rife["RMSE"]]
        positions = np.arange(len(error_names))
        width = 0.25
        fig, ax = plt.subplots(figsize=(5.0, 2.9))
        ax.bar(positions - width, linear_errors, width, label="Linear")
        ax.bar(positions, slomo_errors, width, label="SloMo")
        ax.bar(positions + width, rife_errors, width, label="RIFE")
        ax.set_xticks(positions)
        ax.set_xticklabels(error_names, fontsize=8)
        ax.set_ylabel("Error", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=7)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.caption("The charts summarize model performance across the evaluated temporal interpolation experiments.")
