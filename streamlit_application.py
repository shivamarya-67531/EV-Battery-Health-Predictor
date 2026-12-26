import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import load_model

# Page setup
st.set_page_config(page_title="EV Battery Health Predictor", layout="wide")

st.title("⚡ EV Li-ion BATTERY INTELLIGENCE")
st.subheader("AI-Powered Li-ion Battery Health Monitoring & Prediction")
st.write(
    "An intelligent analytics platform for predicting "
    "EV Li-ion battery State of Health (SoH), Remaining Useful Life (RUL), "
    "and battery degradation using Machine Learning and Deep Learning."
)
st.info(
    "Dataset: NASA Ames PCoE Lithium-Ion Battery Aging Dataset"
)
st.divider()

# Load datasets, models, and compute real metrics live (cached so it only runs once on startup)
@st.cache_resource
def load_all():
    # Dataset 1: Cycle-level tabular data
    df = pd.read_csv("battery_cycle_level_dataset_CLEAN_FINAL.csv")
    features = ["cycle", "voltage", "temperature"]
    X = df[features]

    # Train/test split for SoH and RUL
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
        X, df["soh"], test_size=0.2, random_state=42
    )
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, df["rul"], test_size=0.2, random_state=42
    )

    # Scale for Linear Regression
    std_scaler = StandardScaler()
    X_train_s_scaled = std_scaler.fit_transform(X_train_s)
    X_train_r_scaled = std_scaler.transform(X_train_r)

    # Fit tabular models
    soh_models = {
        "Linear Regression": LinearRegression().fit(X_train_s_scaled, y_train_s),
        "Random Forest": RandomForestRegressor(random_state=42).fit(X_train_s, y_train_s),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42).fit(X_train_s, y_train_s),
    }

    rul_models = {
        "Linear Regression": LinearRegression().fit(X_train_r_scaled, y_train_r),
        "Random Forest": RandomForestRegressor(random_state=42).fit(X_train_r, y_train_r),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42).fit(X_train_r, y_train_r),
    }

    # Dataset 2: Unseen battery B0018 + saved LSTM model
    db = pd.read_csv("metadata.csv")
    b18 = db[(db["battery_id"] == "B0018") & (db["type"] == "discharge")].copy()
    b18["Capacity"] = pd.to_numeric(b18["Capacity"], errors="coerce")
    b18 = b18.dropna(subset=["Capacity"]).reset_index(drop=True)
    b18["soh"] = b18["Capacity"] / b18["Capacity"].iloc[0]

    lstm_model = load_model("lstm_model.keras")
    lstm_scaler = joblib.load("lstm_scaler.pkl")

    # Build LSTM predictions on B0018
    window = 10
    scaled_18 = lstm_scaler.transform(b18[["soh"]].values)
    X_18, y_18 = [], []
    for i in range(len(scaled_18) - window):
        X_18.append(scaled_18[i : i + window])
        y_18.append(scaled_18[i + window])
    X_18 = np.array(X_18)
    y_18 = np.array(y_18)

    preds_18 = lstm_scaler.inverse_transform(lstm_model.predict(X_18, verbose=0))
    actual_18 = lstm_scaler.inverse_transform(y_18)

    # Calculate SoH metrics live
    metrics_soh = {}
    for name, m in soh_models.items():
        X_eval = std_scaler.transform(X_test_s) if name == "Linear Regression" else X_test_s
        p = m.predict(X_eval)
        metrics_soh[name] = {
            "MAE": round(mean_absolute_error(y_test_s, p), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test_s, p))), 4),
            "R2": round(r2_score(y_test_s, p), 4),
        }

    metrics_soh["LSTM (Time-Series)"] = {
        "MAE": round(mean_absolute_error(actual_18, preds_18), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(actual_18, preds_18))), 4),
        "R2": round(r2_score(actual_18, preds_18), 4),
    }

    # Calculate RUL metrics live
    metrics_rul = {}
    for name, m in rul_models.items():
        X_eval = std_scaler.transform(X_test_r) if name == "Linear Regression" else X_test_r
        p = m.predict(X_eval)
        metrics_rul[name] = {
            "MAE": round(mean_absolute_error(y_test_r, p), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test_r, p))), 4),
            "R2": round(r2_score(y_test_r, p), 4),
        }

    return df, std_scaler, soh_models, rul_models, actual_18, preds_18, metrics_soh, metrics_rul

df, std_scaler, soh_models, rul_models, actual_18, preds_18, metrics_soh, metrics_rul = load_all()

# --- Sidebar Inputs ---
st.sidebar.title("⚡ Battery Controls")
st.sidebar.caption("EV Battery Intelligence System")
st.sidebar.divider()
st.sidebar.subheader("ML Model Selection")

selected_model = st.sidebar.selectbox(
    "Select Model",
    ["Random Forest", "Gradient Boosting", "Linear Regression", "LSTM (Time-Series)"]
)

st.sidebar.subheader("Battery Input Features")
cycle_in = st.sidebar.slider("Cycle Number (cycle)", int(df["cycle"].min()), int(df["cycle"].max()), 50)
voltage_in = st.sidebar.slider("Avg Discharge Voltage (V)", float(round(df["voltage"].min(), 2)), float(round(df["voltage"].max(), 2)), 3.5)
temp_in = st.sidebar.slider("Avg Temperature (°C)", float(round(df["temperature"].min(), 1)), float(round(df["temperature"].max(), 1)), 25.0)
eol_thresh = st.sidebar.number_input("End-of-Life (EoL) Threshold (%)", value=80.0, min_value=60.0, max_value=90.0)

# --- Prediction Logic ---
if selected_model != "LSTM (Time-Series)":
    inp = pd.DataFrame([[cycle_in, voltage_in, temp_in]], columns=["cycle", "voltage", "temperature"])
    if selected_model == "Linear Regression":
        inp_used = std_scaler.transform(inp)
    else:
        inp_used = inp

    pred_soh = float(soh_models[selected_model].predict(inp_used)[0]) * 100
    pred_rul = max(0, int(round(rul_models[selected_model].predict(inp_used)[0])))
    r2_val = metrics_soh[selected_model]["R2"]
else:
    idx = min(cycle_in, len(preds_18) - 1)
    pred_soh = float(preds_18[idx][0]) * 100
    pred_rul = max(0, int(len(preds_18) - idx))
    r2_val = metrics_soh[selected_model]["R2"]

# Health status label
if pred_soh >= eol_thresh:
    status = "Healthy"
elif pred_soh >= eol_thresh - 10:
    status = "Degrading"
else:
    status = "Critical"

# ==========================================
# BATTERY HEALTH DASHBOARD
# ==========================================

st.subheader("🔋 Battery Health Overview")

# Two-column layout: 40% Gauge | 60% KPIs
left_col, right_col = st.columns([2, 3])

# ==========================================
# LEFT SIDE - BATTERY HEALTH GAUGE
# ==========================================

with left_col:
    st.markdown("### Battery State of Health")
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pred_soh,
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#00D4FF"},
                "steps": [
                    {"range": [0, 70], "color": "#FF4D5A"},
                    {"range": [70, 80], "color": "#FFB547"},
                    {"range": [80, 100], "color": "#39E58C"}
                ],
                "threshold": {
                    "line": {"color": "white", "width": 4},
                    "thickness": 0.8,
                    "value": eol_thresh
                }
            }
        )
    )
    fig_gauge.update_layout(
        paper_bgcolor="#08111F",
        font={"color": "white"},
        height=350,
        margin=dict(l=20, r=20, t=40, b=10)
    )
    st.plotly_chart(
        fig_gauge,
        use_container_width=True
    )

# ==========================================
# RIGHT SIDE - THREE KPI CARDS
# ==========================================

with right_col:
    st.markdown("### Battery Performance Metrics")
    k1, k2, k3 = st.columns(3)

    with k1:
        st.metric(
            "⏳ Remaining Useful Life",
            f"{pred_rul} Cycles"
        )
    with k2:
        st.metric(
            "⚡ Health Status",
            status
        )
    with k3:
        st.metric(
            "🎯 Model R² Score",
            f"{r2_val:.4f}"
        )

    st.divider()
    st.markdown("### Selected Model")
    st.info(f"Currently Active: **{selected_model}**")
    st.markdown(
        f"**End-of-Life Threshold:** {eol_thresh:.1f}%"
    )
st.divider()

# --- Top KPI Cards ---
# c1, c2, c3, c4 = st.columns(4)
# c1.metric("Predicted SoH", f"{pred_soh:.2f}%")
# c2.metric("Estimated RUL", f"{pred_rul} cycles")
# c3.metric("Health Status", status)
# c4.metric(f"{selected_model} R²", f"{r2_val:.4f}")

# st.divider()
# st.subheader("📊 Battery Health Overview")
# c1, c2, c3, c4 = st.columns(4)
# with c1:
#     st.metric(
#         label="🔋 Predicted SoH",
#         value=f"{pred_soh:.2f}%",
#         help="Predicted State of Health of the battery"
#     )
# with c2:
#     st.metric(
#         label="⏳ Remaining Useful Life",
#         value=f"{pred_rul} Cycles",
#         help="Estimated remaining battery cycles"
#     )
# with c3:
#     st.metric(
#         label="⚡ Battery Status",
#         value=status,
#         help="Current battery health classification"
#     )
# with c4:
#     st.metric(
#         label="🎯 Model R² Score",
#         value=f"{r2_val:.4f}",
#         help="Model prediction accuracy indicator"
#     )
# st.divider()

# --- Tabs ---
tab1, tab2, tab3 = st.tabs([
    "🔋 Battery Prediction",
    "📈 Model Benchmarking",
    "📂 Dataset Explorer"
])

# with tab1:
#     st.subheader("SoH Degradation Trajectory vs. EoL Threshold")
#     fig, ax = plt.subplots(figsize=(9, 4))

#     if selected_model != "LSTM (Time-Series)":
#         ax.scatter(df["cycle"], df["soh"] * 100, alpha=0.45, s=18, label="NASA Dataset Cycles")
#         ax.scatter([cycle_in], [pred_soh], color="red", s=100, zorder=5, label="Current Prediction")
#         ax.set_xlabel("Cycle Number")
#     else:
#         ax.plot(actual_18 * 100, label="Actual SoH (Unseen B0018)", linewidth=2)
#         ax.plot(preds_18 * 100, "--", label="LSTM Predicted SoH", linewidth=2)
#         ax.set_xlabel("Test Cycle Index (B0018)")

#     ax.axhline(y=eol_thresh, color="orange", linestyle="--", label=f"{eol_thresh:.0f}% EoL Threshold")
#     ax.set_ylabel("State of Health (SoH %)")
#     ax.legend()
#     ax.grid(alpha=0.3)
#     st.pyplot(fig)

#     if selected_model == "LSTM (Time-Series)":
#         st.info("LSTM takes the last 10 cycles of SoH as input to forecast the next cycle, trained on B0005, B0006, B0007 and tested on unseen B0018.")

with tab1:
    st.subheader("Battery Degradation Analysis")
    st.caption(
        "Visualizing State of Health degradation "
        "and End-of-Life threshold."
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    # Keep your existing plotting logic here.
    if selected_model != "LSTM (Time-Series)":
        ax.scatter(df["cycle"], df["soh"] * 100, alpha=0.45, s=18, label="NASA Dataset Cycles")
        ax.scatter([cycle_in], [pred_soh], color="red", s=100, zorder=5, label="Current Prediction")
        ax.set_xlabel("Cycle Number")
    else:
        ax.plot(actual_18 * 100, label="Actual SoH (Unseen B0018)", linewidth=2)
        ax.plot(preds_18 * 100, "--", label="LSTM Predicted SoH", linewidth=2)

    ax.set_facecolor("#14243A")
    fig.patch.set_facecolor("#08111F")

    ax.tick_params(colors="white")
    ax.set_xlabel("Battery Cycle Number", fontsize=12, fontweight="bold")
    ax.set_ylabel("State of Health (SoH %)", fontsize=12, fontweight="bold")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")

    ax.legend()
    ax.grid(alpha=0.2)

    st.pyplot(fig)

    if selected_model == "LSTM (Time-Series)":
        st.info("LSTM takes the last 10 cycles of SoH as input to forecast the next cycle, trained on B0005, B0006, B0007 and tested on unseen B0018.")

# with tab2:
#     st.subheader("Model Comparison (SoH Prediction)")
#     bench_df = pd.DataFrame(metrics_soh).T.reset_index().rename(columns={"index": "Model"})
#     st.dataframe(bench_df, use_container_width=True, hide_index=True)

#     fig2, ax2 = plt.subplots(figsize=(8, 3.8))
#     x = np.arange(len(bench_df["Model"]))
#     width = 0.35
#     ax2.bar(x - width/2, bench_df["MAE"], width, label="MAE")
#     ax2.bar(x + width/2, bench_df["RMSE"], width, label="RMSE")
#     ax2.set_xticks(x)
#     ax2.set_xticklabels(bench_df["Model"], rotation=15)
#     ax2.set_ylabel("Error (SoH)")
#     ax2.set_title("MAE & RMSE Comparison (Lower is Better)")
#     ax2.legend()
#     ax2.grid(axis="y", alpha=0.3)
#     st.pyplot(fig2)

#     st.subheader("RUL Prediction Benchmark (Tabular Models)")
#     rul_df = pd.DataFrame(metrics_rul).T.reset_index().rename(columns={"index": "Model"})
#     st.dataframe(rul_df, use_container_width=True, hide_index=True)

with tab2:

    st.subheader("🤖 Machine Learning Model Performance")
    st.caption("Comparison of different models for SoH prediction.")
    bench_df = pd.DataFrame(metrics_soh).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(
        bench_df,
        use_container_width=True,
        hide_index=True
    )
    st.divider()
    st.subheader("📊 Prediction Error Comparison")

    fig2, ax2 = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(bench_df["Model"]))
    width = 0.35
    ax2.bar(x - width/2, bench_df["MAE"], width, label="MAE")
    ax2.bar(x + width/2, bench_df["RMSE"], width, label="RMSE")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bench_df["Model"], rotation=15)
    ax2.set_ylabel("Error (SoH)")
    ax2.set_title("MAE & RMSE Comparison (Lower is Better)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    st.pyplot(fig2)

    st.divider()
    st.subheader("⏳ Remaining Useful Life Benchmark")
    rul_df = pd.DataFrame(metrics_rul).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(
        rul_df,
        use_container_width=True,
        hide_index=True
    )

with tab3:
    st.subheader("📂 Battery Dataset Explorer")
    st.write("Explore the NASA battery cycle-level dataset.")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", len(df))

    with col2:
        st.metric("Total Features/Columns", len(df.columns))

    with col3:
        st.metric("Battery Cycles", df["cycle"].nunique())
    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )
    st.subheader("Dataset Statistics")
    st.dataframe(
        df.describe(),
        use_container_width=True
    )
    st.download_button(
        "⬇️ Download Dataset",
        data=df.to_csv(index=False),
        file_name="EV_Battery_Dataset.csv",
        mime="text/csv"
    )

# CUSTOM CSS - EV BATTERY DASHBOARD

st.markdown("""
<style>

/* Main Application Background */
.stApp {
    background: linear-gradient(
        135deg,
        #08111F 0%,
        #101D30 50%,
        #08111F 100%
    );
    color: #F1F5F9;
}

/* Remove Top Header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Main Content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Main Title */
h1 {
    color: #00D4FF !important;
    font-weight: 800 !important;
    letter-spacing: 1px;
}

/* Subheadings */
h2, h3 {
    color: #E2F3FF !important;
    font-weight: 700 !important;
}

/* Paragraphs */
p {
    color: #B8C7D9;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101D30,
        #0B1626
    );
    border-right: 1px solid #1E3A56;
}

/* Sidebar Heading */
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #00D4FF !important;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #14243A,
        #1B304A
    );

    border: 1px solid #24506B;
    padding: 20px;
    border-radius: 14px;

    box-shadow: 0 4px 15px rgba(0, 212, 255, 0.08);

    transition: all 0.3s ease;
}

/* Metric Card Hover */
div[data-testid="stMetric"]:hover {
    border-color: #00D4FF;
    transform: translateY(-4px);

    box-shadow: 0 8px 25px rgba(0, 212, 255, 0.15);
}

/* Metric Labels */
div[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-size: 14px;
}

/* Metric Values */
div[data-testid="stMetricValue"] {
    color: #00D4FF !important;
    font-weight: 800;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #94A3B8 !important;
    font-weight: 600;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #00D4FF !important;
    border-bottom: 2px solid #00D4FF;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        90deg,
        #007FA3,
        #00D4FF
    );

    color: #08111F;
    border: none;
    border-radius: 8px;
    font-weight: 700;

    transition: 0.3s;
}

.stButton > button:hover {
    box-shadow: 0 0 15px rgba(0, 212, 255, 0.5);
    border: none;
}

/* Input Fields */
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stSlider {
    border-radius: 8px;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #24506B;
    border-radius: 10px;
}

/* Divider */
hr {
    border-color: #24506B;
}

/* Info Boxes */
div[data-testid="stAlert"] {
    background: #14243A;
    border: 1px solid #00A6CC;
    border-radius: 10px;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #08111F;
}

::-webkit-scrollbar-thumb {
    background: #24506B;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)