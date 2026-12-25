import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Optional: uncomment when plugging in your trained Scikit-learn models
# import joblib

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="EV Battery Health & Degradation Predictor",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# 2. DATA & MODEL PLACEHOLDERS (Replace with your actual CSV & joblib files)
# -----------------------------------------------------------------------------
@st.cache_data
def load_data():
    # TODO: Replace with: return pd.read_csv("your_cleaned_ev_battery_data.csv")
    rng = np.random.default_rng(42)
    n = 7000
    cycles = rng.integers(1, 2000, size=n)
    internal_res = 0.05 + (cycles / 2000) * 0.12 + rng.normal(0, 0.005, n)
    ambient_temp = rng.normal(28, 6, n).clip(10, 48)
    soh = (100 - (cycles / 2000) * 28 - (internal_res - 0.05) * 40 + rng.normal(0, 1.0, n)).clip(60, 100)
    return pd.DataFrame({
        "count_cycle": cycles,
        "internal_resistance": internal_res,
        "ambient_temp_C": ambient_temp,
        "SoH": soh,
    })

df = load_data()

# Metrics matching your resume (replace with live evaluation dict if needed)
MODEL_METRICS = {
    "Linear Regression": {"R2": 0.9884, "MAE": 1.091, "RMSE": 1.368},
    "Random Forest":     {"R2": 0.9862, "MAE": 1.184, "RMSE": 1.492},
    "Gradient Boosting": {"R2": 0.9879, "MAE": 1.112, "RMSE": 1.401},
}

def predict_soh(model_name, cycle_count, internal_res, ambient_temp):
    """
    TODO: Replace with your actual model prediction:
    model = joblib.load(f"models/{model_name.lower().replace(' ', '_')}.pkl")
    return float(model.predict([[cycle_count, internal_res, ambient_temp]])[0])
    """
    base = 100 - (cycle_count / 2000) * 28 - (internal_res - 0.05) * 40 - (ambient_temp - 25) * 0.05
    offset = {"Linear Regression": 0.0, "Random Forest": -0.35, "Gradient Boosting": 0.15}[model_name]
    return float(np.clip(base + offset, 50.0, 100.0))

# -----------------------------------------------------------------------------
# 3. SIDEBAR: INTERACTIVE "WHAT-IF" PREDICTOR
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Predictor Controls")
    selected_model = st.selectbox(
        "Select ML Model",
        list(MODEL_METRICS.keys()),
        index=0,
    )

    st.markdown("---")
    st.subheader("Battery Input Features")
    cycle_input = st.slider("Cycle Count (`count_cycle`)", min_value=0, max_value=2000, value=650, step=10)
    res_input = st.slider("Internal Resistance (Ω)", min_value=0.04, max_value=0.20, value=0.09, step=0.005)
    temp_input = st.slider("Ambient Temperature (°C)", min_value=10.0, max_value=50.0, value=28.0, step=0.5)

    st.markdown("---")
    eol_threshold = st.number_input("End-of-Life (EoL) Threshold (%)", value=80.0, min_value=60.0, max_value=90.0, step=1.0)
    st.caption("Dataset: 7,000 operational cycle records | 29 features (80/20 split)")

# Run prediction
pred_soh = predict_soh(selected_model, cycle_input, res_input, temp_input)
deg_rate_per_cycle = 28.0 / 2000.0  # Replace with your model's slope/RUL estimator
remaining_cycles = max(0, int((pred_soh - eol_threshold) / deg_rate_per_cycle))
metrics = MODEL_METRICS[selected_model]

# -----------------------------------------------------------------------------
# 4. MAIN HEADER & KPI ROW
# -----------------------------------------------------------------------------
st.title("🔋 AI-Based EV Battery Health & Degradation Prediction")
st.caption("Predicting lithium-ion State of Health (SoH) and Remaining Useful Life (RUL) before the 80% End-of-Life threshold.")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    status_label = "Healthy" if pred_soh >= 85 else ("Near EoL" if pred_soh >= eol_threshold else "Below EoL")
    st.metric(
        label="Predicted SoH",
        value=f"{pred_soh:.2f}%",
        delta=status_label,
        delta_color="normal" if pred_soh >= eol_threshold else "inverse",
    )

with kpi2:
    st.metric(
        label="Estimated RUL (Cycles Left)",
        value=f"{remaining_cycles} cycles",
        delta=f"To {eol_threshold:.0f}% EoL",
    )

with kpi3:
    st.metric(
        label=f"{selected_model} R²",
        value=f"{metrics['R2']:.4f}",
        delta="80/20 test split",
    )

with kpi4:
    st.metric(
        label="Error (MAE / RMSE)",
        value=f"{metrics['MAE']:.3f}",
        delta=f"RMSE: {metrics['RMSE']:.3f}",
        delta_color="off",
    )

st.markdown("---")

# -----------------------------------------------------------------------------
# 5. MAIN TABS
# -----------------------------------------------------------------------------
tab_pred, tab_bench, tab_eda = st.tabs([
    "📈 Prediction & EoL Curve",
    "🤖 Model Benchmarking",
    "🔬 Degradation Drivers & EDA",
])

# --- TAB 1: PREDICTION & EOL CURVE ---
with tab_pred:
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("SoH Degradation Trajectory vs. 80% EoL")
        fig, ax = plt.subplots(figsize=(8, 4))
        sample_df = df.sample(min(1000, len(df)), random_state=42)
        ax.scatter(sample_df["count_cycle"], sample_df["SoH"], alpha=0.25, s=12, label="Operational Cycles (Sample)")
        ax.scatter([cycle_input], [pred_soh], color="red", s=120, zorder=5, label="Current Prediction")
        ax.axhline(eol_threshold, color="darkorange", linestyle="--", linewidth=2, label=f"{eol_threshold:.0f}% EoL Threshold")
        ax.set_xlabel("Cycle Count")
        ax.set_ylabel("State of Health (SoH %)")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    with col_right:
        st.subheader("Health Summary")
        if pred_soh >= 85:
            st.success(f"**Status: Healthy** — Battery is operating well above the {eol_threshold:.0f}% EoL threshold.")
        elif pred_soh >= eol_threshold:
            st.warning(f"**Status: Near EoL** — Approaching replacement window (~{remaining_cycles} cycles left).")
        else:
            st.error(f"**Status: Below EoL** — Predicted SoH ({pred_soh:.2f}%) is under the {eol_threshold:.0f}% threshold.")

        st.markdown("**Active Input Snapshot**")
        st.dataframe(
            pd.DataFrame({
                "Feature": ["Cycle Count", "Internal Resistance (Ω)", "Ambient Temp (°C)", "Active Model"],
                "Value": [str(cycle_input), f"{res_input:.3f}", f"{temp_input:.1f}", selected_model],
            }),
            hide_index=True,
            use_container_width=True,
        )

# --- TAB 2: MODEL BENCHMARKING ---
with tab_bench:
    st.subheader("Model Comparison (80/20 Train-Test Split)")
    bench_df = pd.DataFrame.from_dict(MODEL_METRICS, orient="index").reset_index()
    bench_df.columns = ["Model", "R2", "MAE", "RMSE"]
    st.dataframe(bench_df, hide_index=True, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**MAE & RMSE Comparison**")
        fig_err, ax_err = plt.subplots(figsize=(6, 4))
        x = np.arange(len(bench_df))
        width = 0.35
        ax_err.bar(x - width / 2, bench_df["MAE"], width, label="MAE")
        ax_err.bar(x + width / 2, bench_df["RMSE"], width, label="RMSE")
        ax_err.set_xticks(x)
        ax_err.set_xticklabels(bench_df["Model"], rotation=10)
        ax_err.set_ylabel("Error Value")
        ax_err.legend()
        ax_err.grid(axis="y", alpha=0.3)
        st.pyplot(fig_err)

    with c2:
        st.markdown("**Residual Distribution (Simulated Example)**")
        fig_res, ax_res = plt.subplots(figsize=(6, 4))
        # TODO: Replace with actual y_test - y_pred residuals
        residuals = np.random.default_rng(42).normal(0, metrics["RMSE"], 1000)
        sns.histplot(residuals, kde=True, ax=ax_res, color="steelblue")
        ax_res.axvline(0, color="red", linestyle="--")
        ax_res.set_xlabel("Prediction Error (Actual - Predicted SoH %)")
        st.pyplot(fig_res)

# --- TAB 3: DEGRADATION DRIVERS & EDA ---
with tab_eda:
    st.subheader("Correlation Analysis & Data Quality")
    st.info(
        "To prevent **target data leakage**, collinear target-derived columns were identified via "
        "Pearson correlation and removed prior to training. Outliers across the 7,000 records were "
        "cleaned using the **IQR method**."
    )

    eda1, eda2 = st.columns(2)
    with eda1:
        st.markdown("**Pearson Correlation Heatmap**")
        fig_corr, ax_corr = plt.subplots(figsize=(6, 4))
        sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax_corr)
        st.pyplot(fig_corr)

    with eda2:
        st.markdown("**SoH vs. Internal Resistance**")
        fig_ir, ax_ir = plt.subplots(figsize=(6, 4))
        sample_ir = df.sample(min(1000, len(df)), random_state=42)
        ax_ir.scatter(sample_ir["internal_resistance"], sample_ir["SoH"], alpha=0.25, s=12, color="purple")
        ax_ir.axhline(eol_threshold, color="darkorange", linestyle="--", label=f"{eol_threshold:.0f}% EoL")
        ax_ir.set_xlabel("Internal Resistance (Ω)")
        ax_ir.set_ylabel("SoH (%)")
        ax_ir.legend()
        ax_ir.grid(alpha=0.3)
        st.pyplot(fig_ir)
