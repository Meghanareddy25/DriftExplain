
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

REPORT_JSON = REPORTS / "final_experimental_report.json"
DRIFT_CSV = REPORTS / "final_drift_summary.csv"
BATCH_CSV = REPORTS / "final_batch_comparison.csv"
SHAP_CSV = REPORTS / "final_shap_summary.csv"
MARKDOWN_REPORT = REPORTS / "final_experimental_report.md"

EXPLANATION_FILE = (
    REPORTS / "gemini_explanations" / "sudden_drift_batch_06.txt"
)
VERIFICATION_FILE = (
    REPORTS
    / "gemini_explanations"
    / "sudden_drift_batch_06_verification.json"
)

SHAP_PLOT = REPORTS / "shap_reference_vs_sudden_drift.png"
SHAP_TOP_PLOT = REPORTS / "shap_top_10_features.png"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DriftExplain | ML Monitoring",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
        .main {
            background-color: #f7f9fc;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        .project-header {
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            background: linear-gradient(120deg, #14213d, #253b65);
            color: white;
            margin-bottom: 1.5rem;
        }

        .project-header h1 {
            color: white;
            margin-bottom: 0.3rem;
        }

        .project-header p {
            color: #dbe5f5;
            margin-bottom: 0;
        }

        div[data-testid="stMetric"] {
            background-color: white;
            border: 1px solid #e6eaf0;
            padding: 15px;
            border-radius: 12px;
        }

        .section-note {
            color: #64748b;
            font-size: 0.9rem;
        }

        h2, h3 {
            color: #172554;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_text(path):
    return path.read_text(encoding="utf-8")


def require_file(path):
    if not path.exists():
        st.error(f"Required project file not found: {path}")
        st.stop()


for required_file in [
    REPORT_JSON,
    DRIFT_CSV,
    BATCH_CSV,
    SHAP_CSV,
    VERIFICATION_FILE,
]:
    require_file(required_file)


report = load_json(REPORT_JSON)
drift_df = load_csv(DRIFT_CSV)
batch_df = load_csv(BATCH_CSV)
shap_df = load_csv(SHAP_CSV)
verification = load_json(VERIFICATION_FILE)

verification_summary = verification["summary"]


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📊 DriftExplain")
st.sidebar.caption("Machine Learning Drift Monitoring")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Drift Monitoring",
        "Model Performance",
        "Feature Explainability",
        "GenAI Explanation",
        "Methodology",
    ],
)

st.sidebar.divider()

st.sidebar.markdown("### Experiment Configuration")
st.sidebar.write("**Dataset:** UCI Adult Income")
st.sidebar.write("**Model:** Random Forest")
st.sidebar.write("**Features:** 14")
st.sidebar.write("**Scenarios:** 2")
st.sidebar.write("**Batches:** 20")

st.sidebar.divider()
st.sidebar.caption(
    "M.Tech Major Project | Evidence-Grounded Generative Explanations"
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="project-header">
        <h1>DriftExplain</h1>
        <p>
            Understanding Machine Learning Drift Through
            Feature-Level Analysis and Generative Explanations
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def percentage(value):
    return f"{float(value) * 100:.2f}%"


def get_scenario_data(scenario):
    return batch_df[batch_df["scenario"] == scenario].copy()


def show_download_report():
    if MARKDOWN_REPORT.exists():
        st.download_button(
            label="Download Experimental Report",
            data=MARKDOWN_REPORT.read_text(encoding="utf-8"),
            file_name="final_experimental_report.md",
            mime="text/markdown",
        )


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.subheader("Project Overview")

    st.write(
        """
        DriftExplain is an experimental framework for monitoring
        changes in machine learning input data, examining their
        feature-level impact, monitoring predictive performance,
        and generating evidence-grounded natural-language explanations.
        """
    )

    drift_total = int(drift_df["features_detected"].sum())
    batches_with_drift = int(
        (drift_df["features_detected"] > 0).sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Dataset", "Adult Income")
    col2.metric("Features Monitored", "14")
    col3.metric("Batches Evaluated", "20")
    col4.metric("Feature Detections", drift_total)

    st.divider()

    st.subheader("Experimental Scenarios")

    left, right = st.columns(2)

    with left:
        st.markdown("### No Drift")
        st.success("Control scenario")
        st.metric("Total detections", "0")
        st.write(
            "Ten batches are evaluated against the original "
            "reference distribution without intentional feature changes."
        )

    with right:
        st.markdown("### Sudden Drift")
        st.warning("Synthetic drift scenario")
        st.metric("Total detections", drift_total)
        st.write(
            "The first five batches remain unchanged. Feature "
            "modifications are introduced in batches 6 through 10."
        )

    st.divider()

    st.subheader("Drift Detection Across Batches")

    chart_df = drift_df.copy()
    chart_df["batch"] = chart_df["batch"].astype(int)

    fig = px.line(
        chart_df,
        x="batch",
        y="features_detected",
        color="scenario",
        markers=True,
        title="Number of Detected Features per Batch",
        labels={
            "batch": "Batch",
            "features_detected": "Detected Features",
            "scenario": "Scenario",
        },
    )

    fig.update_layout(
        height=400,
        hovermode="x unified",
        legend_title_text="Scenario",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"{batches_with_drift} of 20 scenario-batch records "
        "contained at least one detected feature."
    )

    st.divider()

    st.subheader("Batch 6 — Key Findings")

    batch6 = report["batch6"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Features Detected",
        batch6["detected_feature_count"],
        "out of 14",
    )

    col2.metric(
        "Accuracy",
        percentage(batch6["performance"]["accuracy"]),
    )

    col3.metric(
        "ROC AUC",
        f'{batch6["performance"]["roc_auc"]:.4f}',
    )

    st.write(
        "**Detected features:** "
        + ", ".join(batch6["detected_features"])
    )

    st.info(
        "The experiment uses synthetic covariate-shift modifications. "
        "The results do not establish concept drift or a causal "
        "relationship between drift and performance."
    )

    show_download_report()


# ============================================================
# DRIFT MONITORING
# ============================================================

elif page == "Drift Monitoring":

    st.subheader("Drift Detection Monitoring")

    st.write(
        """
        The drift detection pipeline compares each incoming batch
        against the original reference distribution. Numerical and
        categorical features are evaluated using statistical tests
        and Population Stability Index (PSI).
        """
    )

    scenario_filter = st.selectbox(
        "Select scenario",
        ["Both", "no_drift", "sudden_drift"],
    )

    if scenario_filter == "Both":
        filtered = drift_df.copy()
    else:
        filtered = drift_df[
            drift_df["scenario"] == scenario_filter
        ].copy()

    filtered["batch"] = filtered["batch"].astype(int)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Batches displayed",
        len(filtered),
    )

    col2.metric(
        "Feature detections",
        int(filtered["features_detected"].sum()),
    )

    col3.metric(
        "Mean PSI",
        f'{filtered["average_psi"].mean():.5f}',
    )

    st.divider()

    st.markdown("### Feature Detection by Batch")

    fig = px.bar(
        filtered,
        x="batch",
        y="features_detected",
        color="scenario",
        barmode="group",
        text="features_detected",
        labels={
            "batch": "Batch",
            "features_detected": "Detected Features",
            "scenario": "Scenario",
        },
    )

    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Average PSI by Batch")

    fig = px.line(
        filtered,
        x="batch",
        y="average_psi",
        color="scenario",
        markers=True,
        labels={
            "batch": "Batch",
            "average_psi": "Average PSI",
            "scenario": "Scenario",
        },
    )

    fig.add_hline(
        y=0.10,
        line_dash="dash",
        annotation_text="PSI reference level: 0.10",
    )

    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "The 0.10 line is a commonly used PSI interpretation "
        "reference, not the sole drift decision criterion. "
        "The implementation also considers statistical tests."
    )

    st.markdown("### Batch-Level Drift Results")

    display_columns = [
        "scenario",
        "batch",
        "features_tested",
        "features_detected",
        "statistical_detections",
        "high_psi_features",
        "average_psi",
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Drift Detection Method")

    st.markdown(
        """
        - **Numerical features:** Kolmogorov-Smirnov test and PSI.
        - **Categorical features:** Chi-square test and PSI.
        - **Multiple testing:** Benjamini-Hochberg correction.
        - **Decision:** Statistical significance or configured PSI
          threshold.
        - **Reference:** Original training distribution.
        """
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.subheader("Model Performance Monitoring")

    st.write(
        """
        The fixed Random Forest baseline is evaluated on incoming
        batches. The dashboard compares classification metrics
        across no-drift and sudden-drift scenarios.
        """
    )

    performance = report["scenario_average_performance"]
    performance_df = pd.DataFrame(performance)

    metric_options = {
        "Accuracy": "average_accuracy",
        "Precision": "average_precision",
        "Recall": "average_recall",
        "F1 Score": "average_f1",
        "ROC AUC": "average_roc_auc",
    }

    selected_metric = st.selectbox(
        "Select performance metric",
        list(metric_options.keys()),
    )

    metric_column = metric_options[selected_metric]

    fig = px.bar(
        performance_df,
        x="scenario",
        y=metric_column,
        color="scenario",
        text=performance_df[metric_column].map(
            lambda value: f"{value:.4f}"
        ),
        title=f"Average {selected_metric} by Scenario",
        labels={
            "scenario": "Scenario",
            metric_column: selected_metric,
        },
    )

    fig.update_layout(
        height=400,
        showlegend=False,
        yaxis_range=[0, 1],
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown("### Batch-Level Performance")

    scenario = st.selectbox(
        "Choose scenario for batch comparison",
        ["no_drift", "sudden_drift"],
    )

    selected_batches = get_scenario_data(scenario)

    metric_to_plot = st.selectbox(
        "Metric to display",
        [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ],
    )

    fig = px.line(
        selected_batches,
        x="batch",
        y=metric_to_plot,
        markers=True,
        title=f"{metric_to_plot.upper()} Across Batches",
        labels={
            "batch": "Batch",
            metric_to_plot: metric_to_plot.upper(),
        },
    )

    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown("### Batch 6 Matched-Control Comparison")

    comparison = pd.DataFrame(
        report["batch6"]["matched_control_comparison"]
    )

    comparison["difference_percentage_points"] = (
        comparison["difference_percentage_points"].round(4)
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "The batch-level comparison is descriptive. The observed "
        "differences do not establish that feature drift caused "
        "the performance changes."
    )


# ============================================================
# FEATURE EXPLAINABILITY
# ============================================================

elif page == "Feature Explainability":

    st.subheader("Feature-Level Explainability")

    st.write(
        """
        SHAP mean absolute attribution values are used to compare
        the contribution magnitude of input features to model
        predictions. These values explain model behavior and are
        not themselves drift detection statistics.
        """
    )

    shap_display = shap_df.copy()

    shap_display["absolute_change_magnitude"] = (
        shap_display["absolute_change"].abs()
    )

    shap_display = shap_display.sort_values(
        "absolute_change_magnitude",
        ascending=False,
    )

    st.markdown("### Reference vs Sudden-Drift SHAP")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            y=shap_display["feature"],
            x=shap_display["reference_shap"],
            name="Reference",
            orientation="h",
        )
    )

    fig.add_trace(
        go.Bar(
            y=shap_display["feature"],
            x=shap_display["sudden_drift_shap"],
            name="Sudden Drift",
            orientation="h",
        )
    )

    fig.update_layout(
        barmode="group",
        height=650,
        xaxis_title="Mean Absolute SHAP Value",
        yaxis_title="Feature",
        legend_title="Dataset",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Largest Scenario-Level SHAP Changes")

    top_features = shap_display.head(10)

    fig = px.bar(
        top_features,
        x="absolute_change",
        y="feature",
        orientation="h",
        color="absolute_change",
        color_continuous_midpoint=0,
        labels={
            "absolute_change": "Signed SHAP Change",
            "feature": "Feature",
        },
    )

    fig.update_layout(
        height=500,
        yaxis={"categoryorder": "total ascending"},
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### SHAP Comparison Table")

    st.dataframe(
        shap_display[
            [
                "feature",
                "reference_shap",
                "sudden_drift_shap",
                "absolute_change",
                "percentage_change",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    if SHAP_PLOT.exists():
        st.divider()
        st.markdown("### Generated SHAP Visualization")
        st.image(
            str(SHAP_PLOT),
            caption="Reference vs sudden-drift SHAP comparison",
            use_container_width=True,
        )

    if SHAP_TOP_PLOT.exists():
        st.image(
            str(SHAP_TOP_PLOT),
            caption="Top 10 SHAP features",
            use_container_width=True,
        )

    st.info(
        "The scenario-level SHAP summary combines the sudden-drift "
        "evaluation. It must not be interpreted as batch-6-only "
        "attribution. SHAP comparisons used 50 reference observations "
        "and 50 observations per evaluated batch."
    )


# ============================================================
# GENAI EXPLANATION
# ============================================================

elif page == "GenAI Explanation":

    st.subheader("Evidence-Grounded Generative Explanation")

    st.write(
        """
        Gemini generates a natural-language interpretation from
        structured experimental evidence. It is used to explain
        detected results, not to independently calculate drift
        statistics or make the original drift decision.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Verification Checks",
        verification_summary["total_checks"],
    )

    col2.metric(
        "Passed Checks",
        verification_summary["passed"],
    )

    col3.metric(
        "Evaluation Coverage",
        f'{verification_summary["evaluation_coverage_percent"]:.2f}%',
    )

    st.divider()

    st.markdown("### Claim Verification Summary")

    verification_chart = pd.DataFrame({
        "Status": ["Passed", "Failed", "Not Evaluated"],
        "Checks": [
            verification_summary["passed"],
            verification_summary["failed"],
            verification_summary["not_evaluated"],
        ],
    })

    fig = px.pie(
        verification_chart,
        names="Status",
        values="Checks",
        hole=0.55,
    )

    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.metric(
        "Evaluated-Claim Pass Rate",
        f'{verification_summary["evaluated_claim_score_percent"]:.2f}%',
    )

    st.caption(
        "The pass rate applies only to checks that could be evaluated. "
        "It does not mean the entire explanation has been validated."
    )

    st.divider()

    st.markdown("### Verification Method")

    st.write(
        verification.get(
            "method",
            "Rule-based claim-level verification",
        )
    )

    st.markdown("### Manual Review Flags")

    manual_flags = verification.get("manual_review_flags", [])

    if manual_flags:
        for flag in manual_flags:
            st.warning(str(flag))
    else:
        st.success("No manual review flags were recorded.")

    st.divider()

    st.markdown("### Generated Explanation — Sudden Drift Batch 6")

    if EXPLANATION_FILE.exists():
        explanation = load_text(EXPLANATION_FILE)

        with st.expander("Read complete Gemini explanation", expanded=True):
            st.markdown(explanation)

        st.download_button(
            label="Download Gemini Explanation",
            data=explanation,
            file_name="sudden_drift_batch_06_explanation.txt",
            mime="text/plain",
        )
    else:
        st.error("Generated explanation file was not found.")

    st.info(
        "Only one generated explanation, for sudden-drift batch 6, "
        "was evaluated in this experiment. The results should not "
        "be generalized to multiple explanations."
    )


# ============================================================
# METHODOLOGY
# ============================================================

elif page == "Methodology":

    st.subheader("Experimental Methodology")

    st.markdown("### 1. Dataset")

    st.write(
        """
        The UCI Adult Income dataset is used to evaluate binary
        income classification. The target variable represents
        whether annual income exceeds $50K.
        """
    )

    st.markdown("### 2. Baseline Model")

    st.write(
        """
        A Random Forest classifier is trained using the reference
        training data. The trained baseline model remains fixed
        during the initial drift evaluation.
        """
    )

    st.markdown("### 3. Drift Scenarios")

    st.markdown(
        """
        **No-drift scenario**

        - Ten batches are evaluated without intentional feature changes.
        - Each batch is compared against the original reference data.

        **Sudden-drift scenario**

        - Ten batches are evaluated.
        - Batches 1–5 remain unchanged.
        - Batches 6–10 contain synthetic changes to selected features:
          age, hours-per-week, and workclass.
        """
    )

    st.markdown("### 4. Drift Detection")

    st.markdown(
        """
        - Kolmogorov-Smirnov test for numerical distributions.
        - Chi-square test for categorical distributions.
        - Benjamini-Hochberg correction for multiple comparisons.
        - Population Stability Index for distribution-shift magnitude.
        """
    )

    st.markdown("### 5. Model Performance")

    st.write(
        """
        The fixed model is evaluated using accuracy, precision,
        recall, F1 score and ROC AUC. The metrics are compared
        across incoming batches and between matched scenarios.
        """
    )

    st.markdown("### 6. Explainability")

    st.write(
        """
        SHAP mean absolute feature attributions are compared between
        the reference sample and samples from sudden-drift batches.
        These values describe changes in model attribution magnitude;
        they do not independently measure statistical drift.
        """
    )

    st.markdown("### 7. Generative Explanation")

    st.write(
        """
        Structured evidence is passed to Gemini to generate
        natural-language explanations. A rule-based claim verifier
        checks selected claims against the experimental evidence.
        """
    )

    st.divider()

    st.markdown("### Research Limitations")

    limitations = report.get("limitations", [])

    for limitation in limitations:
        st.warning(limitation)

    st.markdown("### Complete Experimental Report")
    show_download_report()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "DriftExplain | M.Tech Major Project | "
    "Experimental results are loaded from frozen project reports."
)
