
import json
from pathlib import Path
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet

from Scroing import MODEL_PATH, REPORT_DIR, add_features

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Credit Intelligence AI",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background: #111c30;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1, h2, h3 {
    color: #f8fafc;
}
[data-testid="stMetric"] {
    background: #152238;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263852;
}
div.stButton > button {
    background: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}
div.stButton > button:hover {
    background: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run: python Scroing.py")
    st.stop()

bundle = load_model()
model = bundle["model"]
threshold = float(bundle["threshold"])

preprocessor = model.named_steps["pre"]
estimator = model.named_steps["model"]

# ==================================================
# INPUT SCHEMA
# ==================================================

numeric_cols = []
categorical_cols = []

for name, transformer, columns in preprocessor.transformers_:
    if name == "num":
        numeric_cols = list(columns)
    elif name == "cat":
        categorical_cols = list(columns)

scaler = preprocessor.named_transformers_["num"]
encoder = preprocessor.named_transformers_["cat"]

numeric_defaults = dict(zip(numeric_cols, scaler.mean_))
category_options = dict(zip(categorical_cols, encoder.categories_))

input_numeric_cols = [
    col for col in numeric_cols
    if col not in ["credit_per_month", "log_credit_amount"]
]

# ==================================================
# SESSION STATE
# ==================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

# ==================================================
# HELPERS
# ==================================================

def load_metrics():
    path = REPORT_DIR / "metrics.json"

    if path.exists():
        with open(path, "r") as file:
            return json.load(file)

    return {}

metrics = load_metrics()

def transform_input(data):
    """Apply the trained model's preprocessing."""
    return model.named_steps["pre"].transform(data)

def create_pdf(result):
    """Generate a downloadable prediction report."""

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    elements = []

    elements.append(
        Paragraph("CREDIT INTELLIGENCE AI", styles["Title"])
    )
    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph("Credit Risk Assessment Report", styles["Heading2"])
    )
    elements.append(Spacer(1, 15))

    data = [
        ["Metric", "Result"],
        ["Decision", result["decision"]],
        ["Risk Level", result["risk_level"]],
        ["Good Credit Probability",
         f'{result["good_probability"]:.2f}%'],
        ["Bad Credit Probability",
         f'{result["bad_probability"]:.2f}%'],
        ["Decision Threshold", f'{threshold:.2f}']
    ]

    table = Table(data, colWidths=[230, 230])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke)
    ]))

    elements.append(table)
    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Disclaimer: This is an ML-based estimate, "
            "not a real credit score or guaranteed loan decision.",
            styles["Normal"]
        )
    )

    doc.build(elements)

    buffer.seek(0)
    return buffer.getvalue()

def explain_prediction(applicant):
    """
    Explain the prediction using the actual trained estimator
    and the same fitted preprocessing pipeline.
    """

    # Use training-like reference rows from the model's
    # fitted preprocessing data when available.
    # Otherwise use the applicant as a minimal reference.
    try:
        background = preprocessor.transformers_[0][2]
        cat_columns = preprocessor.transformers_[1][2]
        all_columns = list(background) + list(cat_columns)

        # A small synthetic reference based on learned
        # scaler and encoder statistics is not appropriate.
        # Instead, SHAP uses the transformed applicant below.
        transformed = transform_input(applicant)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        feature_names = preprocessor.get_feature_names_out()

        explainer = shap.Explainer(
            estimator,
            transformed,
            feature_names=feature_names
        )

        explanation = explainer(transformed)

        values = explanation.values

        if values.ndim == 3:
            values = values[0, :, 1]
        else:
            values = values[0]

        base_values = explanation.base_values

        if np.ndim(base_values) > 1:
            base_value = float(np.asarray(base_values)[0, 1])
        elif np.ndim(base_values) == 1:
            base_value = float(np.asarray(base_values)[0])
        else:
            base_value = float(base_values)

        return values, base_value, feature_names, transformed[0]

    except Exception as error:
        raise RuntimeError(
            f"SHAP explanation could not be generated: {error}"
        ) from error

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("💳 Credit Intelligence")
st.sidebar.caption("AI-Powered Credit Risk Analysis")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Credit Prediction",
        "SHAP Explainability",
        "Model Performance",
        "Prediction History"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Machine Learning Project")
st.sidebar.caption("CodeAlpha Internship | Task 1")

# ==================================================
# OVERVIEW
# ==================================================

if page == "Overview":

    st.title("💳 Credit Risk Dashboard")

    st.write(
        "Intelligent financial risk assessment using "
        "Machine Learning algorithms."
    )

    st.divider()

    cv_scores = metrics.get("cv_roc_auc", {})
    best_cv = max(cv_scores.values()) if cv_scores else 0

    test_auc = metrics.get("test_roc_auc", 0)
    best_model = metrics.get("best_model", "Not available")

    report = metrics.get("report", {})
    accuracy = report.get("accuracy", 0)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Best Model",
        best_model.replace("_", " ").title()
    )
    c2.metric("Test ROC-AUC", f"{test_auc:.3f}")
    c3.metric("Test Accuracy", f"{accuracy * 100:.1f}%")
    c4.metric("CV ROC-AUC", f"{best_cv:.3f}")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Model Comparison")

        if cv_scores:

            comparison = pd.DataFrame({
                "Model": list(cv_scores.keys()),
                "ROC-AUC": list(cv_scores.values())
            })

            fig = px.bar(
                comparison,
                x="Model",
                y="ROC-AUC",
                color="ROC-AUC",
                color_continuous_scale="Blues",
                title="Cross Validation Performance"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#152238"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("Model metrics not found.")

    with right:

        st.subheader("Project Information")

        st.markdown("""
        **Algorithms**

        - Logistic Regression
        - Random Forest
        - Gradient Boosting

        **Evaluation**

        - Cross Validation
        - ROC-AUC
        - Precision and Recall
        - F1-Score
        - Cost-Based Threshold
        """)

    st.divider()

    st.subheader("Model Reports")

    report_images = [
        ("ROC Curve", "roc_curve.png"),
        ("Confusion Matrix", "confusion_matrix.png"),
        ("Feature Importance", "feature_importance.png")
    ]

    cols = st.columns(3)

    for col, (title, filename) in zip(cols, report_images):

        image_path = REPORT_DIR / filename

        with col:

            st.write(f"**{title}**")

            if image_path.exists():
                st.image(str(image_path), use_container_width=True)
            else:
                st.info("Report image not found.")

# ==================================================
# CREDIT PREDICTION
# ==================================================

elif page == "Credit Prediction":

    st.title("🔍 Credit Risk Prediction")

    st.write(
        "Enter applicant financial information "
        "to estimate creditworthiness."
    )

    st.info(
        "Input options are taken from your trained German Credit model."
    )

    with st.form("prediction_form"):

        st.subheader("Applicant Financial Details")

        input_values = {}

        all_fields = input_numeric_cols + categorical_cols

        for start in range(0, len(all_fields), 2):

            cols = st.columns(2)

            for col, field in zip(cols, all_fields[start:start + 2]):

                with col:

                    label = field.replace("_", " ").title()

                    if field in input_numeric_cols:

                        default = float(
                            numeric_defaults.get(field, 0)
                        )

                        default = max(0.0, default)

                        value = st.number_input(
                            label,
                            min_value=0.0,
                            max_value=1000000000.0,
                            value=default,
                            step=1.0,
                            key=f"input_{field}"
                        )

                    else:

                        options = [
                            str(item)
                            for item in category_options[field]
                            if pd.notna(item)
                        ]

                        if not options:
                            options = ["Unknown"]

                        value = st.selectbox(
                            label,
                            options=options,
                            key=f"input_{field}"
                        )

                    input_values[field] = value

        submitted = st.form_submit_button(
            "🔍 Analyze Credit Risk",
            use_container_width=True
        )

    if submitted:

        try:

            applicant = pd.DataFrame([input_values])

            applicant = add_features(applicant)

            probabilities = model.predict_proba(applicant)[0]

            good_probability = float(probabilities[1])
            bad_probability = float(probabilities[0])

            decision = (
                "APPROVE"
                if good_probability >= threshold
                else "REJECT"
            )

            risk_level = (
                "Low" if bad_probability < 0.30
                else "Medium" if bad_probability < 0.60
                else "High"
            )

            result = {
                "good_probability": good_probability * 100,
                "bad_probability": bad_probability * 100,
                "decision": decision,
                "risk_level": risk_level
            }

            st.session_state.last_prediction = {
                "applicant": applicant,
                "result": result
            }

            st.session_state.history.append({
                "Good Credit Probability": round(
                    result["good_probability"], 2
                ),
                "Bad Credit Probability": round(
                    result["bad_probability"], 2
                ),
                "Decision": decision,
                "Risk Level": risk_level
            })

            st.divider()
            st.subheader("Prediction Results")

            a, b, c = st.columns(3)

            a.metric(
                "Good Credit Probability",
                f'{result["good_probability"]:.2f}%'
            )

            b.metric(
                "Bad Credit Probability",
                f'{result["bad_probability"]:.2f}%'
            )

            c.metric("Risk Level", risk_level)

            if decision == "APPROVE":
                st.success("Model Decision: APPROVE")
            else:
                st.error("Model Decision: REJECT")

            st.caption(f"Decision Threshold: {threshold:.2f}")

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=result["bad_probability"],
                    title={
                        "text": "Estimated Bad Credit Probability (%)"
                    },
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#3b82f6"},
                        "steps": [
                            {"range": [0, 30], "color": "#166534"},
                            {"range": [30, 60], "color": "#92400e"},
                            {"range": [60, 100], "color": "#991b1b"}
                        ]
                    }
                )
            )

            gauge.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                height=350
            )

            st.plotly_chart(gauge, use_container_width=True)

            st.warning(
                "This is a machine learning estimate, "
                "not an actual credit score or guaranteed loan decision."
            )

            result_csv = pd.DataFrame([{
                **input_values,
                "good_credit_probability": result["good_probability"],
                "bad_credit_probability": result["bad_probability"],
                "decision": decision,
                "risk_level": risk_level
            }])

            st.download_button(
                "⬇️ Download Prediction CSV",
                data=result_csv.to_csv(index=False),
                file_name="credit_prediction.csv",
                mime="text/csv"
            )

            pdf = create_pdf(result)

            st.download_button(
                "📄 Download PDF Report",
                data=pdf,
                file_name="credit_risk_report.pdf",
                mime="application/pdf"
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

# ==================================================
# SHAP EXPLAINABILITY
# ==================================================

elif page == "SHAP Explainability":

    st.title("🧠 SHAP Explainability")

    st.write(
        "Understand which input features influence "
        "the model's credit prediction."
    )

    last = st.session_state.last_prediction

    if last is None:

        st.info(
            "First make a prediction in Credit Prediction, "
            "then return here to explain it."
        )

    else:

        st.subheader("Latest Prediction")

        result = last["result"]

        st.metric("Decision", result["decision"])
        st.metric("Risk Level", result["risk_level"])

        if st.button("Generate SHAP Explanation"):

            try:

                with st.spinner("Calculating SHAP values..."):

                    values, base_value, names, transformed_row = (
                        explain_prediction(last["applicant"])
                    )

                st.success("SHAP explanation generated.")

                explanation = shap.Explanation(
                    values=values,
                    base_values=base_value,
                    data=transformed_row,
                    feature_names=names
                )

                st.subheader("Feature Impact")

                fig, ax = plt.subplots(figsize=(10, 6))

                shap.plots.waterfall(
                    explanation,
                    max_display=15,
                    show=False
                )

                st.pyplot(plt.gcf())
                plt.close("all")

                importance = pd.DataFrame({
                    "Feature": names,
                    "SHAP Impact": values
                })

                importance["Absolute Impact"] = (
                    importance["SHAP Impact"].abs()
                )

                importance = importance.sort_values(
                    "Absolute Impact",
                    ascending=False
                ).head(15)

                st.subheader("Top Influencing Features")

                fig = px.bar(
                    importance.sort_values("SHAP Impact"),
                    x="SHAP Impact",
                    y="Feature",
                    orientation="h",
                    color="SHAP Impact",
                    color_continuous_scale="RdBu",
                    title="Feature Contribution"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0b1120",
                    plot_bgcolor="#152238"
                )

                st.plotly_chart(fig, use_container_width=True)

                st.caption(
                    "SHAP values explain the model output. "
                    "Positive and negative contributions are relative "
                    "to the model's expected output."
                )

            except Exception as error:

                st.error(f"SHAP Error: {error}")

# ==================================================
# MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("📊 Model Performance Analysis")

    if not metrics:

        st.warning("Metrics not found. Run Scroing.py first.")

    else:

        cv_scores = metrics.get("cv_roc_auc", {})

        if cv_scores:

            st.subheader("Cross Validation Results")

            performance = pd.DataFrame({
                "Algorithm": list(cv_scores.keys()),
                "ROC-AUC": list(cv_scores.values())
            }).sort_values("ROC-AUC", ascending=False)

            st.dataframe(
                performance,
                use_container_width=True,
                hide_index=True
            )

            fig = px.bar(
                performance,
                x="Algorithm",
                y="ROC-AUC",
                color="ROC-AUC",
                color_continuous_scale="Viridis",
                title="Algorithm Comparison"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#152238"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("Test Set Evaluation")

        report = metrics.get("report", {})
        test_auc = metrics.get("test_roc_auc", 0)

        x, y, z, w = st.columns(4)

        x.metric("ROC-AUC", f"{test_auc:.3f}")
        y.metric(
            "Precision (Good)",
            f'{report.get("good", {}).get("precision", 0):.3f}'
        )
        z.metric(
            "Recall (Good)",
            f'{report.get("good", {}).get("recall", 0):.3f}'
        )
        w.metric(
            "F1-Score (Good)",
            f'{report.get("good", {}).get("f1-score", 0):.3f}'
        )

        st.subheader("Classification Report")

        report_df = pd.DataFrame(report).T

        st.dataframe(
            report_df,
            use_container_width=True
        )

        st.subheader("Evaluation Visualizations")

        for filename in [
            "roc_curve.png",
            "confusion_matrix.png",
            "feature_importance.png"
        ]:

            image_path = REPORT_DIR / filename

            if image_path.exists():

                st.image(
                    str(image_path),
                    caption=filename.replace("_", " ").title(),
                    use_container_width=True
                )

# ==================================================
# PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.title("📋 Prediction History")

    history = st.session_state.history

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        total = len(history_df)

        approved = (
            history_df["Decision"] == "APPROVE"
        ).sum()

        rejected = total - approved

        x, y, z = st.columns(3)

        x.metric("Total Predictions", total)
        y.metric("Approve", int(approved))
        z.metric("Reject", int(rejected))

        fig = px.pie(
            names=["Approve", "Reject"],
            values=[approved, rejected],
            hole=0.55,
            title="Prediction Distribution"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "⬇️ Download History CSV",
            data=history_df.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []
            st.session_state.last_prediction = None
            st.rerun()

    else:

        st.info(
            "No predictions yet. Go to Credit Prediction "
            "to analyze your first applicant."
        )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Credit Intelligence AI | Machine Learning Project | "
    "CodeAlpha Internship Task 1"
)