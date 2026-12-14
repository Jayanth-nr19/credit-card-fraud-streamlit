
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# Application configuration

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

BASE = Path(__file__).resolve().parent
OUT = BASE / "fraud_project_outputs"

# Read saved PNG outputs without executing notebook code.
import json
import base64
import re

@st.cache_data
def notebook_figures(folder):
    candidates = sorted(Path(folder).glob("*.ipynb"))
    candidates.sort(key=lambda p: ("credit_card_fraud_detection_using_machine_learning" not in p.name.lower(), p.name))
    for notebook in candidates:
        try:
            cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
            figures = {}
            for cell in cells:
                source = "".join(cell.get("source", []))
                suffixes = re.findall(r"save_plot\(fig, f['\"]\{name\}_([a-zA-Z0-9_]+)['\"]\)", source)
                images = [o["data"]["image/png"] for o in cell.get("outputs", []) if "image/png" in o.get("data", {})]
                if not suffixes or len(images) != 2 * len(suffixes):
                    continue
                for year, offset in [("2013", 0), ("2023", len(suffixes))]:
                    for i, suffix in enumerate(suffixes):
                        figures[f"{year}_{suffix}"] = base64.b64decode("".join(images[offset+i]))
            if len(figures) == 46:
                return figures, notebook.name
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {}, None

SAVED_FIGURES, NOTEBOOK_NAME = notebook_figures(str(BASE))

def show_figure(stem):
    path = OUT / "figures" / f"{stem}.png"
    if path.exists():
        st.image(str(path))
    elif stem in SAVED_FIGURES:
        st.image(SAVED_FIGURES[stem])
    else:
        st.caption(f"Saved plot unavailable: {stem}")




# Dashboard styling

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    border: 1px solid #80808044;
    border-radius: 12px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)


# Application heading

st.title("💳 Credit Card Fraud Detection")
st.subheader("Machine Learning Research Dashboard")
st.markdown("Compare fraud detection algorithms on the 2013 and 2023 credit card datasets. Explore independent test performance, validation-based model selection and the trade-off between missed fraud and false alerts.")

st.caption(
    "University of Hertfordshire | "
    "MSc Data Science | Group 29"
)


# Load saved research results

def load_csv(filename):

    path = OUT / filename

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except pd.errors.EmptyDataError:
        return pd.DataFrame()


results = load_csv("test_model_metrics.csv")

if results.empty:
    st.error("Model evaluation results not found.")
    st.stop()


# Project overview
summary_cols = st.columns(3)
summary_cols[0].metric("Datasets", results["Dataset"].nunique())
summary_cols[1].metric("Evaluated configurations", len(results))
summary_cols[2].metric("Saved notebook figures", len(SAVED_FIGURES))

# Dataset and model selection

st.markdown("### Dashboard Controls")
left, dataset_col, model_col, right = st.columns([1, 2, 3, 1])

dataset = dataset_col.selectbox(
    "Select Dataset",
    results["Dataset"].astype(str).unique()
)

dataset_results = results[
    results["Dataset"].astype(str) == dataset
].copy()

research_selected = dataset_results[dataset_results["Selected"].astype(str).str.lower().eq("true")]
options = dataset_results["Model"].unique().tolist()
default_model = research_selected.iloc[0]["Model"] if not research_selected.empty else options[0]
model = model_col.selectbox("Select Machine Learning Model", options,
                            index=options.index(default_model), key=f"model_{dataset}")
st.caption(f"Research-selected model: {default_model}" if not research_selected.empty else "No research selection flag available.")

selected = dataset_results[
    dataset_results["Model"] == model
].iloc[0]


# Filter saved results

def filter_results(filename, model_only=False):

    df = load_csv(filename)

    if "Dataset" not in df.columns or (model_only and "Model" not in df.columns):
        return pd.DataFrame()
    df = df[df["Dataset"].astype(str).str.strip() == str(dataset).strip()]
    if model_only:
        df = df[df["Model"].astype(str).str.strip() == str(model).strip()]

    return df


# Selected model heading

st.header(f"{model} — {dataset}")

st.caption("Independent test dataset evaluation")
if NOTEBOOK_NAME:
    st.caption(f"Saved plots loaded from {NOTEBOOK_NAME} ({len(SAVED_FIGURES)} images)")
else:
    st.warning("No matching executed notebook with all 46 saved plots was found in the repository root.")


# Performance metric cards

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
    "Average Precision"
]

columns = st.columns(3)

for i, metric in enumerate(metrics):

    if metric in selected.index:

        columns[i % 3].metric(
            metric,
            f"{selected[metric]:.2%}"
        )


# Dashboard tabs

tabs = st.tabs([
    "Model Performance",
    "Confusion Matrix",
    "ROC & PR Curves",
    "Threshold Analysis",
    "Hyperparameters",
    "Model Comparison",
    "Dataset & EDA",
    "Additional Analysis"
])


def animated_bars(labels, values, colors, horizontal=False, title="", percent=True):
    labels = list(labels)
    values = [float(v) for v in values]
    def trace(n):
        shown = [v if i < n else None for i, v in enumerate(values)]
        return go.Bar(x=shown if horizontal else labels,
                      y=labels if horizontal else shown,
                      orientation="h" if horizontal else "v",
                      marker_color=colors, text=[f"{v:.2%}" if percent and v is not None else (f"{v:.3f}" if v is not None else "") for v in shown],
                      textposition="auto", hovertemplate="%{y}: %{x:.4f}<extra></extra>" if horizontal else "%{x}: %{y:.4f}<extra></extra>")
    fig = go.Figure(data=[trace(len(values))], frames=[go.Frame(name=str(i), data=[trace(i)]) for i in range(len(values)+1)])
    axis = dict(range=[0, 1.08], tickformat=".0%") if percent else dict(rangemode="tozero")
    fig.update_layout(title=title, height=max(450, len(labels)*33) if horizontal else 420,
                      margin=dict(t=85,b=45), showlegend=False,
                      updatemenus=[dict(type="buttons", direction="left", x=0, y=1.18,
                        buttons=[dict(label="▶ Play / replay", method="animate", args=[None, dict(fromcurrent=False, frame=dict(duration=180,redraw=True),transition=dict(duration=0),mode="immediate")]),
                                 dict(label="Pause", method="animate", args=[[None],dict(mode="immediate",frame=dict(duration=0,redraw=False),transition=dict(duration=0))])])])
    if horizontal:
        fig.update_xaxes(**axis); fig.update_yaxes(categoryorder="array",categoryarray=labels,autorange="reversed")
    else:
        fig.update_yaxes(**axis); fig.update_xaxes(categoryorder="array",categoryarray=labels)
    return fig


# 1. Model performance

with tabs[0]:

    st.subheader("Classification Performance")

    performance = pd.DataFrame({
        "Metric": [
            m for m in metrics
            if m in selected.index
        ],
        "Score": [
            selected[m] for m in metrics
            if m in selected.index
        ]
    })

    fig = animated_bars(performance["Metric"], performance["Score"], ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#db2777"][:len(performance)])
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Play reveals the saved test scores one at a time; it does not represent training progress.")
    st.markdown("**Interpretation:** Precision measures the proportion of fraud alerts that are correct; recall measures the proportion of actual fraud detected. Average precision summarises precision-recall performance and is especially useful for imbalanced data.")

    st.subheader("Complete Evaluation Results")

    st.dataframe(
        selected.astype(str).to_frame("Value"),
        use_container_width=True
    )

    st.download_button(
        "Download Model Results",
        selected.to_frame().T.to_csv(index=False),
        file_name=f"{dataset}_{model}_results.csv"
    )


# 2. Confusion matrix

with tabs[1]:

    st.subheader(f"{model} — Confusion Matrix")

    matrix = [
        [selected["TN"], selected["FP"]],
        [selected["FN"], selected["TP"]]
    ]

    fig = px.imshow(
        matrix,
        x=["Legitimate", "Fraud"],
        y=["Legitimate", "Fraud"],
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Transactions"
        }
    )

    st.plotly_chart(fig)

    st.caption("False positives are legitimate transactions flagged as fraud; false negatives are missed fraudulent transactions.")
    a, b, c, d = st.columns(4)

    a.metric("True Negatives", int(selected["TN"]))
    b.metric("False Positives", int(selected["FP"]))
    c.metric("False Negatives", int(selected["FN"]))
    d.metric("True Positives", int(selected["TP"]))


# 3. ROC and Precision-Recall curves

with tabs[2]:

    curves = filter_results(
        "dashboard_curves.csv",
        model_only=True
    )

    if not curves.empty:

        roc = curves[curves["Curve"] == "ROC"]

        fig = px.line(
            roc,
            x="X",
            y="Y",
            title=f"{model} — ROC Curve",
            labels={
                "X": "False Positive Rate",
                "Y": "True Positive Rate"
            }
        )

        fig.add_shape(
            type="line",
            x0=0, y0=0,
            x1=1, y1=1,
            line=dict(dash="dash", color="gray")
        )

        st.plotly_chart(fig)

        pr = curves[curves["Curve"] == "PR"]

        fig = px.line(
            pr,
            x="X",
            y="Y",
            title=f"{model} — Precision-Recall Curve",
            labels={
                "X": "Recall",
                "Y": "Precision"
            }
        )

        st.plotly_chart(fig)

    else:

        st.info("Individual curve coordinates are not saved in the notebook. The original dataset-wide curves are shown below.")
        for suffix in ["roc_curves", "precision_recall_curves"]:
            show_figure(f"{dataset}_{suffix}")


# 4. Threshold analysis

with tabs[3]:

    st.subheader("Classification Threshold")

    if "Threshold" in selected.index:

        st.metric(
            "Optimised Threshold",
            f"{selected['Threshold']:.4f}"
        )

    thresholds = filter_results(
        "threshold_comparison.csv",
        model_only=True
    )

    if not thresholds.empty:

        st.dataframe(
            thresholds,
            hide_index=True
        )

    else:

        st.info("Individual threshold comparison data was not saved in the notebook output.")
        show_figure(f"{dataset}_threshold_comparison")


# 5. Hyperparameter optimisation

with tabs[4]:

    st.subheader("Hyperparameter Optimisation")

    base_model = model.removeprefix("Tuned ")

    tuning = filter_results(
        "best_hyperparameters.csv"
    )

    if "Model" in tuning.columns:

        tuning = tuning[
            tuning["Model"] == base_model
        ]

    if not tuning.empty:

        st.caption(
            "Tuning results for the corresponding "
            "base algorithm."
        )

        st.dataframe(
            tuning,
            hide_index=True
        )

    else:

        st.info(
            "Hyperparameter tuning results are "
            "not available for this algorithm."
        )

    cv = filter_results(
        "hyperparameter_search.csv"
    )

    if "Model" in cv.columns:

        cv = cv[cv["Model"] == base_model]

    if not cv.empty:

        st.subheader("Cross-Validation Results")
        st.dataframe(cv, hide_index=True)


# 6. Model comparison

with tabs[5]:

    st.subheader("Compare All Models")

    available_metrics = [
        m for m in metrics
        if m in dataset_results.columns
    ]

    metric = st.selectbox(
        "Select Comparison Metric",
        available_metrics
    )

    comparison = dataset_results.sort_values(
        metric,
        ascending=False
    ).copy()

    comparison["Selection"] = np.where(
        comparison["Model"] == model,
        "Selected Model",
        "Other Models"
    )

    best_score = comparison[metric].max()
    leaders = comparison.loc[comparison[metric].eq(best_score), "Model"].tolist()
    st.caption(f"Highest saved test {metric}: {', '.join(leaders)} ({best_score:.2%}). This is a descriptive test comparison, not a new model selection.")
    colors = ["#059669" if m in leaders else "#2563eb" if m == model else "#94a3b8" for m in comparison["Model"]]
    fig = animated_bars(comparison["Model"], comparison[metric], colors, horizontal=True, title=f"Model comparison — {metric}")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Green: highest saved test score. Blue: current selection if not highest. Grey: other models.")

    st.dataframe(
        comparison.drop(columns="Selection"),
        hide_index=True,
        use_container_width=True
    )

    if "Training Seconds" in comparison.columns:

        fig = px.bar(
            comparison,
            x="Model",
            y="Training Seconds",
            color="Selection",
            title="Model Training Time"
        )

        st.plotly_chart(fig)


# 7. Dataset and exploratory data analysis

with tabs[6]:

    st.subheader(f"{dataset} — Dataset Analysis")

    quality = filter_results("data_quality.csv")

    if not quality.empty:
        q = quality.iloc[0]
        if {"Rows", "Fraud", "Legitimate"}.issubset(q.index):
            a,b,c = st.columns(3)
            a.metric("Raw transactions", f"{int(q['Rows']):,}")
            b.metric("Fraud transactions", f"{int(q['Fraud']):,}")
            c.metric("Fraud prevalence", f"{q['Fraud']/q['Rows']:.3%}")
            st.plotly_chart(px.pie(names=["Legitimate", "Fraud"], values=[q["Legitimate"],q["Fraud"]],hole=.5,title="Raw dataset class distribution"),use_container_width=True)
        st.dataframe(
            quality,
            hide_index=True
        )

    for stem in sorted(set(SAVED_FIGURES) | {p.stem for p in OUT.rglob("*.png")}):

        name = stem.lower()

        eda_terms = [
            "class_distribution",
            "amount",
            "correlation",
            "feature_distribution",
            "feature_boxplot", "target_correlations"
        ]

        if dataset in name and any(
            term in name for term in eda_terms
        ):

            st.subheader(
                stem.replace("_", " ").title()
            )

            show_figure(stem)


# 8. Additional model analysis

with tabs[7]:

    files = {
        "feature_importance.csv":
            "Feature Importance",

        "cost_sensitivity.csv":
            "Financial Cost Analysis",

        "bootstrap_intervals.csv":
            "Confidence Intervals",

        "validation_scores.csv":
            "Validation Results"
    }

    available = {}
    for filename, title in files.items():
        df = filter_results(filename, model_only=True)
        if not df.empty and {"Dataset", "Model"}.issubset(df.columns):
            available[title] = df

    if available:
        analysis = st.selectbox("Select additional analysis", list(available))
        st.dataframe(available[analysis], hide_index=True, use_container_width=True)
    else:
        st.caption("No additional model-specific tables were saved for this selection.")


# Saved research figures, clearly labelled by scope
with tabs[7]:
    st.subheader("Saved research figures")
    for suffix in ["permutation_importance", "score_distribution", "reliability", "cost_threshold", "bootstrap_intervals", "threshold_optimisation", "tuning_impact", "cv_comparison", "inference_time", "performance_cost", "training_time", "error_comparison", "model_comparison", "confusion_matrices"]:
        specific = suffix in {"permutation_importance", "score_distribution", "reliability", "cost_threshold", "bootstrap_intervals", "threshold_optimisation"}
        if specific and str(selected.get("Selected", "False")).lower() != "true":
            continue
        path = OUT / "figures" / f"{dataset}_{suffix}.png"
        if path.exists() or f"{dataset}_{suffix}" in SAVED_FIGURES:
            with st.expander(suffix.replace("_", " ").title() + (" — selected research model" if specific else " — dataset comparison")):
                show_figure(f"{dataset}_{suffix}")

# Application footer

st.divider()
with st.expander("About this project"):
    st.write("Academic comparison of credit card fraud classifiers using saved research results. Models are selected using validation average precision, not test performance. This dashboard is not a live fraud detection service.")
    st.markdown("[View project source on GitHub](https://github.com/Jayanth-nr19/credit-card-fraud-streamlit)")

st.caption(
    "Credit Card Fraud Detection Using Machine Learning"
    " | Academic Research Dashboard | Group 29"
)

st.caption(
    "Displays saved experimental results. "
    "No live model training or prediction is performed."
)