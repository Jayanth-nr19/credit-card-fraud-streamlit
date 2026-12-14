
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# Application configuration

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# Load trained model

@st.cache_resource
def load_model(dataset):
    path = BASE_DIR / "models" / f"fraud_model_{dataset}.joblib"
    return joblib.load(path)


# Application heading

st.title("💳 Credit Card Fraud Detection System")

st.markdown(
    "Machine Learning-Based Financial Fraud Detection "
    "and Risk Analysis"
)

st.caption(
    "University of Hertfordshire | MSc Data Science | Group 29"
)


# Sidebar

st.sidebar.header("Model Configuration")

dataset = st.sidebar.selectbox(
    "Select dataset",
    ["2013", "2023"]
)

bundle = load_model(dataset)

model = bundle["model"]
features = bundle["features"]
threshold = bundle["threshold"]

st.sidebar.success(
    f"Selected model: {bundle['model_name']}"
)

st.sidebar.write(
    f"Decision threshold: {threshold:.5f}"
)

st.sidebar.write(
    f"Required features: {len(features)}"
)


# Display model performance

st.header("Model Performance")

metrics = pd.read_csv(
    BASE_DIR / "selected_model_summary.csv",
    dtype={"Dataset": str}
)

row = metrics.loc[
    metrics["Dataset"].eq(dataset)
].iloc[0]

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Precision", f"{row['Precision']:.2%}")
c2.metric("Recall", f"{row['Recall']:.2%}")
c3.metric("F1 Score", f"{row['F1 Score']:.2%}")
c4.metric("ROC-AUC", f"{row['ROC-AUC']:.2%}")
c5.metric(
    "Average Precision",
    f"{row['Average Precision']:.2%}"
)

st.divider()


# Transaction upload

st.header("Transaction Fraud Prediction")

uploaded_file = st.file_uploader(
    "Upload your transaction CSV file",
    type=["csv"]
)

with st.expander("Required input features"):
    st.write(features)

st.info(
    "Upload a CSV matching the selected model's feature schema. "
    "Use only approved, anonymised transaction data."
)


if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Transactions")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.write(f"Total transactions: {len(df):,}")

        missing = [
            feature
            for feature in features
            if feature not in df.columns
        ]

        if missing:
            st.error(f"Missing required features: {missing}")
            st.stop()

        if df.empty:
            st.error("The uploaded CSV contains no transactions.")
            st.stop()

        X = df[features].apply(
            pd.to_numeric,
            errors="coerce"
        )

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        if X.isna().all(axis=1).any():
            st.error(
                "One or more transactions contain no usable features."
            )
            st.stop()

        if st.button(
            "Detect Fraud",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analysing transactions..."):

                scores = model.predict_proba(X)[:, 1]

                predictions = (
                    scores >= threshold
                ).astype(int)

                results = pd.DataFrame({
                    "Transaction": np.arange(1, len(df) + 1),
                    "Fraud Score": scores,
                    "Predicted Class": predictions,
                    "Decision": np.where(
                        predictions == 1,
                        "Flag for review",
                        "Not flagged"
                    )
                })

            # Prediction summary

            st.header("Fraud Detection Results")

            total = len(results)
            fraud = int(predictions.sum())
            legitimate = total - fraud

            a, b, c, d = st.columns(4)

            a.metric("Total Transactions", f"{total:,}")
            b.metric("Not Flagged", f"{legitimate:,}")
            c.metric("Flagged Transactions", f"{fraud:,}")
            d.metric("Alert Rate", f"{fraud / total:.2%}")

            if fraud > 0:
                st.warning(
                    f"{fraud} transactions flagged for review."
                )
            else:
                st.success("No transactions were flagged.")

            # Prediction distribution

            st.subheader("Prediction Distribution")

            chart_data = pd.DataFrame({
                "Transactions": [legitimate, fraud]
            }, index=[
                "Not flagged",
                "Flag for review"
            ])

            st.bar_chart(chart_data)

            # Prediction results

            st.subheader("Detailed Prediction Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            # Download predictions

            st.download_button(
                label="Download Prediction Results",
                data=results.to_csv(index=False),
                file_name=f"fraud_predictions_{dataset}.csv",
                mime="text/csv"
            )

    except Exception as error:
        st.error(f"Unable to process transactions: {error}")


# Footer

st.divider()

st.caption(
    "Academic research prototype. Model predictions are "
    "review recommendations, not confirmed fraud decisions. "
    "Fraud scores are not necessarily calibrated probabilities."
)
