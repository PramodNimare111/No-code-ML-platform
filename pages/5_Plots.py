import streamlit as st
import numpy as np
from utils.state import init_state
from utils.ui import inject_css, sidebar_status, require_dataset
from utils import plotting as P

st.set_page_config(page_title="Plots - ML Platform", layout="wide")
init_state()
inject_css()
sidebar_status()
require_dataset()

st.title("Plots")
df = st.session_state.df

tab_data, tab_model = st.tabs(["Data", "Model"])

# ---------------------------------------------------------------------------
# DATA PLOTS
# ---------------------------------------------------------------------------
with tab_data:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = df.columns.tolist()

    kind = st.selectbox("Chart type", [
        "Distribution", "Box plot", "Category counts", "Correlation heatmap", "Missing values"
    ])

    if kind == "Distribution":
        if not numeric_cols:
            st.info("No numeric columns to plot.")
        else:
            col = st.selectbox("Column", numeric_cols)
            if col:
                st.pyplot(P.plot_distribution(df, col))

    elif kind == "Box plot":
        if not numeric_cols:
            st.info("No numeric columns to plot.")
        else:
            col = st.selectbox("Column", numeric_cols)
            group_col = st.selectbox("Group by", ["(none)"] + [c for c in all_cols if c not in numeric_cols])
            if col:
                st.pyplot(P.plot_box(df, col, None if group_col == "(none)" else group_col))

    elif kind == "Category counts":
        cat_cols = [c for c in all_cols if c not in numeric_cols] or all_cols
        col = st.selectbox("Column", cat_cols)
        top_n = st.slider("Number of categories", 5, 30, 15)
        if col:
            st.pyplot(P.plot_bar_counts(df, col, top_n))

    elif kind == "Correlation heatmap":
        if len(numeric_cols) < 2:
            st.info("Need at least two numeric columns.")
        else:
            st.pyplot(P.plot_heatmap(df))

    elif kind == "Missing values":
        st.pyplot(P.plot_missing(df))

# ---------------------------------------------------------------------------
# MODEL PLOTS
# ---------------------------------------------------------------------------
with tab_model:
    if st.session_state.model is None:
        st.warning("Train a model on the Train page first.")
    else:
        task = st.session_state.task
        options = ["Confusion matrix", "Feature importance", "ROC curve"] if task == "classification" else \
                  ["Actual vs predicted", "Residuals", "Feature importance"]
        if st.session_state.comparison:
            options.append("Model comparison")

        kind = st.selectbox("Chart type", options)

        if kind == "Confusion matrix":
            st.pyplot(P.plot_confusion_matrix(st.session_state.y_test, st.session_state.y_pred, st.session_state.label_classes))

        elif kind == "Feature importance":
            from utils.training import extract_importances
            importances = extract_importances(st.session_state.model, st.session_state.feature_cols)
            if importances is not None:
                st.pyplot(P.plot_feature_importance(importances))
            else:
                st.info("This model does not expose feature importances (for example, KNN or Naive Bayes).")

        elif kind == "ROC curve":
            y_proba = st.session_state.y_proba
            y_test = st.session_state.y_test
            is_binary = (
                y_proba is not None
                and getattr(y_proba, "ndim", 0) == 2
                and y_proba.shape[1] == 2
                and y_test is not None
                and len(set(y_test)) == 2
            )
            if is_binary:
                st.pyplot(P.plot_roc(y_test, y_proba))
            else:
                st.info("ROC curve is only available for binary classification models that output probabilities.")

        elif kind == "Actual vs predicted":
            st.pyplot(P.plot_actual_vs_predicted(st.session_state.y_test, st.session_state.y_pred))

        elif kind == "Residuals":
            st.pyplot(P.plot_residuals(st.session_state.y_test, st.session_state.y_pred))

        elif kind == "Model comparison":
            # Derive metric columns from every result row so an errored first
            # model doesn't hide the metrics of successful ones.
            metric_cols = []
            for row in st.session_state.comparison:
                for k in row.keys():
                    if k not in ("Model", "error") and k not in metric_cols:
                        metric_cols.append(k)
            if not metric_cols:
                st.info("No comparison metrics available. Every model failed to train.")
            else:
                metric = st.selectbox("Metric", metric_cols)
                st.pyplot(P.plot_comparison(st.session_state.comparison, metric))
