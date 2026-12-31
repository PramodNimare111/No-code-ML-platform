import streamlit as st
import pandas as pd
from utils.state import init_state
from utils.ui import inject_css, sidebar_status, require_dataset
from utils import training as T
from utils import plotting as P

st.set_page_config(page_title="Train - ML Platform", layout="wide")
init_state()
inject_css()
sidebar_status()
require_dataset()

st.title("Train a model")
df = st.session_state.df
all_cols = df.columns.tolist()
if len(all_cols) < 2:
    st.warning("Training needs at least one feature column and one target column.")
    st.stop()


def render_param_widgets(model_name, key_prefix):
    """Render sliders and selects from PARAM_SCHEMA for the chosen model."""
    schema = T.PARAM_SCHEMA.get(model_name, {})
    params = {}
    if not schema:
        st.caption("No settings to adjust for this model.")
        return params
    for pname, spec in schema.items():
        widget_key = f"{key_prefix}_{model_name}_{pname}"
        if spec["type"] == "int":
            params[pname] = st.slider(pname, spec["min"], spec["max"], spec["default"], spec["step"],
                                       help=spec.get("help"), key=widget_key)
        elif spec["type"] == "float":
            params[pname] = st.slider(pname, spec["min"], spec["max"], spec["default"], spec["step"],
                                       help=spec.get("help"), key=widget_key)
        elif spec["type"] == "select":
            params[pname] = st.selectbox(pname, spec["options"],
                                          index=spec["options"].index(spec["default"]),
                                          help=spec.get("help"), key=widget_key)
    return params


# ---------------------------------------------------------------------------
# Task / Target / Features
# ---------------------------------------------------------------------------
c1, c2 = st.columns(2)
task_label = c1.radio("Task", ["Classification", "Regression"], horizontal=True)
task = task_label.lower()
target_col = c2.selectbox("Target column", all_cols)

if st.checkbox("Suggest features"):
    with st.spinner("Checking feature scores..."):
        suggestions = T.suggest_features(df, target_col)
    st.dataframe(suggestions, use_container_width=True, hide_index=True)

feature_candidates = [c for c in all_cols if c != target_col]
feature_cols = st.multiselect(
    "Feature columns", feature_candidates, default=feature_candidates,
    key=f"train_feature_cols_{target_col}",
)
# Defensive guard against stale widget state including the target column.
feature_cols = [c for c in feature_cols if c in feature_candidates]

col1, col2 = st.columns(2)
test_size = col1.slider("Test set size", 0.1, 0.5, 0.2, 0.05)
seed = int(col2.number_input("Random seed", value=42, step=1))

st.divider()

registry = T.get_registry(task)
model_names = list(registry.keys())

tab_train, tab_cv, tab_compare = st.tabs(["Train", "Cross-validation", "Compare"])

# ---------------------------------------------------------------------------
# TRAIN
# ---------------------------------------------------------------------------
with tab_train:
    model_name = st.selectbox("Model", model_names, key=f"train_model_select_{task}")
    with st.expander("Model settings", expanded=True):
        params = render_param_widgets(model_name, "train")

    if st.button("Train model", type="primary"):
        if not feature_cols:
            st.error("Select at least one feature column.")
        else:
            with st.spinner(f"Training {model_name}..."):
                try:
                    result = T.train_model(df, feature_cols, target_col, task, model_name, params, test_size, seed)
                    st.session_state.model = result["model"]
                    st.session_state.model_name = model_name
                    st.session_state.task = task
                    st.session_state.feature_cols = feature_cols
                    st.session_state.target_col = target_col
                    st.session_state.label_classes = result["label_classes"]
                    st.session_state.X_test = result["X_test"]
                    st.session_state.y_test = result["y_test"]
                    st.session_state.y_pred = result["y_pred"]
                    st.session_state.y_proba = result["y_proba"]
                    st.session_state.train_metrics = result["metrics"]
                    st.session_state.train_importances = result["importances"]
                    st.session_state.comparison = None
                    # Predictions from a previous model/feature set are no longer valid.
                    st.session_state.prediction_history = []
                    st.session_state.batch_pred_df = None
                    st.session_state.batch_file_signature = None
                    st.success(f"{model_name} trained.")
                except Exception as e:
                    st.error(f"Training failed: {e}")

    # Render from session_state so results survive Streamlit reruns.
    if st.session_state.get("model") is not None and st.session_state.get("train_metrics"):
        st.subheader(
            f"{st.session_state.model_name} results "
            f"({st.session_state.task})"
        )
        metrics = st.session_state.train_metrics
        metric_cols = st.columns(len(metrics))
        for col, (k, v) in zip(metric_cols, metrics.items()):
            col.metric(k, v)

        viz_col1, viz_col2 = st.columns(2)
        with viz_col1:
            if st.session_state.task == "classification":
                st.pyplot(P.plot_confusion_matrix(
                    st.session_state.y_test, st.session_state.y_pred, st.session_state.label_classes))
            else:
                st.pyplot(P.plot_actual_vs_predicted(st.session_state.y_test, st.session_state.y_pred))
        with viz_col2:
            if st.session_state.train_importances is not None:
                st.pyplot(P.plot_feature_importance(st.session_state.train_importances))
            else:
                st.caption("This model does not expose feature importances.")

# ---------------------------------------------------------------------------
# CROSS-VALIDATION
# ---------------------------------------------------------------------------
with tab_cv:
    cv_model_name = st.selectbox("Model", model_names, key=f"cv_model_select_{task}")
    with st.expander("Model settings", expanded=True):
        cv_params = render_param_widgets(cv_model_name, "cv")
    k = st.slider("Number of folds", 2, 10, 5)

    if st.button("Run cross-validation", type="primary"):
        if not feature_cols:
            st.error("Select at least one feature column.")
        else:
            with st.spinner(f"Running {k}-fold cross-validation..."):
                try:
                    cv_result = T.cross_validate(df, feature_cols, target_col, task, cv_model_name, cv_params, k, seed)
                    st.session_state.cv_result = cv_result
                except Exception as e:
                    st.session_state.cv_result = None
                    st.error(f"Cross-validation failed: {e}")

    if st.session_state.get("cv_result"):
        cv_result = st.session_state.cv_result
        model_note = cv_result.get("model")
        if model_note:
            st.caption(f"Model: {model_note} | {cv_result.get('k', len(cv_result['scores']))}-fold")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Mean {cv_result['scoring']}", cv_result["mean"])
        c2.metric("Std dev", cv_result["std"])
        c3.metric("Min", cv_result["min"])
        c4.metric("Max", cv_result["max"])
        fold_df = pd.DataFrame({
            "Fold": range(1, len(cv_result["scores"]) + 1),
            "Score": cv_result["scores"],
        })
        st.bar_chart(fold_df.set_index("Fold"))

# ---------------------------------------------------------------------------
# COMPARE
# ---------------------------------------------------------------------------
with tab_compare:
    compare_choices = st.multiselect(
        "Models to compare", model_names, default=model_names[:3],
        key=f"compare_models_{task}",
    )
    compare_choices = [c for c in compare_choices if c in model_names]

    if st.button("Compare models", type="primary"):
        if not feature_cols:
            st.error("Select at least one feature column.")
        elif len(compare_choices) < 2:
            st.error("Pick at least two models to compare.")
        else:
            with st.spinner("Training models..."):
                try:
                    # use each model's default hyper-parameters for a fair, simple comparison
                    params_map = {name: {} for name in compare_choices}
                    comp = T.compare_models(df, feature_cols, target_col, task, compare_choices, params_map, test_size, seed)
                    st.session_state.comparison = comp["results"]
                except Exception as e:
                    st.error(f"Comparison failed: {e}")

    if st.session_state.get("comparison"):
        results = st.session_state.comparison
        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        metric_options = [c for c in results_df.columns if c not in ("Model", "error")]
        if metric_options:
            chosen_metric = st.selectbox("Metric to plot", metric_options, key="comparison_metric")
            st.pyplot(P.plot_comparison(results, chosen_metric))
        else:
            st.info("No metrics available. Check the errors above.")
