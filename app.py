"""
ML Platform - Streamlit Edition
===============================
A single-process version of the original MERN + Python bridge project.
Everything runs in one Python process with Streamlit handling the UI and
server. Session state keeps the current dataset and trained model between
interactions.

Run with:  streamlit run app.py
"""

import streamlit as st
from utils.state import init_state, has_dataset, has_model
from utils.ui import inject_css, sidebar_status

st.set_page_config(
    page_title="ML Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_state()
inject_css()
sidebar_status()

st.title("ML Platform")
st.write(
    "Upload a CSV or Excel file, clean it up, train a model, and make predictions. "
    "Use the pages in the sidebar in order."
)

st.subheader("Pages")

steps = [
    ("1", "Upload", "Load a CSV or Excel file and check its contents and summary stats."),
    ("2", "Clean", "Fix missing values, duplicates, data types, and scale."),
    ("3", "Train", "Choose a target and features, then train or compare models."),
    ("4", "Predict", "Predict one row or run predictions on a whole file."),
    ("5", "Plots", "Look at data distributions and model results."),
]
cols = st.columns(5, gap="small")
for col, (number, title, desc) in zip(cols, steps):
    with col:
        st.markdown(
            f'<div class="step-card">'
            f'<div class="step-label">Step {number}</div>'
            f'<div class="step-title">{title}</div>'
            f'<div class="step-desc">{desc}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

if has_dataset() or has_model():
    st.divider()
    status_col1, status_col2 = st.columns(2)
    with status_col1:
        if has_dataset():
            df = st.session_state.df
            st.write(
                f"**Dataset:** {st.session_state.filename} "
                f"({df.shape[0]} rows, {df.shape[1]} columns)"
            )
    with status_col2:
        if has_model():
            st.write(
                f"**Model:** {st.session_state.model_name} "
                f"({st.session_state.task})"
            )
    st.divider()
else:
    st.divider()

with st.container(border=True):
    st.subheader("What you can do here")
    st.write(
        "This app is a small workspace for working with tabular data. "
        "Upload a CSV or Excel file and take it through a full machine learning workflow "
        "without leaving the browser:"
    )
    st.markdown(
        "- **Inspect** columns, summary stats, missing values, correlations, and basic charts.\n"
        "- **Clean** missing values, duplicates, outliers, data types, encodings, and scales.\n"
        "- **Train** classification or regression models, run cross-validation, and compare models.\n"
        "- **Predict** for a single row or an uploaded batch file, then download the results.\n"
        "- **Plot** data distributions, confusion matrices, ROC curves, residuals, and feature importance."
    )
    st.caption(
        "The current dataset and trained model stay in this browser session. "
        "Uploading a new file or changing the data clears any trained model."
    )
