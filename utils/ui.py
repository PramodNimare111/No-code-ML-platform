"""
Shared UI helpers for the sidebar and page guards.
"""

import html

import streamlit as st

CUSTOM_CSS = """
<style>
    .op-log-item {
        border-left: 2px solid #9aa4b2;
        padding: 4px 10px;
        margin-bottom: 6px;
        font-size: 0.85rem;
    }
    .step-card {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 10px;
        padding: 14px 16px;
        min-height: 150px;
        background: rgba(128, 128, 128, 0.06);
    }
    .step-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        opacity: 0.55;
        margin-bottom: 6px;
    }
    .step-title {
        font-size: 0.98rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .step-desc {
        font-size: 0.84rem;
        line-height: 1.45;
        opacity: 0.78;
    }
</style>
"""


def inject_css():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def sidebar_status():
    """Show the current dataset, model, and cleaning log in the sidebar."""
    st.sidebar.markdown("**Dataset**")
    has_df = st.session_state.get("df") is not None
    if has_df:
        df = st.session_state.df
        st.sidebar.write(
            f"{st.session_state.get('filename', 'dataset')} "
            f"({df.shape[0]} rows, {df.shape[1]} columns)"
        )
    else:
        st.sidebar.write("Not loaded")

    st.sidebar.markdown("**Model**")
    has_model = st.session_state.get("model") is not None
    if has_model:
        st.sidebar.write(
            f"{st.session_state.get('model_name')} "
            f"({st.session_state.get('task')})"
        )
    else:
        st.sidebar.write("Not trained")

    log = st.session_state.get("operations_log", [])
    if log:
        with st.sidebar.expander(f"Cleaning log ({len(log)})", expanded=False):
            for msg in reversed(log[-15:]):
                safe_msg = html.escape(str(msg))
                st.markdown(
                    f'<div class="op-log-item">{safe_msg}</div>',
                    unsafe_allow_html=True,
                )

    st.sidebar.divider()
    st.sidebar.caption("Streamlit app")


def require_dataset():
    """Stop the page early if no dataset has been uploaded yet."""
    if st.session_state.get("df") is None:
        st.warning("No dataset loaded. Use the Upload page first.")
        st.stop()


def require_model():
    """Stop the page early if no model has been trained yet."""
    if st.session_state.get("model") is None:
        st.warning("No model trained yet. Use the Train page first.")
        st.stop()
