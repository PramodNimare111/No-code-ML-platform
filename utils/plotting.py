"""
Chart rendering — ported from `handle_plot()`.

The original Node version had to render each chart to a PNG and base64-encode
it (since it had to travel back through Node/JSON to a React <img> tag).
In Streamlit, matplotlib Figures can be handed directly to `st.pyplot(fig)`,
so no encoding step is needed at all — one of the biggest simplifications
of moving to a single-process Python app.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend — same reason as the original project
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as scipy_stats
from sklearn.metrics import confusion_matrix, roc_curve, auc

BG = "#0F1117"
FG = "#E2E8F0"
ACCENT = "#4F8EF7"
GRID = "#2A2F3A"


def dark_fig(figsize=(6, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(color=GRID, alpha=0.4)
    return fig, ax


# ---------------------------------------------------------------------------
# Data plots
# ---------------------------------------------------------------------------
def plot_distribution(df, col):
    fig, ax = dark_fig()
    s = df[col].dropna()
    if s.empty:
        ax.text(0.5, 0.5, "No data to plot", ha="center", va="center", color=FG, transform=ax.transAxes)
        ax.set_title(f"Distribution of {col}")
        return fig
    ax.hist(s, bins=30, color=ACCENT, alpha=0.75, edgecolor=BG)
    if len(s) > 1 and s.std() > 0:
        try:
            kde = scipy_stats.gaussian_kde(s)
            xs = np.linspace(s.min(), s.max(), 200)
            ax2 = ax.twinx()
            ax2.plot(xs, kde(xs), color="#F0A500", linewidth=2)
            ax2.set_yticks([])
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
        except Exception:
            pass
    ax.axvline(s.mean(), color="#2DCE89", linestyle="--", linewidth=1.5, label=f"Mean: {s.mean():.2f}")
    ax.axvline(s.median(), color="#F75F4F", linestyle="--", linewidth=1.5, label=f"Median: {s.median():.2f}")
    ax.legend(facecolor=BG, labelcolor=FG, fontsize=8)
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    return fig


def plot_box(df, col, group_col=None):
    fig, ax = dark_fig()
    if group_col and group_col in df.columns:
        groups = df[[group_col, col]].dropna()
        cats = list(groups[group_col].unique()[:15])
        data = [groups.loc[groups[group_col] == c, col].to_numpy() for c in cats]
        if not cats or sum(len(x) for x in data) == 0:
            ax.text(0.5, 0.5, "No data to plot", ha="center", va="center", color=FG, transform=ax.transAxes)
            ax.set_title(f"Box Plot: {col} by {group_col}")
            return fig
        # Matplotlib >= 3.9 removed the `labels` kwarg; set ticks manually so
        # this works across all supported Matplotlib versions.
        bp = ax.boxplot(data, patch_artist=True)
        ax.set_xticks(range(1, len(cats) + 1))
        ax.set_xticklabels([str(c)[:10] for c in cats])
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    else:
        s = df[col].dropna()
        if s.empty:
            ax.text(0.5, 0.5, "No data to plot", ha="center", va="center", color=FG, transform=ax.transAxes)
            ax.set_title(f"Box Plot: {col}")
            return fig
        bp = ax.boxplot(s, patch_artist=True)
        ax.set_xticks([1])
        ax.set_xticklabels([str(col)[:10]])
    for patch in bp["boxes"]:
        patch.set_facecolor(ACCENT)
        patch.set_alpha(0.6)
    for element in ["whiskers", "medians", "caps"]:
        plt.setp(bp[element], color=FG)
    ax.set_title(f"Box Plot: {col}" + (f" by {group_col}" if group_col else ""))
    fig.tight_layout()
    return fig


def plot_bar_counts(df, col, top_n=15):
    fig, ax = dark_fig()
    vc = df[col].value_counts().head(top_n)
    ax.bar([str(x)[:15] for x in vc.index], vc.values, color=ACCENT)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_title(f"Top {len(vc)} Values in {col}")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return fig


def plot_heatmap(df):
    numeric_df = df.select_dtypes(include=[np.number]).iloc[:, :20]
    fig, ax = dark_fig(figsize=(7, 6))
    if numeric_df.shape[1] < 2:
        ax.text(0.5, 0.5, "Need at least 2 numeric columns", ha="center", va="center",
                color=FG, transform=ax.transAxes)
        ax.set_title("Correlation Heatmap")
        return fig
    corr = numeric_df.corr()
    annot = corr.shape[0] <= 12
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, annot=annot, fmt=".2f",
                annot_kws={"size": 7, "color": FG}, cbar_kws={"label": "Correlation"},
                linewidths=0.5, linecolor=BG)
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color=FG)
    plt.setp(cbar.ax.get_yticklabels(), color=FG)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", color=FG, fontsize=8)
    plt.setp(ax.get_yticklabels(), color=FG, fontsize=8)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    return fig


def plot_missing(df):
    fig, ax = dark_fig()
    miss_pct = (df.isnull().mean() * 100).sort_values(ascending=False)
    miss_pct = miss_pct[miss_pct > 0]
    if miss_pct.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", color=FG, transform=ax.transAxes)
    else:
        ax.bar(miss_pct.index.astype(str), miss_pct.values, color="#F75F4F")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_ylabel("Missing %")
    ax.set_title("Missing Values by Column")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Model plots
# ---------------------------------------------------------------------------
def plot_confusion_matrix(y_test, y_pred, class_names=None):
    fig, ax = dark_fig(figsize=(5.5, 5))
    if class_names:
        # Include the full class list so a class missing from y_test/y_pred
        # doesn't shift or mislabel the matrix.
        label_values = list(range(len(class_names)))
        tick_labels = [str(c) for c in class_names]
    else:
        label_values = sorted(set(y_test) | set(y_pred))
        tick_labels = [str(c) for c in label_values]
    cm = confusion_matrix(y_test, y_pred, labels=label_values)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=tick_labels, yticklabels=tick_labels,
                annot_kws={"size": 9}, cbar=False, linewidths=0.5, linecolor=BG)
    plt.setp(ax.get_xticklabels(), color=FG, rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), color=FG, rotation=0)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    return fig


def plot_feature_importance(importances_df):
    fig, ax = dark_fig(figsize=(6, max(3, 0.35 * len(importances_df) if importances_df is not None else 3)))
    if importances_df is None or importances_df.empty:
        ax.text(0.5, 0.5, "No feature importance data", ha="center", va="center",
                color=FG, transform=ax.transAxes)
        ax.set_title("Feature Importance")
        return fig
    top = importances_df.head(20).iloc[::-1]
    ax.barh(top["Feature"], top["Importance"], color=ACCENT)
    ax.set_title("Feature Importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(y_test, y_pred):
    fig, ax = dark_fig()
    y_test = np.asarray(y_test, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_test) == 0 or len(y_pred) == 0:
        ax.text(0.5, 0.5, "No data to plot", ha="center", va="center", color=FG, transform=ax.transAxes)
        ax.set_title("Actual vs. Predicted")
        return fig
    ax.scatter(y_test, y_pred, alpha=0.5, color=ACCENT, s=20)
    lo, hi = min(float(np.min(y_test)), float(np.min(y_pred))), max(float(np.max(y_test)), float(np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], color="#F75F4F", linestyle="--", linewidth=1.5, label="Perfect fit")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs. Predicted")
    ax.legend(facecolor=BG, labelcolor=FG, fontsize=8)
    fig.tight_layout()
    return fig


def plot_residuals(y_test, y_pred):
    fig, ax = dark_fig()
    residuals = np.asarray(y_test, dtype=float) - np.asarray(y_pred, dtype=float)
    if len(residuals) == 0:
        ax.text(0.5, 0.5, "No data to plot", ha="center", va="center", color=FG, transform=ax.transAxes)
        ax.set_title("Residual Plot")
        return fig
    ax.scatter(y_pred, residuals, alpha=0.5, color=ACCENT, s=20)
    ax.axhline(0, color="#F75F4F", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title("Residual Plot")
    fig.tight_layout()
    return fig


def plot_roc(y_test, y_proba):
    fig, ax = dark_fig()
    y_proba = np.asarray(y_proba)
    if y_proba.ndim != 2 or y_proba.shape[1] != 2:
        ax.text(0.5, 0.5, "ROC curve requires binary probabilities", ha="center", va="center",
                color=FG, transform=ax.transAxes)
        ax.set_title("ROC Curve")
        return fig
    fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=ACCENT, linewidth=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color=GRID, linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(facecolor=BG, labelcolor=FG, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def plot_comparison(comparison_results, metric):
    fig, ax = dark_fig(figsize=(7, 4))
    names, values = [], []
    for r in comparison_results:
        if "error" not in r and metric in r and pd.notna(r[metric]):
            names.append(r["Model"])
            values.append(r[metric])
    if not names:
        ax.text(0.5, 0.5, "No results for this metric", ha="center", va="center",
                color=FG, transform=ax.transAxes)
    else:
        ax.bar(names, values, color=ACCENT)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title(f"Model comparison: {metric}")
    ax.set_ylabel(metric)
    fig.tight_layout()
    return fig
