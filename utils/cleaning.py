"""
Data-cleaning operations.

Every function takes the current DataFrame plus an `opts` dict and returns
(new_df, message). The message is appended to the cleaning log in the UI.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler


def iqr_bounds(series: pd.Series, mult: float = 1.5):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - mult * iqr, q3 + mult * iqr


def _select_columns(d: pd.DataFrame, opts: dict, default_columns=None):
    """Resolve the columns for an operation.

    Omitted/None ``columns`` falls back to ``default_columns`` (for backwards
    compatibility), but an explicit empty selection raises instead of silently
    applying the operation to every column.
    """
    if "columns" in opts and opts["columns"] is not None:
        cols = list(opts["columns"])
    elif default_columns is not None:
        cols = list(default_columns)
    else:
        cols = []
    if not cols:
        raise ValueError("No columns selected. Choose at least one column.")
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise ValueError(f"Column(s) not found in dataset: {', '.join(map(str, missing))}")
    return cols


def apply_operation(df: pd.DataFrame, op: str, opts: dict):
    """Dispatches on `op` and returns (new_df, message)."""
    d = df.copy()
    opts = opts or {}

    # ---------- Missing values ----------
    if op == "drop_missing_rows":
        how = opts.get("how", "any")  # 'any' | 'all'
        before = len(d)
        d = d.dropna(how=how)
        return d, f"Dropped {before - len(d)} rows with missing values ({how})"

    if op == "drop_missing_cols":
        threshold = float(opts.get("threshold", 50))  # % missing
        miss_pct = d.isnull().mean() * 100
        drop_cols = miss_pct[miss_pct > threshold].index.tolist()
        d = d.drop(columns=drop_cols)
        return d, f"Dropped {len(drop_cols)} columns with >{threshold}% missing: {', '.join(drop_cols) or 'none'}"

    numeric_cols = d.select_dtypes(include=[np.number]).columns.tolist()

    if op == "fill_mean":
        cols = _select_columns(d, opts, numeric_cols)
        for c in cols:
            if pd.api.types.is_numeric_dtype(d[c]):
                d[c] = d[c].fillna(d[c].mean())
        return d, f"Filled missing values with mean in: {', '.join(cols)}"

    if op == "fill_median":
        cols = _select_columns(d, opts, numeric_cols)
        for c in cols:
            if pd.api.types.is_numeric_dtype(d[c]):
                d[c] = d[c].fillna(d[c].median())
        return d, f"Filled missing values with median in: {', '.join(cols)}"

    if op == "fill_mode":
        cols = _select_columns(d, opts, d.columns.tolist())
        for c in cols:
            if not d[c].mode().empty:
                d[c] = d[c].fillna(d[c].mode().iloc[0])
        return d, f"Filled missing values with mode in: {', '.join(cols)}"

    if op == "fill_constant":
        cols = _select_columns(d, opts, d.columns.tolist())
        value = opts.get("value", 0)
        for c in cols:
            fill_val = value
            if pd.api.types.is_bool_dtype(d[c]):
                if isinstance(value, str):
                    low = value.strip().lower()
                    if low in ("true", "1", "yes"):
                        fill_val = True
                    elif low in ("false", "0", "no"):
                        fill_val = False
                    else:
                        raise ValueError(f"Fill value '{value}' is not valid for boolean column '{c}'.")
            elif pd.api.types.is_numeric_dtype(d[c]):
                try:
                    num = float(str(value).strip())
                except ValueError as exc:
                    raise ValueError(
                        f"Fill value '{value}' is not numeric for numeric column '{c}'."
                    ) from exc
                if pd.api.types.is_integer_dtype(d[c]) and num.is_integer():
                    fill_val = int(num)
                else:
                    fill_val = num
            elif pd.api.types.is_datetime64_any_dtype(d[c]):
                fill_val = pd.to_datetime(value)
            elif not isinstance(value, str):
                fill_val = str(value)
            d[c] = d[c].fillna(fill_val)
        return d, f"Filled missing values with '{value}' in: {', '.join(cols)}"

    if op == "fill_ffill":
        cols = _select_columns(d, opts, d.columns.tolist())
        d[cols] = d[cols].ffill()
        return d, f"Forward-filled missing values in: {', '.join(cols)}"

    if op == "fill_bfill":
        cols = _select_columns(d, opts, d.columns.tolist())
        d[cols] = d[cols].bfill()
        return d, f"Backward-filled missing values in: {', '.join(cols)}"

    # ---------- Duplicates & outliers ----------
    if op == "remove_duplicates":
        before = len(d)
        d = d.drop_duplicates()
        return d, f"Removed {before - len(d)} duplicate rows"

    if op == "remove_outliers":
        cols = _select_columns(d, opts, numeric_cols)
        mult = float(opts.get("mult", 1.5))
        before = len(d)
        for c in cols:
            if pd.api.types.is_numeric_dtype(d[c]):
                valid = d[c].dropna()
                if valid.empty:
                    continue
                lo, hi = iqr_bounds(valid, mult)
                d = d[((d[c] >= lo) & (d[c] <= hi)) | d[c].isna()]
        return d, f"Removed {before - len(d)} outlier rows (IQR x{mult}) from: {', '.join(cols)}"

    if op == "cap_outliers":
        cols = _select_columns(d, opts, numeric_cols)
        mult = float(opts.get("mult", 1.5))
        for c in cols:
            if pd.api.types.is_numeric_dtype(d[c]):
                valid = d[c].dropna()
                if valid.empty:
                    continue
                lo, hi = iqr_bounds(valid, mult)
                d[c] = d[c].clip(lower=lo, upper=hi)
        return d, f"Capped outliers (IQR x{mult}) in: {', '.join(cols)}"

    # ---------- Column ops ----------
    if op == "drop_columns":
        cols = _select_columns(d, opts)
        if len(set(cols)) == len(d.columns) and len(d.columns) > 0:
            raise ValueError("Cannot drop every column. Keep at least one column.")
        d = d.drop(columns=cols)
        return d, f"Dropped columns: {', '.join(cols)}"

    if op == "rename_columns":
        mapping = opts.get("mapping", {})
        if not mapping:
            raise ValueError("No column renames specified. Use lines like 'old_name -> new_name'.")
        missing = [k for k in mapping if k not in d.columns]
        if missing:
            raise ValueError(f"Column(s) not found in dataset: {', '.join(map(str, missing))}")
        renamed = d.rename(columns=mapping)
        if renamed.columns.duplicated().any():
            dupes = renamed.columns[renamed.columns.duplicated()].tolist()
            raise ValueError(f"Renaming would create duplicate column names: {', '.join(dupes)}")
        pairs = ", ".join(f"{k} -> {v}" for k, v in mapping.items())
        return renamed, f"Renamed columns: {pairs}"

    # ---------- Type casting ----------
    if op == "to_numeric":
        cols = _select_columns(d, opts)
        notes = []
        for c in cols:
            before_na = int(d[c].isna().sum())
            converted = pd.to_numeric(d[c], errors="coerce")
            new_na = int(converted.isna().sum()) - before_na
            d[c] = converted
            if new_na > 0:
                notes.append(f"{c}: {new_na} coerced to NaN")
        extra = f" ({'; '.join(notes)})" if notes else ""
        return d, f"Cast to numeric: {', '.join(cols)}{extra}"

    if op == "to_datetime":
        cols = _select_columns(d, opts)
        notes = []
        for c in cols:
            before_na = int(d[c].isna().sum())
            converted = pd.to_datetime(d[c], errors="coerce")
            new_na = int(converted.isna().sum()) - before_na
            d[c] = converted
            if new_na > 0:
                notes.append(f"{c}: {new_na} coerced to NaT")
        extra = f" ({'; '.join(notes)})" if notes else ""
        return d, f"Cast to datetime: {', '.join(cols)}{extra}"

    if op == "to_category":
        cols = _select_columns(d, opts)
        for c in cols:
            d[c] = d[c].astype("category")
        return d, f"Cast to category: {', '.join(cols)}"

    if op == "to_string":
        cols = _select_columns(d, opts)
        for c in cols:
            d[c] = d[c].astype(str)
        return d, f"Cast to string: {', '.join(cols)}"

    # ---------- Encoding ----------
    if op == "label_encode":
        cols = _select_columns(d, opts)
        for c in cols:
            le = LabelEncoder()
            mask = d[c].notnull()
            encoded = pd.Series(np.nan, index=d.index, dtype="float64")
            encoded.loc[mask] = le.fit_transform(d.loc[mask, c].astype(str)).astype(float)
            d[c] = encoded
        return d, f"Label-encoded: {', '.join(cols)}"

    if op == "onehot_encode":
        cols = _select_columns(d, opts)
        drop_first = bool(opts.get("drop_first", False))
        # dtype=int keeps one-hot columns numeric; pandas 3 defaults to bool,
        # which select_dtypes(include=[np.number]) ignores.
        d = pd.get_dummies(d, columns=cols, drop_first=drop_first, dtype=int)
        return d, f"One-hot encoded: {', '.join(cols)} (drop_first={drop_first})"

    # ---------- Scaling ----------
    if op == "standard_scale":
        cols = _select_columns(d, opts, numeric_cols)
        scaler = StandardScaler()
        d[cols] = scaler.fit_transform(d[cols])
        return d, f"Standard-scaled (z-score): {', '.join(cols)}"

    if op == "minmax_scale":
        cols = _select_columns(d, opts, numeric_cols)
        feature_range = (float(opts.get("min", 0)), float(opts.get("max", 1)))
        if feature_range[0] >= feature_range[1]:
            raise ValueError("Minimum must be less than maximum.")
        scaler = MinMaxScaler(feature_range=feature_range)
        d[cols] = scaler.fit_transform(d[cols])
        return d, f"Min-max scaled to {feature_range}: {', '.join(cols)}"

    raise ValueError(f"Unknown cleaning operation: {op}")


# Category groupings used to render the Clean page's UI sections
OPERATION_GROUPS = {
    "Missing Values": [
        ("drop_missing_rows", "Drop rows with missing values"),
        ("drop_missing_cols", "Drop columns above a missing % threshold"),
        ("fill_mean", "Fill with mean (numeric)"),
        ("fill_median", "Fill with median (numeric)"),
        ("fill_mode", "Fill with mode"),
        ("fill_constant", "Fill with a constant value"),
        ("fill_ffill", "Forward fill"),
        ("fill_bfill", "Backward fill"),
    ],
    "Duplicates and Outliers": [
        ("remove_duplicates", "Remove duplicate rows"),
        ("remove_outliers", "Remove outliers (IQR rule)"),
        ("cap_outliers", "Cap outliers (IQR rule)"),
    ],
    "Column Operations": [
        ("drop_columns", "Drop columns"),
        ("rename_columns", "Rename columns"),
    ],
    "Type Casting": [
        ("to_numeric", "Cast to numeric"),
        ("to_datetime", "Cast to datetime"),
        ("to_category", "Cast to category"),
        ("to_string", "Cast to string"),
    ],
    "Encoding": [
        ("label_encode", "Label encode"),
        ("onehot_encode", "One-hot encode"),
    ],
    "Scaling": [
        ("standard_scale", "Standard scale (z-score)"),
        ("minmax_scale", "Min-max scale"),
    ],
}
