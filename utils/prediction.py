"""
Single-row and batch prediction — ported from `handle_predict()`.
"""

import numpy as np
import pandas as pd


def predict_single(model, feature_cols, task, input_values: dict, label_classes=None):
    feature_cols = list(feature_cols or [])
    if not feature_cols:
        raise ValueError("This model has no feature columns recorded. Train a model first.")
    row = {}
    for c in feature_cols:
        v = input_values.get(c)
        if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
            row[c] = 0.0
            continue
        try:
            row[c] = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for feature '{c}': {v!r}") from exc
    if not np.isfinite(list(row.values())).all():
        raise ValueError("Input values must be finite numbers (no NaN or infinity).")
    X = pd.DataFrame([row])[feature_cols].values

    pred = model.predict(X)[0]
    result = {"prediction": None, "confidence": None, "probabilities": None}

    if task == "classification":
        pred_label = label_classes[int(pred)] if label_classes else pred
        result["prediction"] = pred_label
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            classes = label_classes if label_classes else [str(c) for c in model.classes_]
            result["probabilities"] = dict(zip(classes, [round(float(p), 4) for p in proba]))
            result["confidence"] = round(float(proba.max()) * 100, 2)
    else:
        result["prediction"] = round(float(pred), 4)

    return result


def predict_batch(model, feature_cols, task, batch_df: pd.DataFrame, target_col: str, label_classes=None):
    feature_cols = list(feature_cols or [])
    if not feature_cols:
        raise ValueError("This model has no feature columns recorded. Train a model first.")
    if batch_df is None or batch_df.empty:
        raise ValueError("Uploaded file contains no rows.")
    missing = [c for c in feature_cols if c not in batch_df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required feature columns: {', '.join(missing)}")

    raw_batch = batch_df[feature_cols]
    numeric_batch = raw_batch.apply(pd.to_numeric, errors="coerce")
    invalid = numeric_batch.isna() & ~raw_batch.isna()
    if invalid.any().any():
        details = ", ".join(
            f"{c}: {int(invalid[c].sum())}" for c in feature_cols if invalid[c].any()
        )
        raise ValueError(f"Batch file contains non-numeric feature values ({details}).")
    X = numeric_batch.fillna(0).to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Batch file contains non-finite feature values (NaN/inf).")
    preds = model.predict(X)

    out = batch_df.copy()
    pred_col = f"predicted_{target_col}"

    if task == "classification":
        if label_classes:
            out[pred_col] = [label_classes[int(p)] for p in preds]
        else:
            out[pred_col] = preds
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            classes = label_classes if label_classes else [str(c) for c in model.classes_]
            for i, cls_name in enumerate(classes):
                out[f"prob_{cls_name}"] = np.round(proba[:, i], 4)
        summary = out[pred_col].value_counts().to_dict()
    else:
        out[pred_col] = np.round(preds, 4)
        summary = {
            "mean": round(float(np.mean(preds)), 4),
            "median": round(float(np.median(preds)), 4),
            "std": round(float(np.std(preds)), 4),
            "min": round(float(np.min(preds)), 4),
            "max": round(float(np.max(preds)), 4),
        }

    return out, summary
