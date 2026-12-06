"""SHAP-based explainability for the tree models (Phase 8.4)."""

import numpy as np
import pandas as pd
import shap

from src.pipelines.experiment import CLASSES


def shap_importance(
    model, X_sample: np.ndarray, feature_names: list[str], n_top: int = 15
) -> dict[str, pd.DataFrame]:
    """Mean |SHAP| per class for the top ``n_top`` features.

    Returns a DataFrame per class (feature, mean_abs_shap).
    """
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_sample)
    if isinstance(values, list):
        per_class = [np.asarray(v) for v in values]
    else:
        arr = np.asarray(values)
        if arr.ndim == 3:
            per_class = [arr[:, :, i] for i in range(arr.shape[2])]
        else:
            raise ValueError(f"Unexpected SHAP output shape: {arr.shape}")

    tables: dict[str, pd.DataFrame] = {}
    for cls, vals in zip(CLASSES, per_class):
        mean_abs = np.abs(vals).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:n_top]
        tables[cls] = pd.DataFrame(
            {
                "feature": np.asarray(feature_names)[order],
                "mean_abs_shap": mean_abs[order],
            }
        )
    return tables


def shap_top_features_csv(tables: dict[str, pd.DataFrame], out_path) -> None:
    frames = [t.assign(class_label=cls) for cls, t in tables.items()]
    pd.concat(frames, ignore_index=True).to_csv(out_path, index=False)
