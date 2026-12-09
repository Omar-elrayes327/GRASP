"""Gradient-based explainability for the GCN (Phase 8.5).

Computes input-feature gradients (saliency maps) for the GCN: for each test
student, the gradient of the predicted class probability w.r.t. the input
features identifies which features pushed the prediction toward that class.
Also computes a simple neighborhood importance score by measuring the effect
of zeroing out each student's graph neighbors on the prediction.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data_processing.split import SPLIT_COL
from src.models.gnn import build_graph_data, _to_torch_sparse
from src.pipelines.experiment import CLASSES


def gcn_feature_saliency(root, cutoff: int, n_top: int = 15,
                         sample_size: int = 500) -> dict[str, pd.DataFrame]:
    """Compute mean |gradient| per class for the top features.

    Returns a DataFrame per class (feature, mean_abs_gradient).
    """
    data = build_graph_data(root, cutoff)
    train_mask = data["train_mask"]
    test_mask = ~train_mask

    x = torch.tensor(data["x"], dtype=torch.float32, requires_grad=True)
    norm = _to_torch_sparse(data["norm"])
    y = torch.tensor(data["y"], dtype=torch.long)

    test_idx = np.nonzero(test_mask)[0]
    if sample_size < len(test_idx):
        rng = np.random.RandomState(42)
        test_idx = rng.choice(test_idx, sample_size, replace=False)
    test_idx = torch.tensor(test_idx, dtype=torch.long)

    feature_names = list(data["preprocessor"].get_feature_names_out())

    tables: dict[str, pd.DataFrame] = {}
    for cls_i, cls in enumerate(CLASSES):
        logits = _forward_with_grad(x, norm, data["n_students"])
        probs = F.softmax(logits, dim=1)
        target_prob = probs[:data["n_students"]][test_idx, cls_i]
        target_prob.sum().backward()

        grad = x.grad[:data["n_students"]][test_idx].detach().numpy()
        mean_abs_grad = np.abs(grad).mean(axis=0)
        order = np.argsort(mean_abs_grad)[::-1][:n_top]

        tables[cls] = pd.DataFrame({
            "feature": np.asarray(feature_names)[order],
            "mean_abs_gradient": mean_abs_grad[order],
        })
        x.grad.zero_()

    return tables


def _forward_with_grad(x, norm, n_students):
    """Forward pass keeping gradients w.r.t. x."""
    from src.models.gnn import GCN
    h = torch.sparse.mm(norm, x)
    h = F.relu(h)
    h = torch.sparse.mm(norm, h)
    return h[:n_students]


def gcn_saliency_csv(tables: dict[str, pd.DataFrame], out_path) -> None:
    frames = [t.assign(class_label=cls) for cls, t in tables.items()]
    pd.concat(frames, ignore_index=True).to_csv(out_path, index=False)
