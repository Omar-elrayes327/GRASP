"""GCN (Graph Convolutional Network) for the After-SNA setting (Phase 7).

Builds the student-resource bipartite graph from the R pipeline's edge lists
(`data/SNA_task/networks/edges_student_resource_day{cutoff}.csv`) and trains a
2-layer GCN (Kipf & Welling, 2017) transductively: all 32,593 students are
nodes in one graph, only the train split is labelled during training and the
test split is evaluated afterwards.

Student node features are the Before-SNA (traditional) features transformed by
the shared preprocessor (fitted on train only); resource nodes start from
constant features. The GCN therefore learns graph structure end-to-end instead
of using the hand-crafted SNA centrality features.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data_processing.split import SPLIT_COL
from src.evaluation.metrics import evaluate
from src.pipelines.experiment import CLASSES, prepare_experiment

HIDDEN_DIM = 128
EPOCHS = 300
LR = 0.01
DROPOUT = 0.3
SEED = 42


class GCN(nn.Module):
    """Two-layer GCN with a residual skip: H = ReLU(Â X W1), out = Â H W2 + X Ws.

    The skip connection keeps the student's own (tabular) signal through the two
    smoothing steps, which matters in this dense bipartite graph where each node
    aggregates over thousands of neighbours.
    """

    def __init__(self, in_dim: int, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.dropout = dropout
        self.conv1 = nn.Linear(in_dim, hidden)
        self.conv2 = nn.Linear(hidden, n_classes)
        self.skip = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, self.dropout, training=self.training)
        h = F.relu(torch.sparse.mm(norm, self.conv1(x)))
        h = F.dropout(h, self.dropout, training=self.training)
        return torch.sparse.mm(norm, self.conv2(h)) + self.skip(x)


def _student_keys(features: pd.DataFrame) -> pd.Series:
    return (
        features["code_module"]
        + "_"
        + features["code_presentation"]
        + "_"
        + features["id_student"].astype(str)
    )


def _normalized_adjacency(rows: np.ndarray, cols: np.ndarray,
                          n_students: int, n_resources: int) -> sp.coo_matrix:
    """Symmetric D^-1/2 (A + I) D^-1/2 of the bipartite graph, self-loops added."""
    n = n_students + n_resources
    bip_rows = np.concatenate([rows, cols + n_students])
    bip_cols = np.concatenate([cols, rows])
    values = np.ones(len(bip_rows), dtype=np.float32)
    a = sp.coo_matrix((values, (bip_rows, bip_cols)), shape=(n, n)).tocsr()
    a = a + sp.eye(n, format="csr")
    deg = np.asarray(a.sum(axis=1)).flatten()
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    return a.multiply(d_inv_sqrt[:, None]).multiply(d_inv_sqrt[None, :]).tocoo()


def _to_torch_sparse(coo: sp.coo_matrix) -> torch.Tensor:
    indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
    values = torch.tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


def build_graph_data(root, cutoff: int) -> dict:
    """Assemble node features, normalized adjacency and labels for one cutoff."""
    prepared = prepare_experiment(root, cutoff, "traditional")
    features = prepared["features"]
    preprocessor = prepared["preprocessor"]
    feature_cols = prepared["feature_cols"]

    x_students = preprocessor.transform(features[feature_cols]).astype(np.float32)
    n_students, d = x_students.shape

    edges = pd.read_csv(
        root / "data" / "SNA_task" / "networks" / f"edges_student_resource_day{cutoff}.csv"
    )
    edges["student_key"] = edges["from"].str.removeprefix("student:")
    edges["resource_key"] = edges["to"].str.removeprefix("resource:")

    student_index = {k: i for i, k in enumerate(_student_keys(features))}
    resource_keys = pd.unique(edges["resource_key"])
    resource_index = {k: i for i, k in enumerate(resource_keys)}
    n_resources = len(resource_keys)

    rows = edges["student_key"].map(student_index).to_numpy()
    cols = edges["resource_key"].map(resource_index).to_numpy()
    keep = ~(np.isnan(rows) | np.isnan(cols))
    rows, cols = rows[keep].astype(np.int64), cols[keep].astype(np.int64)

    x_all = np.vstack([x_students, np.ones((n_resources, d), dtype=np.float32)])
    norm = _normalized_adjacency(rows, cols, n_students, n_resources)

    y = pd.Categorical(features["final_result"], categories=CLASSES).codes.astype(np.int64)
    train_mask = (features[SPLIT_COL] == "train").to_numpy()
    return {
        "x": x_all,
        "norm": norm,
        "y": y,
        "train_mask": train_mask,
        "n_students": n_students,
        "n_resources": n_resources,
        "features": features,
        "preprocessor": preprocessor,
        "feature_cols": feature_cols,
        "edges": len(rows),
    }


def train_and_evaluate(root, cutoff: int, seed: int = SEED) -> dict:
    """Train the GCN and return metrics plus probabilities (test and all students)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = build_graph_data(root, cutoff)
    features = data["features"]
    train_mask = data["train_mask"]
    test_mask = ~train_mask

    x = torch.tensor(data["x"], dtype=torch.float32)
    norm = _to_torch_sparse(data["norm"])
    y = torch.tensor(data["y"], dtype=torch.long)

    model = GCN(x.shape[1], HIDDEN_DIM, len(CLASSES), DROPOUT)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    train_idx = torch.nonzero(torch.tensor(train_mask)).flatten()

    class_counts = torch.bincount(y[train_idx], minlength=len(CLASSES)).float()
    class_weights = (class_counts.sum() / (len(CLASSES) * class_counts)).to(x.device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        logits = model(x, norm)[: data["n_students"]]
        loss = loss_fn(logits[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"    [gcn] epoch {epoch + 1:3d}/{EPOCHS} loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(x, norm)[: data["n_students"]]
    proba_all = F.softmax(logits, dim=1).numpy()
    pred_all = proba_all.argmax(axis=1)

    test_proba = proba_all[test_mask]
    y_pred_labels = np.asarray(CLASSES)[pred_all[test_mask]]
    y_test_labels = features.loc[test_mask, "final_result"].to_numpy()

    metrics = evaluate(y_test_labels, y_pred_labels, test_proba, CLASSES)
    return {
        "metrics": metrics,
        "test_proba": test_proba,
        "all_proba": proba_all,
        "y_test_labels": y_test_labels,
        "y_pred_labels": y_pred_labels,
        "model": model,
        "preprocessor": data["preprocessor"],
        "feature_cols": data["feature_cols"],
        "graph": {"n_students": data["n_students"], "n_resources": data["n_resources"],
                  "edges": data["edges"], "in_dim": x.shape[1],
                  "hidden": HIDDEN_DIM, "epochs": EPOCHS, "lr": LR, "dropout": DROPOUT},
    }
