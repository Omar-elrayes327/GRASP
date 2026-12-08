"""GCN (Graph Convolutional Network) for the After-SNA setting (Phase 7).

Builds the student-resource bipartite graph from the R pipeline's edge lists
(`data/SNA_task/networks/edges_student_resource_day{cutoff}.csv`) and trains a
2-layer GCN (Kipf & Welling, 2017) transductively: all 32,593 students are
nodes in one graph, only the train split is labelled during training and the
test split is evaluated afterwards.

Hyperparameters (hidden size, learning rate) are selected on a stratified
validation slice of the train nodes by ``tune_gcn`` (cached), since standard
k-fold CV does not apply to a single transductive graph.

Student node features are the Before-SNA (traditional) features transformed by
the shared preprocessor (fitted on train only); resource nodes start from
constant features. The GCN therefore learns graph structure end-to-end instead
of using the hand-crafted SNA centrality features.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src.data_processing.split import SPLIT_COL
from src.evaluation.metrics import evaluate
from src.pipelines.experiment import CLASSES, prepare_experiment

GCN_DEFAULTS = {"hidden": 128, "dropout": 0.3, "lr": 0.01, "epochs": 300}
GCN_TUNE_GRID = [
    {"hidden": 64, "lr": 0.01},
    {"hidden": 128, "lr": 0.01},
    {"hidden": 64, "lr": 0.005},
    {"hidden": 128, "lr": 0.005},
]
TUNE_EPOCHS = 120
TUNE_WORKERS = 4
SEED = 42


def _tuning_cache_path(root: Path) -> Path:
    return root / "artifacts" / "models" / "tuning_cache" / "gcn_tuned.json"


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


def _train_gcn(x, norm, y, train_idx, config: dict, epochs: int,
               seed: int, label: str) -> "GCN":
    """Train a GCN with the given hyperparameters on the given node indices."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = GCN(x.shape[1], config["hidden"], len(CLASSES), config["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    class_counts = torch.bincount(y[train_idx], minlength=len(CLASSES)).float()
    class_weights = (class_counts.sum() / (len(CLASSES) * class_counts))
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x, norm)[: x.shape[0]]
        loss = loss_fn(logits[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"    [gcn] {label} epoch {epoch + 1:3d}/{epochs} loss={loss.item():.4f}")
    return model


def _gcn_macro_f1(model, x, norm, y, mask) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(x, norm)[: x.shape[0]]
    pred = logits[mask].argmax(dim=1).numpy()
    return float(f1_score(y[mask].numpy(), pred, average="macro"))


def _gcn_tune_trial(args: tuple) -> tuple:
    """One tuning trial (runs in its own process): train on a sub-train slice and
    score the held-out validation slice."""
    root, cutoff, overrides, trial, n_trials = args
    root = Path(root)
    torch.set_num_threads(2)
    data = build_graph_data(root, cutoff)
    x = torch.tensor(data["x"], dtype=torch.float32)
    norm = _to_torch_sparse(data["norm"])
    y = torch.tensor(data["y"], dtype=torch.long)

    train_nodes = np.nonzero(data["train_mask"])[0]
    sub_train, val = train_test_split(
        train_nodes, test_size=0.2, random_state=SEED, stratify=data["y"][train_nodes]
    )
    sub_train_idx = torch.tensor(sub_train, dtype=torch.long)
    val_idx = torch.tensor(val, dtype=torch.long)

    config = {**GCN_DEFAULTS, **overrides}
    model = _train_gcn(x, norm, y, sub_train_idx, config, TUNE_EPOCHS,
                       SEED, label=f"tune {trial}/{n_trials}")
    val_f1 = _gcn_macro_f1(model, x, norm, y, val_idx)
    print(f"    [gcn] tune {trial}/{n_trials} {overrides} val_macro_f1={val_f1:.4f}")
    return overrides, val_f1


def tune_gcn(root: Path, cutoff: int = 28) -> dict:
    """Coarse hyperparameter search for the GCN on a held-out validation slice
    of the train nodes (transductive graphs cannot use standard k-fold CV).
    Trials run in parallel processes. Runs once per repository and caches the
    chosen configuration."""
    cache_path = _tuning_cache_path(root)
    if cache_path.exists():
        config = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"    [gcn] loaded cached tuned config: {config}")
        return config

    print(f"    [gcn] tuning hidden/lr on a Day {cutoff} validation split "
          f"({TUNE_EPOCHS} epochs per config, {TUNE_WORKERS} parallel workers)...")
    trials = [(str(root), cutoff, overrides, i, len(GCN_TUNE_GRID))
              for i, overrides in enumerate(GCN_TUNE_GRID, start=1)]
    results = []
    with ProcessPoolExecutor(max_workers=TUNE_WORKERS) as pool:
        for overrides, val_f1 in pool.map(_gcn_tune_trial, trials):
            results.append((overrides, val_f1))
    overrides, val_f1 = max(results, key=lambda r: r[1])
    best = {"config": {**GCN_DEFAULTS, **overrides}, "val_macro_f1": val_f1,
            "tuned_on": f"day{cutoff} validation split"}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(f"    [gcn] tuned config: {best['config']} val_macro_f1={best['val_macro_f1']:.4f}")
    return best


def train_and_evaluate(root, cutoff: int, seed: int = SEED, config: dict | None = None) -> dict:
    """Train the GCN with the tuned configuration (tuned first if needed) and
    return metrics plus probabilities (test and all students)."""
    if config is None:
        cached = _tuning_cache_path(root)
        if cached.exists():
            config = json.loads(cached.read_text(encoding="utf-8"))["config"]
        else:
            config = dict(GCN_DEFAULTS)

    torch.manual_seed(seed)
    np.random.seed(seed)

    data = build_graph_data(root, cutoff)
    features = data["features"]
    train_mask = data["train_mask"]
    test_mask = ~train_mask

    x = torch.tensor(data["x"], dtype=torch.float32)
    norm = _to_torch_sparse(data["norm"])
    y = torch.tensor(data["y"], dtype=torch.long)

    train_idx = torch.nonzero(torch.tensor(train_mask)).flatten()
    model = _train_gcn(x, norm, y, train_idx, config, config["epochs"], seed,
                       label="train")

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
                  "hidden": config["hidden"], "epochs": config["epochs"],
                  "lr": config["lr"], "dropout": config["dropout"]},
    }
