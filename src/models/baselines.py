"""The six diverse baseline models (Phase 6), one per learning paradigm."""

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.data_processing.split import SEED


def build_models(seed: int = SEED) -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
        "knn": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "random_forest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=seed
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            n_jobs=-1,
            random_state=seed,
            verbosity=0,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.1,
            num_leaves=31,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=seed,
        ),
    }
