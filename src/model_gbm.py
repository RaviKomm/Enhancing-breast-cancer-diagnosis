"""
model_gbm.py
Train, cross-validate, evaluate a GradientBoostingClassifier, and save results/plots.
"""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay)
import matplotlib.pyplot as plt
import joblib
from typing import Dict

def build_gbm(random_state: int = 42,
              n_estimators: int = 200,
              learning_rate: float = 0.1,
              max_depth: int = 3,
              subsample: float = 1.0,
              n_iter_no_change: int = None,
              validation_fraction: float = 0.1) -> GradientBoostingClassifier:
    """
    Returns a configured GradientBoostingClassifier with sensible defaults.
    - n_estimators=200: enough trees for learning with shrinkage
    - learning_rate=0.1: standard starting point
    - max_depth=3: shallow trees reduce overfitting
    - subsample: 1.0 (use <1 for stochastic GBM)
    - early stopping optional via n_iter_no_change
    """
    params = dict(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        random_state=random_state
    )
    if n_iter_no_change is not None:
        params["n_iter_no_change"] = n_iter_no_change
        params["validation_fraction"] = validation_fraction

    model = GradientBoostingClassifier(**params)
    return model

def evaluate_on_test(model, X_test, y_test, out_dir="figures") -> Dict:
    import os
    os.makedirs(out_dir, exist_ok=True)

    y_proba = model.predict_proba(X_test)[:,1]
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4,4))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Confusion matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, val, ha='center', va='center')
    fig.tight_layout()
    fig.savefig(f"{out_dir}/confusion_matrix.png")
    plt.close(fig)

    # ROC curve
    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/roc_curve.png")
    plt.close()

    return metrics

def cross_val_check(model, X_train, y_train, cv=5):
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = {
        "accuracy": cross_val_score(model, X_train, y_train, scoring="accuracy", cv=skf),
        "roc_auc": cross_val_score(model, X_train, y_train, scoring="roc_auc", cv=skf)
    }
    return scores
