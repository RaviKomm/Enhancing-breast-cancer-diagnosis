"""Small utility functions: save/load model, feature importance plotting."""

import matplotlib.pyplot as plt
import os
import numpy as np
from typing import Sequence

def save_model(model, path="model.joblib"):
    import joblib
    joblib.dump(model, path)

def plot_feature_importances(feature_names: Sequence[str], importances: Sequence[float], out_path="figures/feature_importances.png", top_n=15):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    idx = np.argsort(importances)[::-1][:top_n]
    top_feats = [feature_names[i] for i in idx]
    top_imp = [importances[i] for i in idx]
    fig, ax = plt.subplots(figsize=(6, max(3, 0.3*len(top_feats))))
    ax.barh(range(len(top_feats))[::-1], top_imp)
    ax.set_yticks(range(len(top_feats)))
    ax.set_yticklabels(top_feats[::-1])
    ax.set_title("Top feature importances")
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
