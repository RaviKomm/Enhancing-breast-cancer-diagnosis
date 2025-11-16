"""
preprocessing.py
Functions to prepare dataset for training: load, EDA helpers, train/test split, pipeline creation.
"""

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Dict

def load_breast_cancer_dataset():
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer(as_frame=True)
    X = data.frame.drop(columns=[data.target.name])
    y = data.frame[data.target.name]
    feature_names = list(X.columns)
    return X, y, feature_names

def train_test_split_stratified(X: pd.DataFrame, y: pd.Series, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

def build_preprocessing_pipeline(categorical_features: Optional[List[str]] = None):
    """
    For the breast_cancer dataset typically there are no categorical features.
    This function creates a ColumnTransformer to encode categoricals (if any).
    """
    if categorical_features is None:
        categorical_features = []

    transformers = []
    if categorical_features:
        cat = Pipeline([
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))
        ])
        transformers.append(("cat", cat, categorical_features))

    if transformers:
        preprocessor = ColumnTransformer(transformers=transformers, remainder="passthrough")
    else:
        preprocessor = "passthrough"

    return preprocessor

def plot_basic_eda(X: pd.DataFrame, y: pd.Series, out_dir: str = "figures"):
    import os
    os.makedirs(out_dir, exist_ok=True)

    # Class balance
    counts = y.value_counts().sort_index()  # 0/1
    fig, ax = plt.subplots(figsize=(4,3))
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Class balance")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    plt.tight_layout()
    fig.savefig(f"{out_dir}/class_balance.png")
    plt.close(fig)

    # Example: histogram for two features
    numeric_cols = X.select_dtypes(include=np.number).columns
    for col in numeric_cols[:2]:
        fig, ax = plt.subplots(figsize=(5,3))
        ax.hist(X[col], bins=30)
        ax.set_title(f"Distribution: {col}")
        fig.tight_layout()
        fig.savefig(f"{out_dir}/hist_{col}.png")
        plt.close(fig)
