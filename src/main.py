import os
from preprocessing import load_breast_cancer_dataset, train_test_split_stratified, build_preprocessing_pipeline, plot_basic_eda
from model_gbm import build_gbm, evaluate_on_test, cross_val_check
from utils import save_model, plot_feature_importances
from sklearn.pipeline import Pipeline
import numpy as np
import pandas as pd
import joblib

def main():

    # ✅ Create figures directory if missing
    os.makedirs("figures", exist_ok=True)

    # 1) Load dataset
    X, y, feature_names = load_breast_cancer_dataset()

    # 2) EDA (save small set of figures for PPT)
    plot_basic_eda(X, y, out_dir="figures")

    # 3) Train/test split
    X_train, X_test, y_train, y_test = train_test_split_stratified(X, y, test_size=0.2, random_state=42)

    # 4) Preprocessing pipeline (no scaling for GBM)
    categorical_features = []  # change if using external data
    preprocessor = build_preprocessing_pipeline(categorical_features)

    # 5) Full pipeline with model
    gbm = build_gbm(
        random_state=42,
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        n_iter_no_change=10,
        validation_fraction=0.1
    )
    pipeline = Pipeline([
        ("preproc", preprocessor),
        ("gbm", gbm)
    ])

    # 6) Cross-val quick check on training set
    cv_scores = cross_val_check(gbm, X_train, y_train, cv=5)
    print("CV accuracy (5 folds):", cv_scores["accuracy"].mean(), cv_scores["accuracy"])
    print("CV ROC-AUC (5 folds):", cv_scores["roc_auc"].mean())

    # 7) Fit on training data
    pipeline.fit(X_train, y_train)

    # 8) Save model
    save_model(pipeline, path="model.joblib")

    # 9) Evaluate on test set
    metrics = evaluate_on_test(pipeline, X_test, y_test, out_dir="figures")
    print("Test metrics:", metrics)

    # 10) Feature importances (GBM lives at pipeline.named_steps['gbm'])
    model = pipeline.named_steps['gbm']
    feat_names = feature_names
    importances = model.feature_importances_

    # ✅ Plot top 15 features
    plot_feature_importances(feat_names, importances, out_path="figures/feature_importances.png", top_n=15)
    print("Top features saved to figures/feature_importances.png")

if __name__ == "__main__":
    main()
