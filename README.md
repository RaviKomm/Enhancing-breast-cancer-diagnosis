# Week 3 Assignment — Disease Diagnosis with Gradient Boosting (CST 600)

This project implements a **Gradient Boosting Machine (GBM)** model for disease diagnosis using the **Breast Cancer Wisconsin Diagnostic Dataset** from scikit-learn.  
The entire project is built in **VS Code** with **Python scripts** and version-controlled using **GitHub**.

---

## 📌 1. Dataset

**Dataset Source:**  
`sklearn.datasets.load_breast_cancer()` (built-in)

- No external dataset downloads required  
- No `data/` folder needed  
- No missing values  
- 569 samples, 30 numerical features  
- Target: malignant (1) vs benign (0)

---

## 📌 2. Project Structure

Your actual structure:

<repo-root>/
│
├── README.md
├── requirements.txt
│
├── src/
│ ├── main.py
│ ├── preprocessing.py
│ ├── model_gbm.py
│ └── utils.py
│
└── figures/
└── (auto-generated plots)

yaml
Copy code

Notes:
- `figures/` is created automatically by `main.py`  
- No `data/` directory (not needed)  
- `model.joblib` is created after running the script, but it is optional to commit

---

## 📌 3. Environment Setup

### Create virtual environment
```bash
python -m venv .venv
Activate environment (Windows)
bash
Copy code
.venv\Scripts\activate
Install required libraries
bash
Copy code
pip install -r requirements.txt
📌 4. How to Run the Project
bash
Copy code
python src/main.py
This will:

Run EDA

Train/test split

Fit the GBM model

Perform 5-fold cross-validation

Evaluate on test set

Save feature importance plot

Save confusion matrix plot

Save model.joblib (optional)

📌 5. Exploratory Data Analysis (EDA)
The script generates:

Histogram for numeric features

Boxplot for outlier inspection

Correlation heatmap

All saved automatically to:

Copy code
figures/
You can use these images in your PPT.

📌 6. Preprocessing
Stratified 80/20 split

No missing values → no imputation required

No categorical columns → no encoding

No scaling → GBM handles raw numeric features

Everything wrapped in a scikit-learn Pipeline

📌 7. Gradient Boosting Classifier
Using:

sklearn.ensemble.GradientBoostingClassifier

Hyperparameters used (with justification)
Parameter	Value	Reason
n_estimators	200	Boosting stages for higher accuracy
learning_rate	0.05	Prevents overfitting, steady learning
max_depth	3	Shallow trees reduce variance
subsample	0.9	Stochastic boosting → better generalization
n_iter_no_change	10	Early stopping
validation_fraction	0.1	Used for early stopping
random_state	42	Reproducibility

📌 8. Evaluation Metrics
Cross-Validation (5-fold)
CV Accuracy ≈ 0.95

CV ROC-AUC ≈ 0.99

Test Set Performance
makefile
Copy code
accuracy:     ~0.94
precision:    ~0.95
recall:       ~0.96
f1:           ~0.95
roc_auc:      ~0.98
Plots saved:

figures/confusion_matrix.png

figures/feature_importances.png

📌 9. Feature Importance Interpretation
Most influential predictors:

worst concave points

mean concavity

mean perimeter

worst radius

worst area

Healthcare explanation:
Tumors with irregular shape and larger size are more likely to be malignant. The model identifies these factors as most important.

📌 10. Responsible Modeling Notes
No sensitive or demographic features were used

No patient-identifying information

The model supports clinical decision-making but does not replace diagnosis

Cross-validation reduces overfitting risk

📌 11. How to Reproduce
Clone repo

Create & activate virtual environment

Install requirements

Run:

css
Copy code
python src/main.py
View generated figures in /figures

Include results in PPT and 5–7 min video

📌 12. APA References
Scikit-learn. (2024). Breast cancer Wisconsin dataset.
https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset

Scikit-learn. (2024). GradientBoostingClassifier documentation.
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html

Scikit-learn. (2024). Model Evaluation: Classification.
https://scikit-learn.org/stable/modules/model_evaluation.html

"# Enhancing-breast-cancer-diagnosis" 
