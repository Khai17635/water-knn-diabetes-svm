# water-knn-diabetes-svm
Binary classification workflows on Water Potability (KNN, group-wise imputation, threshold tuning) and Pima Indians Diabetes (SVM RBF, class imbalance handling, leak-free preprocessing).

# Water Potability (KNN) & Diabetes Prediction (SVM)

End-to-end binary classification workflows covering exploratory data analysis, domain-specific missing value cleaning, leak-free preprocessing, threshold tuning, model comparison, and sample inference across two datasets: **Water Potability** and **Pima Indians Diabetes**.

## Overview

### Part 1 — Water Potability Classification (`water_potability.csv`)
- **Missing Value Analysis & Imputation:** Quantified `NaN` counts and percentages across all columns (focusing on `ph`, `Sulfate`, and `Trihalomethanes`) and imputed missing values using group-wise means per `Potability` class.
- **Distribution Visualization:** Plotted density histograms with KDE curves for `ph`, `Solids`, and `Sulfate` grouped by `Potability`.
- **KNN Modeling & Weight Comparison:** Split the dataset 80:20 with stratification (`stratify=y`), scaled features with `MinMaxScaler`, and compared `KNeighborsClassifier(n_neighbors=9)` using `weights='distance'` vs. `weights='uniform'` across Accuracy, Precision, Recall, and F1-score.
- **Decision Threshold Tuning:** Analyzed the real-world risk of Type I error (False Positive — predicting unsafe water as potable) and evaluated confusion matrices at probability thresholds `0.50`, `0.65`, and `0.75`.

### Part 2 — Diabetes Risk Prediction (`diabetes.csv`)
- **Medical Zero Cleaning:** Replaced medically invalid zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` with `NaN`.
- **Class Imbalance & Correlation Analysis:** Checked the `Outcome` class balance (~1.87:1 ratio), plotted the feature correlation heatmap after replacing invalid zeros with `NaN`, and ranked features by linear correlation with `Outcome`.
- **Leak-Free Preprocessing:** Split the dataset 80:20 with stratification (`stratify=y`), imputed missing entries using training-set medians (`X_train_d.median()`) to avoid data leakage, and standardized features with `StandardScaler`.
- **SVM Comparison & Inference:** Trained and compared default `SVC(kernel='rbf')` against `SVC(kernel='rbf', class_weight='balanced')` using Accuracy, Precision, Recall, F1-score, and ROC-AUC curves, saved the model, scaler, and training medians via `joblib`, and ran predictions on two patient profiles.

## Repository Structure

```text
├── 2045230048_TranNguyenKhai_De04.ipynb  # Main analysis and modeling notebook
├── water_potability.csv                  # Water quality dataset
├── diabetes.csv                          # Diabetes dataset (fetched automatically in notebook)
├── svm_diabetes_model.joblib             # Saved balanced RBF-SVM model
├── standard_scaler_diabetes.joblib       # Fitted StandardScaler
├── train_medians_diabetes.joblib         # Training-set medians used for imputation
└── README.md
