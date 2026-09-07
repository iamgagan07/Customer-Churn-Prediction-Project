"""
03_real_kaggle_churn_prediction.py
------------------------------------
Customer Churn Prediction on the REAL Kaggle/IBM Telco Customer Churn dataset
(WA_Fn-UseC_-Telco-Customer-Churn.csv, 7043 rows, 21 columns).

Pipeline:
1. Load & explore data (EDA)
2. Clean data & engineer features
3. Train/test split + preprocessing (encoding, scaling)
4. Train Logistic Regression and Random Forest models
5. Evaluate both models (accuracy, precision, recall, F1, confusion matrix, ROC-AUC)
6. Compare models and surface feature importance
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

sns.set_style("whitegrid")
DATA_PATH = "/home/claude/kaggle_data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT_DIR = "/home/claude/churn_project/outputs_real"
import os
os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# 1. LOAD DATA
# =========================================================
df = pd.read_csv(DATA_PATH)
print("=" * 60)
print("STEP 1: DATA OVERVIEW (REAL KAGGLE DATASET)")
print("=" * 60)
print(f"Shape: {df.shape}")

# TotalCharges has blank strings for customers with tenure=0 (new customers)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(f"\nMissing values after coercion:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nChurn distribution:\n{df['Churn'].value_counts()}")
print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.2%}")

# =========================================================
# 2. EXPLORATORY DATA ANALYSIS
# =========================================================
print("\n" + "=" * 60)
print("STEP 2: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

sns.countplot(data=df, x="Churn", hue="Churn", legend=False, ax=axes[0, 0])
axes[0, 0].set_title("Churn Distribution")

sns.countplot(data=df, x="Contract", hue="Churn", ax=axes[0, 1])
axes[0, 1].set_title("Churn by Contract Type")
axes[0, 1].tick_params(axis="x", rotation=15)

sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True, ax=axes[0, 2], element="step")
axes[0, 2].set_title("Tenure Distribution by Churn")

sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn", legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Monthly Charges by Churn")

sns.countplot(data=df, x="InternetService", hue="Churn", ax=axes[1, 1])
axes[1, 1].set_title("Churn by Internet Service")

numeric_df = df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]]
sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 2], cbar=False)
axes[1, 2].set_title("Correlation Matrix (Numeric Features)")

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/eda_overview.png", dpi=120)
plt.close()
print(f"Saved EDA visualizations -> {OUT_DIR}/eda_overview.png")

# =========================================================
# 3. DATA CLEANING & FEATURE ENGINEERING
# =========================================================
print("\n" + "=" * 60)
print("STEP 3: DATA CLEANING & FEATURE ENGINEERING")
print("=" * 60)

df_fe = df.copy()

# Impute the ~11 missing TotalCharges (new customers, tenure=0) with 0
df_fe["TotalCharges"] = df_fe["TotalCharges"].fillna(0)

# Encode target
df_fe["Churn"] = df_fe["Churn"].map({"Yes": 1, "No": 0})

# Feature engineering
df_fe["avg_monthly_spend"] = df_fe["TotalCharges"] / df_fe["tenure"].replace(0, 1)
df_fe["tenure_years"] = df_fe["tenure"] / 12
df_fe["is_new_customer"] = (df_fe["tenure"] <= 6).astype(int)
df_fe["num_addons"] = (
    (df_fe["OnlineSecurity"] == "Yes").astype(int) +
    (df_fe["OnlineBackup"] == "Yes").astype(int) +
    (df_fe["DeviceProtection"] == "Yes").astype(int) +
    (df_fe["TechSupport"] == "Yes").astype(int) +
    (df_fe["StreamingTV"] == "Yes").astype(int) +
    (df_fe["StreamingMovies"] == "Yes").astype(int)
)

print("Engineered features: avg_monthly_spend, tenure_years, is_new_customer, num_addons")

# Drop identifier
df_fe = df_fe.drop(columns=["customerID"])

# One-hot encode categoricals
categorical_cols = df_fe.select_dtypes(include="object").columns.tolist()
print(f"Categorical columns to encode: {categorical_cols}")

df_encoded = pd.get_dummies(df_fe, columns=categorical_cols, drop_first=True)
print(f"Final feature matrix shape: {df_encoded.shape}")

# =========================================================
# 4. TRAIN/TEST SPLIT + SCALING
# =========================================================
print("\n" + "=" * 60)
print("STEP 4: TRAIN/TEST SPLIT")
print("=" * 60)

X = df_encoded.drop(columns=["Churn"])
y = df_encoded["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================================================
# 5. MODEL TRAINING
# =========================================================
print("\n" + "=" * 60)
print("STEP 5: MODEL TRAINING")
print("=" * 60)

log_reg = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
log_reg.fit(X_train_scaled, y_train)
y_pred_lr = log_reg.predict(X_test_scaled)
y_proba_lr = log_reg.predict_proba(X_test_scaled)[:, 1]
print("Logistic Regression trained.")

rf = RandomForestClassifier(
    n_estimators=300, max_depth=10, min_samples_leaf=5,
    class_weight="balanced", random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]
print("Random Forest trained.")

# Also train without class_weight balancing, to show plain accuracy
# (many tutorials online report ~79-80% using this default setting)
log_reg_plain = LogisticRegression(max_iter=1000, random_state=42)
log_reg_plain.fit(X_train_scaled, y_train)
y_pred_lr_plain = log_reg_plain.predict(X_test_scaled)

rf_plain = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
rf_plain.fit(X_train, y_train)
y_pred_rf_plain = rf_plain.predict(X_test)

# =========================================================
# 6. EVALUATION
# =========================================================
def evaluate_model(name, y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba) if y_proba is not None else None
    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    if auc is not None:
        print(f"ROC-AUC  : {auc:.4f}")
    print(classification_report(y_true, y_pred, target_names=["No Churn", "Churn"]))
    return {"model": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "roc_auc": auc}

print("\n" + "=" * 60)
print("STEP 6: MODEL EVALUATION (class_weight='balanced')")
print("=" * 60)

results = []
results.append(evaluate_model("Logistic Regression (balanced)", y_test, y_pred_lr, y_proba_lr))
results.append(evaluate_model("Random Forest (balanced)", y_test, y_pred_rf, y_proba_rf))

print("\n" + "=" * 60)
print("STEP 6b: MODEL EVALUATION (plain / default settings)")
print("=" * 60)
results.append(evaluate_model("Logistic Regression (plain)", y_test, y_pred_lr_plain))
results.append(evaluate_model("Random Forest (plain)", y_test, y_pred_rf_plain))

results_df = pd.DataFrame(results)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))
results_df.to_csv(f"{OUT_DIR}/model_comparison_real.csv", index=False)

# --- Confusion matrices (balanced models) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, y_pred) in zip(axes, [("Logistic Regression", y_pred_lr), ("Random Forest", y_pred_rf)]):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    ax.set_title(f"Confusion Matrix: {name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrices.png", dpi=120)
plt.close()
print(f"\nSaved confusion matrices -> {OUT_DIR}/confusion_matrices.png")

# --- ROC curves ---
plt.figure(figsize=(7, 6))
for name, y_proba in [("Logistic Regression", y_proba_lr), ("Random Forest", y_proba_rf)]:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison (Real Kaggle Data)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/roc_curves.png", dpi=120)
plt.close()
print(f"Saved ROC curves -> {OUT_DIR}/roc_curves.png")

# --- Feature importance ---
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
top_features = importances.head(15)

plt.figure(figsize=(9, 7))
sns.barplot(x=top_features.values, y=top_features.index, hue=top_features.index, legend=False, palette="viridis")
plt.title("Top 15 Feature Importances (Random Forest, Real Data)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=120)
plt.close()
print(f"Saved feature importance chart -> {OUT_DIR}/feature_importance.png")

print("\n" + "=" * 60)
print("PIPELINE COMPLETE (REAL KAGGLE DATA)")
print("=" * 60)
