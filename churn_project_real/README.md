# Customer Churn Prediction System

Predicts telecom customer churn using **Logistic Regression** and **Random Forest**, with full EDA, feature engineering, and multi-metric model evaluation.

**Tech stack:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

---

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample dataset, via Kaggle)
- 7,043 customers, 21 features (demographics, account info, services subscribed)
- Target: `Churn` (Yes/No) — **26.54%** of customers churned

---

## Results

Two configurations were evaluated: **default** scikit-learn settings, and **class-weight balanced** (which compensates for the ~73%/27% class imbalance).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (default) | **80.41%** | 0.664 | 0.529 | 0.589 | — |
| Random Forest (default) | 78.92% | 0.631 | 0.495 | 0.555 | — |
| Logistic Regression (class-balanced) | 74.02% | 0.507 | **0.794** | 0.619 | **0.846** |
| Random Forest (class-balanced) | 76.44% | 0.540 | 0.762 | **0.632** | 0.845 |

### What these metrics mean

All metrics below derive from the **confusion matrix**, which compares predicted vs. actual outcomes:

|  | Predicted: No Churn | Predicted: Churn |
|---|---|---|
| **Actual: No Churn** | True Negative (TN) | False Positive (FP) |
| **Actual: Churn** | False Negative (FN) | True Positive (TP) |

- **Precision** — `TP / (TP + FP)`. Of everyone flagged as likely to churn, how many actually churned. High precision = fewer wasted retention offers on customers who were never leaving.
- **Recall** — `TP / (TP + FN)`. Of everyone who actually churned, how many were caught. High recall = fewer churners slip through unnoticed.
- **F1-Score** — harmonic mean of precision and recall, `2 × (P × R)/(P + R)`. A single balanced score, useful when neither false positives nor false negatives is clearly more important.
- **ROC-AUC** — measures how well the model *ranks* customers by churn risk across all thresholds, independent of any single cutoff. 0.5 = random guessing, 1.0 = perfect. Our ~0.845 is a good score.

### Why accuracy alone is misleading here

With only ~27% of customers churning, a model that *always* predicts "no churn" would score ~73% accuracy while catching zero actual churners. This is why precision, recall, F1, and ROC-AUC are reported alongside accuracy — they reveal *how* a model is right or wrong, not just how often.

**Practical takeaway:** the default models get higher accuracy but only catch about half of actual churners. The class-balanced models trade some accuracy for catching ~76–79% of churners — usually the better choice for a real retention campaign, where missing a churner (losing a paying customer) is costlier than a false alarm (an unnecessary discount offer).

---

## Project Structure

```
├── WA_Fn-UseC_-Telco-Customer-Churn.csv     # Real Kaggle dataset
├── 03_real_kaggle_churn_prediction.py        # Full pipeline script
└── outputs/
    ├── eda_overview.png                      # Exploratory data analysis charts
    ├── confusion_matrices.png                # Confusion matrices for both models
    ├── roc_curves.png                        # ROC curve comparison
    ├── feature_importance.png                # Top 15 Random Forest feature importances
    └── model_comparison_real.csv             # All metrics in one table
```

## Pipeline

1. **Load & explore data** — check shape, missing values, churn distribution
2. **Clean data** — coerce `TotalCharges` to numeric, impute 11 missing values (new customers with 0 tenure)
3. **Feature engineering** — `avg_monthly_spend`, `tenure_years`, `is_new_customer`, `num_addons`
4. **Encode & scale** — one-hot encode categoricals, standardize numeric features for Logistic Regression
5. **Train models** — Logistic Regression and Random Forest, both default and class-balanced
6. **Evaluate** — accuracy, precision, recall, F1, ROC-AUC, confusion matrices, feature importance

## Key Churn Drivers (from feature importance / coefficients)

- **Contract type** — month-to-month customers churn far more than 1-year/2-year contract holders
- **Tenure** — newer customers are much more likely to churn
- **Monthly charges** — higher charges correlate with higher churn
- **Internet service type** — fiber optic customers churn more than DSL
- **Add-on services** (online security, tech support) — customers without these churn more

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python3 03_real_kaggle_churn_prediction.py
```

Outputs (charts + metrics CSV) are saved to `outputs/`.

## Possible Extensions

- Hyperparameter tuning with `GridSearchCV`
- Gradient boosting (XGBoost, LightGBM)
- SHAP values for per-customer explainability
- Cost-sensitive decision thresholding based on retention-offer cost vs. customer lifetime value
- Deploy as a Flask/FastAPI scoring endpoint
