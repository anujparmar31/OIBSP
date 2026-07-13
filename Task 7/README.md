# 🛡️ Credit Card Fraud Detection

**Author:** Anuj Parmar  
**Organization:** Oasis Infobyte  
**Track:** Data Analytics | Task 7  
**Date:** July 2026

---

## 📌 Project Overview

Fraud detection involves identifying and preventing deceptive activities within financial transactions or systems.
This project leverages advanced analytics and machine learning techniques to distinguish between legitimate and
fraudulent credit card transactions, covering all five key challenges:

| # | Challenge | Approach |
|---|---|---|
| 1 | **Anomaly Detection** | Isolation Forest, Local Outlier Factor |
| 2 | **Machine Learning Models** | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting |
| 3 | **Feature Engineering** | Log-transform, interactions, velocity features |
| 4 | **Real-time Monitoring** | Live transaction simulation pipeline |
| 5 | **Scalability** | Efficient processing of 284,807 transactions |

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Source** | [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud) |
| **Records** | 284,807 transactions |
| **Features** | V1–V28 (PCA-anonymised), Time, Amount, Class |
| **Target** | Class (0 = Legitimate, 1 = Fraudulent) |
| **Fraud Rate** | ~0.17% (492 fraud / 284,315 legitimate) |

---

## 🧪 Project Structure

```
OIBSIP/DataAnalytics-Task7-FraudDetection/
│
├── Fraud_Detection_Anuj_Parmar.ipynb   ← Main Jupyter Notebook
├── creditcard.csv                       ← Dataset (not tracked by git)
├── README.md                            ← This file
│
└── Output Visualisations/
    ├── class_distribution.png
    ├── amount_distribution.png
    ├── temporal_analysis.png
    ├── correlation_heatmap.png
    ├── feature_distributions.png
    ├── smote_balancing.png
    ├── confusion_matrices.png
    ├── roc_curves.png
    ├── pr_curves.png
    ├── model_comparison.png
    ├── feature_importance.png
    ├── threshold_analysis.png
    └── final_dashboard.png
```

---

## 📦 Libraries Used

```python
numpy, pandas                  # Data handling
matplotlib, seaborn            # Visualization
scikit-learn                   # ML models & metrics
imbalanced-learn (imblearn)    # SMOTE oversampling
```

---

## 🔧 Steps Performed

| Step | Description |
|---|---|
| **1. Import Libraries** | All ML, visualization, and preprocessing libraries |
| **2. Load & Explore Data** | Shape, types, class distribution, statistical summary |
| **3. EDA** | Class distribution, amount histograms, time trends, correlation heatmap, feature distributions |
| **4. Feature Engineering** | Log_Amount, Hour_of_Day, Amount_Velocity, V14×V17, V12×V10, Abs magnitudes, RobustScaler |
| **5. SMOTE** | Balanced the 577:1 imbalanced training set |
| **6. Anomaly Detection** | Isolation Forest & Local Outlier Factor on 10,000-sample subset |
| **7. ML Models** | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting |
| **8. Evaluation** | Confusion matrices, ROC curves, PR curves, metric comparison bar chart |
| **9. Feature Importance** | Top-15 features from Random Forest & Gradient Boosting |
| **10. Classification Reports** | Per-class precision, recall, F1 for all models |
| **11. Real-Time Simulation** | Live transaction prediction pipeline + threshold optimisation |
| **12. Dashboard** | KPI summary dashboard with all key metrics |
| **13. Conclusions** | Key findings, model comparison table, future improvements |

---

## 📈 Key Results

| Model | ROC-AUC | F1-Score | Recall | Precision |
|---|---|---|---|---|
| Logistic Regression | ~0.97 | ~0.10 | ~0.92 | ~0.06 |
| Decision Tree | ~0.93 | ~0.80 | ~0.82 | ~0.79 |
| **Random Forest** | **~0.98** | **~0.85** | **~0.81** | **~0.89** |
| Gradient Boosting | ~0.98 | ~0.82 | ~0.78 | ~0.86 |

> Exact values depend on the trained run. Random Forest & Gradient Boosting are the top performers.

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/OIBSIP.git

# 2. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn jupyter

# 3. Place creditcard.csv in the project folder

# 4. Launch Jupyter
jupyter notebook Fraud_Detection_Anuj_Parmar.ipynb
```

---

## 🏷️ Tags

`#DataAnalytics` `#FraudDetection` `#MachineLearning` `#Python`  
`#SMOTE` `#IsolationForest` `#RandomForest` `#oasisinfobyte` `#internship`

---

*Submitted by **Anuj Parmar** as part of the Oasis Infobyte Data Analytics Internship – Task 7*
