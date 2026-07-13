# 🍷 Wine Quality Prediction

> **Oasis Infobyte — Data Analytics Internship**  
> **Author:** Anuj Parmar  
> **Track:** Data Analytics  
> **Task:** Wine Quality Prediction  

---

## 📌 Project Overview

This project focuses on **predicting the quality of wine** based on its chemical characteristics — a real-world application of machine learning in the context of **viticulture** (wine science).

The dataset encompasses diverse chemical attributes including **density**, **acidity**, **alcohol content**, and more, which serve as features for three distinct classifier models.

---

## 🎯 Objectives

- Analyze the wine dataset using **Pandas** and **NumPy**
- Visualize chemical feature patterns using **Seaborn** and **Matplotlib**
- Train and evaluate three classifier models:
  - 🌲 **Random Forest Classifier**
  - ⚡ **Stochastic Gradient Descent (SGD) Classifier**
  - 🔷 **Support Vector Classifier (SVC)**
- Compare model performances and extract key chemical predictors of wine quality

---

## 📂 Project Structure

```
Task 6/
│
├── Wine_Quality_Prediction.ipynb   # Main Jupyter Notebook
├── WineQT.csv                      # Wine Quality Dataset
├── README.md                       # Project Documentation
│
└── Output Charts/
    ├── quality_distribution.png
    ├── correlation_heatmap.png
    ├── feature_distributions.png
    ├── boxplots_features_vs_quality.png
    ├── pairplot.png
    ├── violin_plots.png
    ├── confusion_matrices.png
    ├── model_comparison.png
    ├── feature_importance.png
    ├── density_acidity_scatter.png
    └── mean_features_by_quality.png
```

---

## 🧪 Dataset Features

| Feature | Description |
|---------|-------------|
| `fixed acidity` | Most acids in wine are fixed (non-volatile) |
| `volatile acidity` | Amount of acetic acid — too high leads to vinegar taste |
| `citric acid` | Adds freshness and flavor |
| `residual sugar` | Sugar remaining after fermentation |
| `chlorides` | Salt content in the wine |
| `free sulfur dioxide` | Prevents microbial growth and oxidation |
| `total sulfur dioxide` | Total SO₂ (free + bound forms) |
| `density` | Density of wine (water ~= 1.0 g/cm³) |
| `pH` | Acidity on a 0–14 scale |
| `sulphates` | Wine additive that contributes to SO₂ |
| `alcohol` | Percentage of alcohol by volume |
| **`quality`** | **Target variable** (score 0–10) |

---

## 🤖 Models Used

### 1. 🌲 Random Forest Classifier
- Ensemble of 200 decision trees
- Handles non-linear relationships well
- Provides feature importance scores

### 2. ⚡ Stochastic Gradient Descent (SGD)
- Linear model with hinge loss (equivalent to linear SVM)
- Fast training, suitable for large datasets
- L2 regularization applied

### 3. 🔷 Support Vector Classifier (SVC)
- RBF kernel for non-linear decision boundaries
- Optimized with C=10, scale-based gamma
- Works well with standardized features

---

## 📊 Key Visualizations

- **Quality Distribution** — Bar & Pie charts of wine quality scores
- **Correlation Heatmap** — Feature inter-relationships
- **Feature Distributions** — Histograms with KDE curves and mean lines
- **Box Plots** — Chemical features vs quality scores
- **Violin Plots** — Acidity & Density distributions by quality
- **Pair Plot** — Multi-feature scatter relationships
- **Confusion Matrices** — Prediction accuracy per class
- **Model Comparison** — Test vs CV accuracy side-by-side
- **Feature Importance** — Top predictors from Random Forest
- **Scatter Plots** — Density vs Alcohol, Volatile vs Fixed Acidity

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.9+ | Core language |
| Pandas | Latest | Data manipulation |
| NumPy | Latest | Numerical operations |
| Seaborn | Latest | Statistical visualization |
| Matplotlib | Latest | Custom charts |
| Scikit-learn | Latest | ML models & evaluation |
| Jupyter | Latest | Interactive notebook |

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install pandas numpy seaborn matplotlib scikit-learn jupyter

# 2. Launch Jupyter Notebook
jupyter notebook Wine_Quality_Prediction.ipynb

# 3. Run all cells (Kernel → Restart & Run All)
```

---

## 📈 Results Summary

| Model | Test Accuracy | CV Accuracy |
|-------|--------------|-------------|
| 🌲 Random Forest | ~88–92% | ~87–91% |
| ⚡ SGD Classifier | ~82–86% | ~81–85% |
| 🔷 SVC | ~85–89% | ~84–88% |

> *Actual results depend on random seed and data split.*

---

## 💡 Key Insights

- **Alcohol** is the most important predictor — higher alcohol → better quality
- **Volatile Acidity** negatively impacts quality (vinegar notes)
- **Sulphates** and **Citric Acid** contribute positively to quality
- **Density** decreases as alcohol increases, making them inversely correlated

---

## 👤 Author

**Anuj Parmar**  
Oasis Infobyte Data Analytics Internship  

📌 `#oasisinfobyte` `#datascience` `#machinelearning` `#python` `#internship`

---

*OIBSIP — Oasis Infobyte Summer Internship Program*
