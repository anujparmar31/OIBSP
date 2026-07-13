# 📊 Retail Sales Data — Exploratory Data Analysis (EDA)

> **Oasis Infobyte Data Analytics Internship | Python – Task 2 – EDA Retail Sales**

---

## 📌 Project Overview

This project performs a comprehensive **Exploratory Data Analysis (EDA)** on a retail sales dataset containing **1,000 transactions** across three product categories — **Beauty**, **Clothing**, and **Electronics**. The goal is to uncover patterns, trends, and actionable insights that help the retail business make informed, data-driven decisions.

---

## 🗂️ Folder Structure

```
Task 1/
├── Retail_Sales_EDA.ipynb        ← Main Jupyter Notebook (fully executed)
├── retail_sales_dataset.csv      ← Raw dataset
├── retail_eda.py                 ← Standalone Python script version
├── README.md                     ← This file
└── screenshots/                  ← All output visualizations
    ├── 01_category_gender_distribution.png
    ├── 02_descriptive_statistics_histograms.png
    ├── 03_monthly_revenue_trends.png
    ├── 04_quarterly_dayofweek_patterns.png
    ├── 05_product_category_deepdive.png
    ├── 06_customer_demographics.png
    ├── 07_quantity_spending_patterns.png
    ├── 08_correlation_heatmap.png
    ├── 09_age_category_heatmap.png
    ├── 10_monthly_category_heatmap.png
    ├── 11_price_band_analysis.png
    └── 12_customer_spending_distribution.png
```

---

## 📋 Dataset Description

| Column | Description |
|--------|-------------|
| `Transaction ID` | Unique identifier for each transaction |
| `Date` | Date of purchase (2023) |
| `Customer ID` | Unique customer identifier |
| `Gender` | Customer gender (Male / Female) |
| `Age` | Customer age (18–64) |
| `Product Category` | Beauty / Clothing / Electronics |
| `Quantity` | Units purchased per transaction |
| `Price per Unit` | Unit price in Rs |
| `Total Amount` | Total transaction value (Quantity × Price) |

- **Rows:** 1,000 transactions  
- **Date Range:** January 2023 – January 2024  
- **Missing Values:** None  
- **Duplicates:** None  

---

## 🔍 Key Concepts Covered

### 1. Data Loading & Cleaning
- Loaded CSV using `pandas`
- Verified zero null values and zero duplicates
- Parsed `Date` column and engineered new features:
  - `Month`, `Month_Name`, `Quarter`, `Year`, `DayOfWeek`
  - `Age_Group` (binned: 18-25, 26-35, 36-45, 46-55, 56-65)

### 2. Descriptive Statistics
| Statistic | Age | Quantity | Price/Unit | Total Amount |
|-----------|-----|----------|-----------|--------------|
| Mean | 41.39 | 2.51 | 179.89 | 456.00 |
| Median | 41.00 | 3.00 | 50.00 | 225.00 |
| Mode | 64 | 4 | 25 / 50 | 100 |
| Std Dev | 13.68 | 1.12 | 189.68 | 559.99 |

### 3. Time Series Analysis
- Monthly revenue and transaction count trends
- Category-wise monthly revenue comparison
- Quarterly revenue share
- Revenue by day of week

### 4. Customer & Product Analysis
- Revenue, transactions, and average order value per **product category**
- Revenue breakdown by **gender × category**
- **Age group** revenue and transaction analysis
- Customer-level KPIs (total spend, frequency, avg order)

### 5. Visualizations
- **Bar Charts** — Category revenue, age group revenue, price-band analysis
- **Line Plots** — Monthly revenue trend, category time series
- **Heatmaps** — Correlation matrix, Age×Category, Month×Category
- **Pie/Donut Charts** — Gender split, quarterly share
- **Box Plots** — Order value distribution by category
- **Scatter Plots** — Quantity vs Total Amount with regression trend

---

## 📸 Output Screenshots

### Distribution & Descriptive Stats
![Category & Gender Distribution](screenshots/01_category_gender_distribution.png)
![Descriptive Statistics Histograms](screenshots/02_descriptive_statistics_histograms.png)

### Time Series Analysis
![Monthly Revenue Trends](screenshots/03_monthly_revenue_trends.png)
![Quarterly & Day-of-Week Patterns](screenshots/04_quarterly_dayofweek_patterns.png)

### Product & Customer Analysis
![Product Category Deep-Dive](screenshots/05_product_category_deepdive.png)
![Customer Demographics](screenshots/06_customer_demographics.png)
![Quantity & Spending Patterns](screenshots/07_quantity_spending_patterns.png)

### Heatmaps
![Correlation Heatmap](screenshots/08_correlation_heatmap.png)
![Age × Category Heatmap](screenshots/09_age_category_heatmap.png)
![Monthly × Category Heatmap](screenshots/10_monthly_category_heatmap.png)

### Additional Insights
![Price Band Analysis](screenshots/11_price_band_analysis.png)
![Customer Spending Distribution](screenshots/12_customer_spending_distribution.png)

---

## 💡 Key Findings & Insights

| # | Insight |
|---|---------|
| 1 | **Electronics** generates the highest revenue despite a moderate transaction count — indicating high average order values |
| 2 | **May** is the peak revenue month; inventory and campaigns should be aligned accordingly |
| 3 | **36-45 age group** is the highest-spending customer segment |
| 4 | **Female customers** contribute slightly more revenue than male customers |
| 5 | Price band **Rs 301-500** drives the most revenue |
| 6 | Most customers make **only 1 transaction** — low retention rate; loyalty programs needed |
| 7 | **Quantity** and **Total Amount** show a positive correlation (R² ≈ 0.51) |
| 8 | **Q4** (Oct–Dec) is the strongest quarter for sales |

---

## ✅ Actionable Recommendations

| # | Area | Recommendation |
|---|------|----------------|
| 1 | Peak Season | Boost inventory 30-40% and launch loyalty rewards before May |
| 2 | Slow Months | Flash sales and bundle deals in the weakest months |
| 3 | Top Category | Expand Electronics product range; cross-sell with Beauty/Clothing |
| 4 | Age Targeting | Personalised recommendations for the 36-45 age group |
| 5 | Gender Marketing | A/B test gender-specific landing pages and ad creatives |
| 6 | Pricing | Introduce more SKUs in Rs 301-500 range; offer EMI on high-ticket items |
| 7 | Retention | Loyalty card + re-engagement email 30 days after last purchase |
| 8 | Upsell | "Buy 3 Get 1 Free" promotions to raise average quantity |
| 9 | Inventory | Align restocking cycles with quarterly demand patterns |
| 10 | Data | Add geographic and CLV data for deeper future analysis |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.14** | Core programming language |
| **Pandas** | Data loading, cleaning, aggregation |
| **NumPy** | Numerical computations |
| **Matplotlib** | Base visualizations |
| **Seaborn** | Heatmaps and statistical plots |
| **SciPy** | Linear regression (Trend line) |
| **Jupyter Notebook** | Interactive analysis environment |

---

## 🚀 How to Run

### Option 1 — Jupyter Notebook (Recommended)
```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scipy jupyter

# Launch notebook
jupyter notebook Retail_Sales_EDA.ipynb
```

### Option 2 — Python Script
```bash
pip install pandas numpy matplotlib seaborn scipy
python retail_eda.py
```

---

## 👤 Author

**Anuj Parmar**  
*Oasis Infobyte Data Analytics Intern*  
Track: Data Analytics | Level 1 | Task 2 — EDA Retail Sales  

---

## 📄 License

This project is for educational and internship purposes under the Oasis Infobyte program.
