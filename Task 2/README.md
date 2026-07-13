# Customer Segmentation Analysis
### OIBSIP | Data Analytics - Task 2

## Project Overview
This project performs customer segmentation analysis for an e-commerce company using K-Means clustering. By analysing customer behaviour and purchase patterns, we group customers into distinct segments to inform targeted marketing strategies.

## Dataset
- **Source**: Marketing Analytics dataset (Kaggle - Customer Personality Analysis)
- **Records**: 2,205 customers
- **Features**: 39 columns covering demographics, spend, channel usage, and campaign history
- **File**: marketing_campaign.csv (tab-separated, download from Kaggle)

## Key Concepts Addressed
1. Data Collection - Marketing analytics dataset with purchase history and behavioural data
2. Data Cleaning - Handled missing Income values, date parsing, outlier removal, and categorical encoding
3. Descriptive Statistics - Computed avg purchase value, spend by category, campaign acceptance rates
4. Customer Segmentation - K-Means clustering with optimal-k selection via Elbow + Silhouette + Davies-Bouldin
5. Visualization - Demographics dashboard, correlation heatmap, PCA 2D, t-SNE, 3D interactive Plotly, radar charts
6. Insights - Profiled 4 segments with tailored marketing recommendations and 5-year CLV estimates

## Customer Segments Identified

| Cluster | Segment Name       | Characteristics                                      |
|---------|--------------------|------------------------------------------------------|
| 0       | Budget Shoppers    | Low income/spend, deal-focused, high children count  |
| 1       | Mainstream Buyers  | Average income, balanced channel usage               |
| 2       | Active Spenders    | Higher income, regular purchases, good campaign resp |
| 3       | Premium Customers  | Highest income and spend, loyal, high engagement     |

## Tech Stack
- Python 3 | Jupyter Notebook
- pandas, numpy, scipy
- scikit-learn (KMeans, PCA, TSNE, StandardScaler, silhouette_score)
- matplotlib, seaborn, plotly

## How to Run
1. pip install pandas numpy scikit-learn matplotlib seaborn plotly
2. Download marketing_campaign.csv from Kaggle (Customer Personality Analysis dataset)
3. Place the CSV in the same folder as this notebook
4. Open and run Customer_Segmentation_Analysis_OIBSIP.ipynb in Jupyter

## Files Generated
- customer_segments_output.csv  - Segmented customer data
- demographics_overview.png     - Demographics dashboard
- spending_patterns.png         - Spend by category
- purchase_channels.png         - Channel analysis
- correlation_heatmap.png       - Feature correlations
- campaign_analysis.png         - Campaign performance
- optimal_k_selection.png       - Elbow/Silhouette/DB plots
- silhouette_plot.png           - Silhouette plot for k=4
- cluster_profiles.png          - Multi-feature comparison
- pca_clusters.png              - PCA 2D projection
- tsne_clusters.png             - t-SNE visualisation
- radar_chart.png               - Radar chart (all clusters)
- clv_by_cluster.png            - 5-year CLV estimate
- 3d_cluster_visualization.html - Interactive 3D Plotly chart

## Author
[Anuj Parmar] | OIBSIP Data Analytics Intern | June 2026

Hashtags: #oasisinfobyte #datascience #python #machinelearning #clustering #internship

