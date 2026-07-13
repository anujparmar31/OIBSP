# 📊 Sentiment Analysis on Twitter Data

> **Oasis Infobyte Data Analytics Internship | Python — Task 4 — Sentiment Analysis**

---

## 👤 Intern Details
- **Name:** Anuj Parmar
- **Role:** OIBSIP Data Analytics Intern
- **Domain:** Data Analytics
- **Task Title:** Task 4 - Sentiment Analysis
- **Date:** July 2026

---

## 📌 Project Overview

Sentiment analysis is a subfield of Natural Language Processing (NLP) that aims to identify and extract subjective information from source materials. It is widely used to analyze customer feedback, monitor brand reputation, and track social media trends.

This project implements a complete **Sentiment Analysis pipeline** on a dataset of **162,969 tweets** to classify their sentiments as **Positive (1)**, **Neutral (0)**, or **Negative (-1)**. The project compares three different machine learning models suitable for efficient, large-scale text classification on CPU: **Multinomial Naive Bayes**, **Logistic Regression**, and **Linear Support Vector Machine (SGD Classifier)**.

---

## 🗂️ Folder Structure

```
Task 4/
├── Sentiment_Analysis.ipynb     ← Main Jupyter Notebook (fully executed with outputs)
├── Twitter_Data.csv             ← Raw dataset (162,980 rows)
├── sentiment_analysis.py        ← Standalone Python script version
├── README.md                    ← This documentation file
└── screenshots/                 ← Output visualization plots
    ├── 01_class_distribution.png
    ├── 02_tweet_length_distribution.png
    ├── 03_wordcloud_positive.png
    ├── 04_wordcloud_neutral.png
    ├── 05_wordcloud_negative.png
    ├── 06_model_performance_comparison.png
    └── 07_confusion_matrices.png
```

> **Target GitHub Repository Path (Strict Format):**  
> `OIBSIP/DataAnalytics-Task4-SentimentAnalysis/`

---

## 📋 Dataset Description

The dataset `Twitter_Data.csv` contains **162,980 records** with two key columns:
- **`clean_text`**: The text content of the tweet (raw text).
- **`category`**: The target class label, representing the sentiment:
  - `1`: Positive sentiment
  - `0`: Neutral sentiment
  - `-1`: Negative sentiment

---

## 🛠️ Key NLP & Machine Learning Steps Implemented

### 1. Data Cleaning
- Loaded the CSV using `pandas` and dropped rows containing null values. Only 11 records were missing content or labels out of 162,980, ensuring no significant loss of information.
- Cast target labels (`category`) to integer data type for modeling.

### 2. Natural Language Processing (NLP) Preprocessing
To clean the raw text and extract high-quality features, a custom NLP preprocessing function was applied:
- **Lowercasing**: Converted all text to lowercase to ensure consistency.
- **Noise Removal**: Eliminated URLs, emails, and user mentions (`@username`) using regular expressions.
- **Punctuation & Number Removal**: Retained only alphabetic characters.
- **Stop-words Filtering**: Removed standard English stop-words using NLTK (negation words like *not, no, never, but* were kept since they alter sentiment meaning).
- **WordNet Lemmatization**: Reduced words to their base dictionary forms (e.g., *running* or *ran* to *run*).

### 3. Feature Engineering
- **Train-Test Split**: Partitioned the preprocessed data into **80% training data** (130,316 samples) and **20% testing data** (32,579 samples), utilizing **stratified sampling** to maintain identical class ratios in both sets.
- **TF-IDF Vectorization**: Converted the text tokens into a numerical representation using **Term Frequency-Inverse Document Frequency (TF-IDF)**. Extracted unigrams and bigrams (`ngram_range=(1,2)`) and limited the vocabulary to the top **10,000 features** to filter out noise and improve efficiency.

### 4. Model Training & Comparison
Three classifiers were trained on the TF-IDF feature matrices:
- **Multinomial Naive Bayes**: A popular probabilistic classifier used as a fast baseline.
- **Logistic Regression**: A linear model with L2 regularization that works exceptionally well for high-dimensional sparse text representations.
- **Linear Support Vector Machine (SGD Classifier)**: A support vector machine trained using Stochastic Gradient Descent, optimizing a hinge loss function.

---

## 📸 Output Screenshots

### 1. Class Distribution
The dataset exhibits some class imbalance, with Positive sentiments representing the largest segment, followed by Neutral and Negative.
![Class Distribution](screenshots/01_class_distribution.png)

### 2. Tweet Length & Word Count Distributions
Analysis shows that Neutral tweets tend to be shorter in terms of characters and word counts compared to Positive and Negative tweets, which typically contain more descriptive language.
![Tweet Length Distribution](screenshots/02_tweet_length_distribution.png)

### 3. Word Clouds by Sentiment Class
Visualizing the most frequent terms per class reveals distinct vocabulary patterns corresponding to the sentiment.
- **Positive Sentiment Words**: *good, love, thank, great, support, best, work*
- **Neutral Sentiment Words**: *modi, say, people, india, vote, election*
- **Negative Sentiment Words**: *not, no, bad, hate, stop, wrong, problem, fail*

| Positive | Neutral | Negative |
|---|---|---|
| ![Positive Cloud](screenshots/03_wordcloud_positive.png) | ![Neutral Cloud](screenshots/04_wordcloud_neutral.png) | ![Negative Cloud](screenshots/05_wordcloud_negative.png) |

### 4. Model Performance Comparison
Logistic Regression outperforms Naive Bayes and Linear SVM across all metrics, achieving an Accuracy of **88.19%** and a Weighted F1-Score of **88.07%**.
![Model Performance Comparison](screenshots/06_model_performance_comparison.png)

### 5. Confusion Matrices
The confusion matrices show that all models classify Positive and Neutral sentiments with high accuracy, whereas Negative sentiment exhibits slightly lower recall due to class imbalance.
![Confusion Matrices](screenshots/07_confusion_matrices.png)

---

## 📊 Performance Summary Table

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score | Training Time |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Multinomial Naive Bayes** | 74.25% | 76.00% | 74.25% | 73.59% | **0.10s** |
| **Linear SVM (SGD Classifier)** | 82.90% | 84.00% | 82.90% | 82.47% | 1.00s |
| **Logistic Regression** (Best) | **88.19%** | **88.00%** | **88.19%** | **88.07%** | 5.94s |

---

## 💡 Key Findings & Insights
1. **Logistic Regression** is the best choice for text sentiment classification on this dataset, striking an exceptional balance between accuracy (**88.19%**) and speed (**5.94s** training time on CPU).
2. **Neutral tweets** are generally shorter and focus on facts or entity mentions (e.g., politicians, dates, organizations), whereas **emotional tweets** (positive/negative) tend to contain more adjectives and have longer word counts.
3. Class imbalance exists (44.3% Positive vs 21.8% Negative), which explains why the model recalls Negative sentiments slightly less effectively. Re-sampling or cost-sensitive learning could improve this in future iterations.

---

## 🛠️ Tech Stack

| Tool / Library | Purpose |
|---|---|
| **Python 3** | Core programming language |
| **Pandas & NumPy** | Data loading, cleaning, and matrix manipulations |
| **NLTK** | Tokenization, stop-word removal, and WordNet Lemmatization |
| **Scikit-Learn** | TF-IDF vectorization, dataset splitting, training models, and performance metrics |
| **Matplotlib & Seaborn** | Statistical plotting and data distributions |
| **WordCloud** | Creating sentiment word clouds |
| **Jupyter Notebook** | Interactive model execution and presentation |

---

## 🚀 How to Run

### Install Dependencies
Ensure you have all the required Python packages installed:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn wordcloud nltk jupyter
```

### Option 1 — Jupyter Notebook (Recommended)
Open the Jupyter notebook and run the cells sequentially to visualize plots inline:
```bash
jupyter notebook Sentiment_Analysis.ipynb
```

### Option 2 — Standalone Python Script
Execute the Python script in the terminal. It will preprocess the data, train the models, save all screenshots to the `screenshots/` directory, and print the results/classification reports to the console:
```bash
python sentiment_analysis.py
```
