# -*- coding: utf-8 -*-
"""
Sentiment Analysis Model - Twitter Dataset
Author: Anuj Parmar
Role: Oasis Infobyte Data Analytics Intern
Track: Data Analytics | Task 4 — Sentiment Analysis
Date: July 2026
"""

import os
import re
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Machine Learning imports
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)

# Set styling for plots
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.titlesize': 18
})

def main():
    start_time = time.time()
    
    # -------------------------------------------------------------
    # 0. Setup and Directory Configuration
    # -------------------------------------------------------------
    print("=" * 70)
    print("   Oasis Infobyte Data Analytics Internship | Task 4 — Sentiment Analysis")
    print("   Author: Anuj Parmar")
    print("=" * 70)
    
    # Define directories
    base_dir = r"c:\Users\ThunderGod\Desktop\Oasis\Task 4"
    csv_path = os.path.join(base_dir, "Twitter_Data.csv")
    screenshots_dir = os.path.join(base_dir, "screenshots")
    
    if not os.path.exists(screenshots_dir):
        os.makedirs(screenshots_dir)
        print(f"Created screenshots directory: {screenshots_dir}")
        
    # -------------------------------------------------------------
    # 1. Data Loading & Cleaning
    # -------------------------------------------------------------
    print("\n[Step 1] Loading and cleaning dataset...")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")
        
    df = pd.read_csv(csv_path)
    print(f"Original dataset shape: {df.shape}")
    
    # Drop rows with null values
    initial_rows = len(df)
    df = df.dropna(subset=['clean_text', 'category'])
    df['category'] = df['category'].astype(int)
    print(f"Dropped {initial_rows - len(df)} null/invalid rows.")
    print(f"Cleaned dataset shape: {df.shape}")
    
    # Map category values to descriptive labels
    sentiment_map = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}
    df['sentiment_label'] = df['category'].map(sentiment_map)
    
    # Display class distribution
    class_counts = df['sentiment_label'].value_counts()
    print("\nClass distribution:")
    for label, count in class_counts.items():
        pct = (count / len(df)) * 100
        print(f" - {label:8}: {count:,} ({pct:.2f}%)")
        
    # -------------------------------------------------------------
    # 2. Text Preprocessing
    # -------------------------------------------------------------
    print("\n[Step 2] Performing text preprocessing (lemmatization and stop-word removal)...")
    
    # Initialize lemmatizer and stop words
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    # Keep negation words as they are crucial for sentiment analysis
    negation_words = {'not', 'no', 'never', 'neither', 'nor', 'but'}
    stop_words = stop_words - negation_words
    
    def clean_text_fn(text):
        if not isinstance(text, str):
            return ""
        # Convert to lowercase
        text = text.lower()
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        # Remove emails
        text = re.sub(r'\S+@\S+', '', text)
        # Remove user mentions
        text = re.sub(r'@\w+', '', text)
        # Remove non-alphabetic characters (punctuation, numbers)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Tokenize, remove short words & stop-words, and lemmatize
        words = text.split()
        cleaned_words = [
            lemmatizer.lemmatize(w) for w in words 
            if w not in stop_words and len(w) > 2
        ]
        return " ".join(cleaned_words)
    
    # Apply cleaning
    t0 = time.time()
    df['processed_text'] = df['clean_text'].apply(clean_text_fn)
    print(f"Preprocessing completed in {time.time() - t0:.2f} seconds.")
    
    # Drop any rows that became empty strings after preprocessing
    df = df[df['processed_text'].str.strip() != '']
    print(f"Dataset shape after filtering empty processed tweets: {df.shape}")
    
    # -------------------------------------------------------------
    # 3. Exploratory Data Analysis & Visualizations
    # -------------------------------------------------------------
    print("\n[Step 3] Generating and saving exploratory data visualizations...")
    
    # Visual 1: Class Distribution
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Bar plot
    palette = {'Positive': '#2ecc71', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'}
    sns.countplot(
        data=df, x='sentiment_label', order=['Negative', 'Neutral', 'Positive'], 
        palette=palette, ax=axes[0], hue='sentiment_label', legend=False
    )
    axes[0].set_title("Number of Tweets per Sentiment Class", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Sentiment")
    axes[0].set_ylabel("Count")
    for p in axes[0].patches:
        axes[0].annotate(f'{int(p.get_height()):,}', (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=10)
        
    # Pie chart
    class_ratios = df['sentiment_label'].value_counts(normalize=True).loc[['Negative', 'Neutral', 'Positive']]
    axes[1].pie(
        class_ratios, labels=class_ratios.index, autopct='%1.1f%%', startangle=140,
        colors=['#e74c3c', '#95a5a6', '#2ecc71'], explode=(0.02, 0.02, 0.02),
        textprops={'fontsize': 12, 'weight': 'bold'}
    )
    axes[1].set_title("Proportional Distribution of Sentiment Classes", fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(screenshots_dir, "01_class_distribution.png"), dpi=150)
    plt.close()
    print(" - Saved: 01_class_distribution.png")
    
    # Visual 2: Tweet Length and Word Count Distributions
    df['char_length'] = df['clean_text'].apply(len)
    df['word_count'] = df['clean_text'].apply(lambda x: len(str(x).split()))
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    sns.kdeplot(
        data=df, x='char_length', hue='sentiment_label', common_norm=False, fill=True,
        palette=palette, alpha=0.3, ax=axes[0], clip=(0, 250)
    )
    axes[0].set_title("Tweet Length (Character Count) Distribution", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Character Count")
    axes[0].set_ylabel("Density")
    
    sns.kdeplot(
        data=df, x='word_count', hue='sentiment_label', common_norm=False, fill=True,
        palette=palette, alpha=0.3, ax=axes[1], clip=(0, 50)
    )
    axes[1].set_title("Word Count Distribution by Sentiment Class", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("Word Count")
    axes[1].set_ylabel("Density")
    
    plt.tight_layout()
    plt.savefig(os.path.join(screenshots_dir, "02_tweet_length_distribution.png"), dpi=150)
    plt.close()
    print(" - Saved: 02_tweet_length_distribution.png")
    
    # Visuals 3, 4, 5: Word Clouds
    for sentiment, name in [(-1, 'Negative'), (0, 'Neutral'), (1, 'Positive')]:
        sub_df = df[df['category'] == sentiment]
        text_corpus = " ".join(sub_df['processed_text'].sample(n=min(15000, len(sub_df)), random_state=42))
        
        # Color palettes for word clouds
        if name == 'Positive':
            colormap = 'Greens'
            bg_color = 'white'
        elif name == 'Negative':
            colormap = 'Reds'
            bg_color = 'white'
        else:
            colormap = 'Purples'
            bg_color = 'white'
            
        wc = WordCloud(
            width=800, height=400, background_color=bg_color, colormap=colormap,
            max_words=100, random_state=42, contour_width=1, contour_color='steelblue'
        ).generate(text_corpus)
        
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis("off")
        plt.title(f"Most Frequent Words in {name} Sentiment Tweets", fontsize=16, fontweight='bold', pad=15)
        plt.tight_layout(pad=0)
        filename = f"03_wordcloud_{name.lower()}.png" if name == 'Positive' else (f"04_wordcloud_{name.lower()}.png" if name == 'Neutral' else f"05_wordcloud_{name.lower()}.png")
        plt.savefig(os.path.join(screenshots_dir, filename), dpi=150)
        plt.close()
        print(f" - Saved: {filename}")
        
    # -------------------------------------------------------------
    # 4. Feature Engineering (TF-IDF) & Train-Test Split
    # -------------------------------------------------------------
    print("\n[Step 4] Splitting dataset and vectorizing text using TF-IDF...")
    
    # Train-test split
    X = df['processed_text']
    y = df['category']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]:,}")
    print(f"Test size : {X_test.shape[0]:,}")
    
    # TF-IDF Vectorizer
    print("Fitting TF-IDF Vectorizer (max_features=10,000, unigram & bigram)...")
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    print(f"TF-IDF matrix shape: {X_train_tfidf.shape}")
    
    # -------------------------------------------------------------
    # 5. Model Training & Evaluation
    # -------------------------------------------------------------
    print("\n[Step 5] Training and evaluating Sentiment Classification Models...")
    
    models = {
        'Multinomial Naive Bayes': MultinomialNB(alpha=0.1),
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42, n_jobs=-1),
        'Linear SVM (SGD)': SGDClassifier(loss='hinge', max_iter=1000, tol=1e-3, random_state=42, n_jobs=-1)
    }
    
    results = {}
    confusion_matrices = {}
    
    for name, model in models.items():
        print(f"\nTraining model: {name}...")
        t_start = time.time()
        model.fit(X_train_tfidf, y_train)
        train_dur = time.time() - t_start
        
        # Predictions
        y_pred = model.predict(X_test_tfidf)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        results[name] = {
            'accuracy': acc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'train_time': train_dur
        }
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)
        
        print(f"Training completed in {train_dur:.2f} seconds.")
        print(f"Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Negative', 'Neutral', 'Positive']))
        
    # Save Model Performance Comparison Visual
    print("\nGenerating model performance comparison plots...")
    metrics_df = pd.DataFrame(results).T.reset_index().rename(columns={'index': 'Model'})
    
    # Melt dataframe for easier plotting with seaborn
    metrics_melted = pd.melt(
        metrics_df, id_vars=['Model'], value_vars=['accuracy', 'f1_score'],
        var_name='Metric', value_name='Value'
    )
    metrics_melted['Metric'] = metrics_melted['Metric'].map({'accuracy': 'Accuracy', 'f1_score': 'Weighted F1-Score'})
    
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=metrics_melted, x='Model', y='Value', hue='Metric',
        palette=['#3498db', '#2ecc71']
    )
    plt.title("Model Evaluation Metrics Comparison", fontsize=16, fontweight='bold', pad=15)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.legend(loc='lower right')
    
    # Add values on top of bars
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.2%}', (p.get_x() + p.get_width() / 2., p.get_height()),
                     ha='center', va='center', xytext=(0, 6), textcoords='offset points', fontsize=11, weight='bold')
        
    plt.tight_layout()
    plt.savefig(os.path.join(screenshots_dir, "06_model_performance_comparison.png"), dpi=150)
    plt.close()
    print(" - Saved: 06_model_performance_comparison.png")
    
    # Save Confusion Matrices Heatmap
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    labels = ['Negative', 'Neutral', 'Positive']
    
    for i, (name, cm) in enumerate(confusion_matrices.items()):
        # Normalize confusion matrix
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=axes[i], cbar=False,
            xticklabels=labels, yticklabels=labels, annot_kws={"size": 13, "weight": "bold"}
        )
        
        # Add normalized percentages inside cells below the counts
        for row in range(3):
            for col in range(3):
                axes[i].text(col + 0.5, row + 0.75, f"({cm_norm[row, col]:.1%})",
                             ha='center', va='center', color='black', fontsize=10, style='italic')
                
        axes[i].set_title(f"{name}\nConfusion Matrix", fontsize=14, fontweight='bold')
        axes[i].set_xlabel("Predicted Label")
        axes[i].set_ylabel("True Label")
        
    plt.tight_layout()
    plt.savefig(os.path.join(screenshots_dir, "07_confusion_matrices.png"), dpi=150)
    plt.close()
    print(" - Saved: 07_confusion_matrices.png")
    
    # -------------------------------------------------------------
    # 6. Interactive Prediction Demo
    # -------------------------------------------------------------
    print("\n" + "=" * 50)
    print("                SENTIMENT PREDICTION DEMO")
    print("=" * 50)
    
    # Identify best model
    best_model_name = max(results, key=lambda k: results[k]['f1_score'])
    best_model = models[best_model_name]
    print(f"Selected best performing model: {best_model_name} (F1: {results[best_model_name]['f1_score']:.4f})")
    
    demo_tweets = [
        "This is an incredible product! Truly changed my life for the better, highly recommend it.",
        "It was okay. Nothing special, but got the job done.",
        "Absolutely horrible experience. The item arrived broken and customer support refused to help.",
        "Modi's new policy is being debated across parliament today.",
        "Super excited for the weekend trip! Can't wait!"
    ]
    
    print("\nTesting on sample sentences:")
    for tweet in demo_tweets:
        cleaned_tweet = clean_text_fn(tweet)
        vec_tweet = tfidf.transform([cleaned_tweet])
        pred_cat = best_model.predict(vec_tweet)[0]
        pred_label = sentiment_map[pred_cat]
        print(f"\nTweet    : \"{tweet}\"")
        print(f"Cleaned  : \"{cleaned_tweet}\"")
        print(f"Sentiment: {pred_label} ({pred_cat})")
        
    total_dur = time.time() - start_time
    print(f"\nPipeline successfully executed in {total_dur:.2f} seconds.")
    print("=" * 70)

if __name__ == "__main__":
    main()
