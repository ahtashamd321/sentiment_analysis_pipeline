"""
Script to train and evaluate sentiment analysis models
Run this before starting the application
"""

import pandas as pd
import numpy as np
from sentiment_model import SentimentAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

def plot_confusion_matrix(y_true, y_pred, classes):
    """
    Plot confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✅ Confusion matrix saved as 'confusion_matrix.png'")
    plt.close()

def plot_feature_importance(analyzer):
    """
    Plot top features for each sentiment class
    """
    importance = analyzer.get_feature_importance(top_n=15)
    
    if importance:
        fig, axes = plt.subplots(1, len(importance), figsize=(18, 6))
        
        for idx, (sentiment, features) in enumerate(importance.items()):
            words = [f[0] for f in features]
            scores = [f[1] for f in features]
            
            axes[idx].barh(words, scores)
            axes[idx].set_title(f'{sentiment} Features')
            axes[idx].set_xlabel('Importance Score')
            
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("✅ Feature importance saved as 'feature_importance.png'")
        plt.close()

def plot_sentiment_distribution(df):
    """
    Plot sentiment distribution
    """
    sentiment_counts = df['Sentiment'].value_counts()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot
    sentiment_counts.plot(kind='bar', ax=ax1, color=['green', 'red', 'blue'])
    ax1.set_title('Sentiment Distribution (Bar Chart)')
    ax1.set_xlabel('Sentiment')
    ax1.set_ylabel('Count')
    ax1.tick_params(axis='x', rotation=0)
    
    # Pie chart
    colors = ['green', 'red', 'blue']
    ax2.pie(sentiment_counts.values, labels=sentiment_counts.index, 
            autopct='%1.1f%%', startangle=90, colors=colors)
    ax2.set_title('Sentiment Distribution (Pie Chart)')
    
    plt.tight_layout()
    plt.savefig('sentiment_distribution.png', dpi=300, bbox_inches='tight')
    print("✅ Sentiment distribution saved as 'sentiment_distribution.png'")
    plt.close()

def plot_confidence_distribution(df):
    """
    Plot confidence score distribution
    """
    plt.figure(figsize=(12, 6))
    
    for sentiment in df['Sentiment'].unique():
        data = df[df['Sentiment'] == sentiment]['Confidence']
        plt.hist(data, alpha=0.5, label=sentiment, bins=30)
    
    plt.title('Confidence Score Distribution by Sentiment')
    plt.xlabel('Confidence Score')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    plt.savefig('confidence_distribution.png', dpi=300, bbox_inches='tight')
    print("✅ Confidence distribution saved as 'confidence_distribution.png'")
    plt.close()

def generate_report(df, results):
    """
    Generate comprehensive analysis report
    """
    report = []
    report.append("=" * 70)
    report.append("SENTIMENT ANALYSIS PIPELINE - TRAINING REPORT")
    report.append("=" * 70)
    report.append("")
    
    # Dataset info
    report.append("📊 DATASET INFORMATION")
    report.append("-" * 70)
    report.append(f"Total Reviews: {len(df)}")
    report.append(f"Positive Reviews: {len(df[df['Sentiment'] == 'Positive'])} ({len(df[df['Sentiment'] == 'Positive'])/len(df)*100:.1f}%)")
    report.append(f"Negative Reviews: {len(df[df['Sentiment'] == 'Negative'])} ({len(df[df['Sentiment'] == 'Negative'])/len(df)*100:.1f}%)")
    report.append(f"Neutral Reviews: {len(df[df['Sentiment'] == 'Neutral'])} ({len(df[df['Sentiment'] == 'Neutral'])/len(df)*100:.1f}%)")
    report.append("")
    
    # Model performance
    report.append("🎯 MODEL PERFORMANCE")
    report.append("-" * 70)
    for model_name, model_data in results.items():
        report.append(f"\n{model_name}:")
        report.append(f"  Accuracy: {model_data['accuracy']:.4f}")
        
        # Precision, Recall, F1 for each class
        for sentiment in ['Positive', 'Negative', 'Neutral']:
            if sentiment in model_data['report']:
                metrics = model_data['report'][sentiment]
                report.append(f"  {sentiment}:")
                report.append(f"    Precision: {metrics['precision']:.4f}")
                report.append(f"    Recall: {metrics['recall']:.4f}")
                report.append(f"    F1-Score: {metrics['f1-score']:.4f}")
    
    report.append("")
    report.append("=" * 70)
    
    # Save report
    with open('training_report.txt', 'w') as f:
        f.write('\n'.join(report))
    
    print("\n".join(report))
    print("\n✅ Full report saved as 'training_report.txt'")

def main():
    """
    Main training pipeline
    """
    print("\n" + "=" * 70)
    print("SENTIMENT ANALYSIS MODEL TRAINING")
    print("=" * 70 + "\n")
    
    # Step 1: Load data
    print("📁 Step 1: Loading dataset...")
    try:
        df = pd.read_csv('data/customer_reviews.csv')
        print(f"✅ Loaded {len(df)} reviews")
    except FileNotFoundError:
        print("❌ Error: customer_reviews.csv not found in data/ directory")
        return
    
    # Step 2: Initialize analyzer
    print("\n🔧 Step 2: Initializing analyzer...")
    analyzer = SentimentAnalyzer()
    print("✅ Analyzer initialized")
    
    # Step 3: Prepare data
    print("\n🔄 Step 3: Preprocessing data...")
    df = analyzer.prepare_data(df)
    print(f"✅ Processed {len(df)} reviews")
    
    # Step 4: Plot initial distribution
    print("\n📊 Step 4: Plotting sentiment distribution...")
    plot_sentiment_distribution(df)
    
    # Step 5: Train models
    print("\n🎓 Step 5: Training models...")
    print("-" * 70)
    results, X_test, y_test, X_test_vec = analyzer.train_models(df)
    
    # Step 6: Get predictions for best model
    print("\n📈 Step 6: Generating predictions...")
    y_pred = analyzer.model.predict(X_test_vec)
    
    # Step 7: Calculate confidence scores
    print("\n🔍 Step 7: Calculating confidence scores...")
    df['Confidence'] = df['Review'].apply(analyzer.get_confidence)
    
    # Step 8: Plot confusion matrix
    print("\n📊 Step 8: Plotting confusion matrix...")
    plot_confusion_matrix(y_test, y_pred, analyzer.model.classes_)
    
    # Step 9: Plot feature importance
    print("\n📊 Step 9: Plotting feature importance...")
    plot_feature_importance(analyzer)
    
    # Step 10: Plot confidence distribution
    print("\n📊 Step 10: Plotting confidence distribution...")
    plot_confidence_distribution(df)
    
    # Step 11: Generate report
    print("\n📝 Step 11: Generating comprehensive report...")
    generate_report(df, results)
    
    # Step 12: Save processed data
    print("\n💾 Step 12: Saving processed data...")
    df.to_csv('data/processed_reviews.csv', index=False)
    print("✅ Processed data saved to 'data/processed_reviews.csv'")
    
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  • models/sentiment_model.pkl")
    print("  • models/vectorizer.pkl")
    print("  • confusion_matrix.png")
    print("  • feature_importance.png")
    print("  • sentiment_distribution.png")
    print("  • confidence_distribution.png")
    print("  • training_report.txt")
    print("  • data/processed_reviews.csv")
    print("\n🚀 You can now run the Streamlit app: streamlit run app.py")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()