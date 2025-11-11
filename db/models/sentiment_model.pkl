import pandas as pd
import numpy as np
import re
import pickle
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')


class SentimentAnalyzer:
    """
    End-to-end sentiment analysis pipeline with text preprocessing,
    feature extraction, and multiple model training capabilities.
    """
    
    def __init__(self):
        self.vectorizer = None
        self.model = None
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.model_path = 'models/'
        
        # Create models directory if it doesn't exist
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)
        
        # Load model if exists
        self.load_model()
    
    def preprocess_text(self, text):
        """
        Comprehensive text preprocessing pipeline
        """
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove special characters and digits, keep only letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [
            self.lemmatizer.lemmatize(word) 
            for word in tokens 
            if word not in self.stop_words and len(word) > 2
        ]
        
        return ' '.join(tokens)
    
    def label_sentiment(self, review):
        """
        Rule-based sentiment labeling for training data
        """
        review_lower = str(review).lower()
        
        # Positive indicators
        positive_keywords = [
            'love', 'excellent', 'amazing', 'great', 'wonderful', 'fantastic',
            'highly recommend', 'best', 'perfect', 'satisfied', 'good', 'happy',
            'awesome', 'impressed', 'quality', 'value for money'
        ]
        
        # Negative indicators
        negative_keywords = [
            'worst', 'terrible', 'broke', 'disappointed', 'poor', 'bad',
            'horrible', 'awful', 'not worth', 'waste', 'damage', 'defect',
            'return', 'refund', 'issue', 'problem'
        ]
        
        # Neutral indicators
        neutral_keywords = [
            'average', 'okay', 'decent', 'could be better', 'acceptable'
        ]
        
        pos_score = sum(1 for keyword in positive_keywords if keyword in review_lower)
        neg_score = sum(1 for keyword in negative_keywords if keyword in review_lower)
        neu_score = sum(1 for keyword in neutral_keywords if keyword in review_lower)
        
        if pos_score > neg_score and pos_score > neu_score:
            return 'Positive'
        elif neg_score > pos_score and neg_score > neu_score:
            return 'Negative'
        else:
            return 'Neutral'
    
    def prepare_data(self, df, text_column='Review'):
        """
        Prepare dataset for training
        """
        # Create labels
        df['Sentiment'] = df[text_column].apply(self.label_sentiment)
        
        # Preprocess text
        df['Processed_Review'] = df[text_column].apply(self.preprocess_text)
        
        # Remove empty processed reviews
        df = df[df['Processed_Review'].str.len() > 0]
        
        return df
    
    def train_models(self, df, test_size=0.2, random_state=42):
        """
        Train multiple models and select the best one
        """
        # Prepare data
        X = df['Processed_Review']
        y = df['Sentiment']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Vectorization using TF-IDF
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        # Models to train
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=random_state),
            'Naive Bayes': MultinomialNB(),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
            'SVM': SVC(kernel='linear', probability=True, random_state=random_state)
        }
        
        results = {}
        
        print("Training models...")
        print("=" * 60)
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train
            model.fit(X_train_vec, y_train)
            
            # Predict
            y_pred = model.predict(X_test_vec)
            
            # Evaluate
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'report': report
            }
            
            print(f"{name} Accuracy: {accuracy:.4f}")
            print(classification_report(y_test, y_pred))
        
        # Select best model
        best_model_name = max(results, key=lambda x: results[x]['accuracy'])
        self.model = results[best_model_name]['model']
        
        print("=" * 60)
        print(f"\nBest Model: {best_model_name}")
        print(f"Accuracy: {results[best_model_name]['accuracy']:.4f}")
        
        # Save model
        self.save_model()
        
        return results, X_test, y_test, X_test_vec
    
    def hyperparameter_tuning(self, X_train_vec, y_train):
        """
        Perform hyperparameter tuning for best model
        """
        param_grid = {
            'C': [0.1, 1, 10],
            'max_iter': [1000, 2000],
            'solver': ['liblinear', 'saga']
        }
        
        grid_search = GridSearchCV(
            LogisticRegression(random_state=42),
            param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train_vec, y_train)
        
        print(f"\nBest parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        self.model = grid_search.best_estimator_
        self.save_model()
        
        return grid_search
    
    def predict_sentiment(self, text):
        """
        Predict sentiment for a single text
        """
        if self.model is None or self.vectorizer is None:
            return "Model not trained"
        
        # Preprocess
        processed = self.preprocess_text(text)
        
        # Vectorize
        vectorized = self.vectorizer.transform([processed])
        
        # Predict
        prediction = self.model.predict(vectorized)[0]
        
        return prediction
    
    def predict_batch(self, texts):
        """
        Predict sentiment for multiple texts
        """
        if self.model is None or self.vectorizer is None:
            return ["Model not trained"] * len(texts)
        
        # Preprocess
        processed = [self.preprocess_text(text) for text in texts]
        
        # Vectorize
        vectorized = self.vectorizer.transform(processed)
        
        # Predict
        predictions = self.model.predict(vectorized)
        
        return predictions
    
    def get_confidence(self, text):
        """
        Get prediction confidence score
        """
        if self.model is None or self.vectorizer is None:
            return 0.0
        
        # Preprocess
        processed = self.preprocess_text(text)
        
        # Vectorize
        vectorized = self.vectorizer.transform([processed])
        
        # Get probability
        proba = self.model.predict_proba(vectorized)[0]
        
        return max(proba)
    
    def save_model(self):
        """
        Save trained model and vectorizer
        """
        if self.model is not None and self.vectorizer is not None:
            with open(f'{self.model_path}sentiment_model.pkl', 'wb') as f:
                pickle.dump(self.model, f)
            
            with open(f'{self.model_path}vectorizer.pkl', 'wb') as f:
                pickle.dump(self.vectorizer, f)
            
            print(f"\nModel saved to {self.model_path}")
    
    def load_model(self):
        """
        Load saved model and vectorizer
        """
        try:
            with open(f'{self.model_path}sentiment_model.pkl', 'rb') as f:
                self.model = pickle.load(f)
            
            with open(f'{self.model_path}vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            print("Model loaded successfully!")
        except FileNotFoundError:
            print("No saved model found. Train a new model.")
    
    def get_feature_importance(self, top_n=20):
        """
        Get most important features for each sentiment class
        """
        if self.model is None or self.vectorizer is None:
            return None
        
        feature_names = self.vectorizer.get_feature_names_out()
        
        # For Logistic Regression
        if hasattr(self.model, 'coef_'):
            importance = {}
            classes = self.model.classes_
            
            for idx, class_name in enumerate(classes):
                coef = self.model.coef_[idx]
                top_indices = np.argsort(coef)[-top_n:][::-1]
                top_features = [(feature_names[i], coef[i]) for i in top_indices]
                importance[class_name] = top_features
            
            return importance
        
        return None


# Example usage
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = SentimentAnalyzer()
    
    # Load data
    df = pd.read_csv('data/customer_reviews.csv')
    
    # Prepare data
    df = analyzer.prepare_data(df)
    
    # Train models
    results, X_test, y_test, X_test_vec = analyzer.train_models(df)
    
    # Test predictions
    test_texts = [
        "This product is amazing! I love it!",
        "Terrible quality. Waste of money.",
        "It's okay, nothing special."
    ]
    
    for text in test_texts:
        sentiment = analyzer.predict_sentiment(text)
        confidence = analyzer.get_confidence(text)
        print(f"\nText: {text}")
        print(f"Sentiment: {sentiment}")
        print(f"Confidence: {confidence:.2%}")