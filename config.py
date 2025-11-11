"""
Configuration settings for Sentiment Analysis Pipeline
Centralized configuration management
"""

import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
load_dotenv()

# Base directory
BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Base configuration"""
    
    # Application Settings
    APP_NAME = "Sentiment Analysis Pipeline"
    APP_VERSION = "1.0.0"
    APP_HOST = os.getenv('APP_HOST', 'localhost')
    APP_PORT = int(os.getenv('APP_PORT', 8501))
    DEBUG = os.getenv('DEBUG', 'True').lower() == 'true'
    
    # Paths
    DATA_DIR = BASE_DIR / 'data'
    MODELS_DIR = BASE_DIR / 'models'
    LOGS_DIR = BASE_DIR / 'logs'
    ASSETS_DIR = BASE_DIR / 'assets'
    
    # Ensure directories exist
    for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, ASSETS_DIR]:
        directory.mkdir(exist_ok=True)
    
    # File paths
    DATASET_PATH = DATA_DIR / 'customer_reviews.csv'
    PROCESSED_DATA_PATH = DATA_DIR / 'processed_reviews.csv'
    MODEL_PATH = MODELS_DIR / 'sentiment_model.pkl'
    VECTORIZER_PATH = MODELS_DIR / 'vectorizer.pkl'
    
    # MongoDB Settings
    MONGODB_URI = os.getenv('MONGODB_URI', 'mongodb://localhost:27017/')
    DB_NAME = os.getenv('DB_NAME', 'sentiment_analysis_db')
    COLLECTION_NAME = os.getenv('COLLECTION_NAME', 'reviews')
    ANALYTICS_COLLECTION = 'analytics'
    
    # Model Parameters
    MAX_FEATURES = int(os.getenv('MAX_FEATURES', 5000))
    NGRAM_RANGE = (1, 2)
    MIN_DF = 2
    MAX_DF = 0.8
    
    # Training Parameters
    TEST_SIZE = float(os.getenv('TEST_SIZE', 0.2))
    RANDOM_STATE = int(os.getenv('RANDOM_STATE', 42))
    
    # Sentiment Labels
    POSITIVE_LABEL = 'Positive'
    NEGATIVE_LABEL = 'Negative'
    NEUTRAL_LABEL = 'Neutral'
    SENTIMENT_LABELS = [POSITIVE_LABEL, NEGATIVE_LABEL, NEUTRAL_LABEL]
    
    # Color scheme for visualizations
    COLORS = {
        'Positive': '#00CC96',  # Green
        'Negative': '#EF553B',  # Red
        'Neutral': '#636EFA'    # Blue
    }
    
    # Text Preprocessing
    STOPWORDS_LANG = 'english'
    MIN_WORD_LENGTH = 2
    
    # Positive keywords for labeling
    POSITIVE_KEYWORDS = [
        'love', 'excellent', 'amazing', 'great', 'wonderful', 'fantastic',
        'highly recommend', 'best', 'perfect', 'satisfied', 'good', 'happy',
        'awesome', 'impressed', 'quality', 'value for money', 'brilliant',
        'outstanding', 'superb', 'incredible', 'magnificent'
    ]
    
    # Negative keywords for labeling
    NEGATIVE_KEYWORDS = [
        'worst', 'terrible', 'broke', 'disappointed', 'poor', 'bad',
        'horrible', 'awful', 'not worth', 'waste', 'damage', 'defect',
        'return', 'refund', 'issue', 'problem', 'useless', 'pathetic',
        'disgusting', 'never again', 'money back'
    ]
    
    # Neutral keywords for labeling
    NEUTRAL_KEYWORDS = [
        'average', 'okay', 'decent', 'could be better', 'acceptable',
        'mediocre', 'fine', 'alright', 'fair'
    ]
    
    # Model Training Settings
    MODELS_TO_TRAIN = {
        'Logistic Regression': {
            'max_iter': 1000,
            'random_state': RANDOM_STATE
        },
        'Naive Bayes': {},
        'Random Forest': {
            'n_estimators': 100,
            'random_state': RANDOM_STATE
        },
        'SVM': {
            'kernel': 'linear',
            'probability': True,
            'random_state': RANDOM_STATE
        }
    }
    
    # Hyperparameter tuning grid
    PARAM_GRID = {
        'C': [0.1, 1, 10],
        'max_iter': [1000, 2000],
        'solver': ['liblinear', 'saga']
    }
    
    # Cross-validation settings
    CV_FOLDS = 5
    
    # Performance thresholds
    MIN_ACCURACY = 0.80
    MIN_CONFIDENCE = 0.60
    
    # Visualization settings
    FIGURE_SIZE = (12, 6)
    DPI = 300
    TOP_FEATURES = 15
    
    # Streamlit settings
    PAGE_TITLE = "Sentiment Analysis Pipeline"
    PAGE_ICON = "📊"
    LAYOUT = "wide"
    INITIAL_SIDEBAR_STATE = "expanded"
    
    # Pagination
    RESULTS_PER_PAGE = 100
    MAX_BULK_UPLOAD = 10000
    
    # API Settings (if implementing)
    API_PREFIX = "/api/v1"
    API_KEY_LENGTH = 32
    
    # Logging
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
    LOG_FILE = LOGS_DIR / 'app.log'
    LOG_LEVEL = 'INFO' if not DEBUG else 'DEBUG'
    
    # Cache settings
    CACHE_TTL = 3600  # 1 hour
    
    # Export settings
    EXPORT_FORMAT = 'csv'
    EXPORT_ENCODING = 'utf-8'


class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    LOG_LEVEL = 'DEBUG'


class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    LOG_LEVEL = 'INFO'
    
    # Use environment variables for sensitive data
    MONGODB_URI = os.getenv('MONGODB_URI')
    
    # Stricter settings
    MIN_ACCURACY = 0.85
    MIN_CONFIDENCE = 0.70


class TestingConfig(Config):
    """Testing configuration"""
    TESTING = True
    DB_NAME = 'sentiment_analysis_test_db'
    
    # Use smaller datasets for testing
    MAX_FEATURES = 1000
    TEST_SIZE = 0.3


# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}


def get_config(env=None):
    """
    Get configuration based on environment
    
    Args:
        env: Environment name ('development', 'production', 'testing')
    
    Returns:
        Configuration class
    """
    if env is None:
        env = os.getenv('APP_ENV', 'development')
    
    return config.get(env, config['default'])


# Utility functions
def get_model_params(model_name):
    """Get parameters for a specific model"""
    return Config.MODELS_TO_TRAIN.get(model_name, {})


def get_sentiment_color(sentiment):
    """Get color for a sentiment label"""
    return Config.COLORS.get(sentiment, '#CCCCCC')


def validate_config():
    """Validate configuration settings"""
    errors = []
    
    # Check if required directories exist
    if not Config.DATA_DIR.exists():
        errors.append(f"Data directory not found: {Config.DATA_DIR}")
    
    # Check if dataset exists
    if not Config.DATASET_PATH.exists():
        errors.append(f"Dataset not found: {Config.DATASET_PATH}")
    
    # Validate parameters
    if Config.TEST_SIZE <= 0 or Config.TEST_SIZE >= 1:
        errors.append(f"Invalid TEST_SIZE: {Config.TEST_SIZE}")
    
    if Config.MAX_FEATURES <= 0:
        errors.append(f"Invalid MAX_FEATURES: {Config.MAX_FEATURES}")
    
    if errors:
        print("Configuration Errors:")
        for error in errors:
            print(f"  ❌ {error}")
        return False
    
    print("✅ Configuration validated successfully")
    return True


# Display configuration
def display_config():
    """Display current configuration"""
    print("\n" + "=" * 70)
    print("SENTIMENT ANALYSIS PIPELINE - CONFIGURATION")
    print("=" * 70)
    print(f"\nApplication: {Config.APP_NAME} v{Config.APP_VERSION}")
    print(f"Environment: {os.getenv('APP_ENV', 'development')}")
    print(f"Debug Mode: {Config.DEBUG}")
    print(f"\nPaths:")
    print(f"  Data Directory: {Config.DATA_DIR}")
    print(f"  Models Directory: {Config.MODELS_DIR}")
    print(f"  Dataset: {Config.DATASET_PATH}")
    print(f"\nMongoDB:")
    print(f"  URI: {Config.MONGODB_URI}")
    print(f"  Database: {Config.DB_NAME}")
    print(f"\nModel Parameters:")
    print(f"  Max Features: {Config.MAX_FEATURES}")
    print(f"  Test Size: {Config.TEST_SIZE}")
    print(f"  Random State: {Config.RANDOM_STATE}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    # Display and validate configuration
    display_config()
    validate_config()