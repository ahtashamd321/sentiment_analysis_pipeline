# 🚀 Quick Start Guide

Get your Sentiment Analysis Pipeline up and running in 5 minutes!

## ⚡ Super Quick Setup (Automated)

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/sentiment-analysis-pipeline.git
cd sentiment-analysis-pipeline

# 2. Run the automated setup
python setup.py

# 3. Train the model
python train_model.py

# 4. Start the app
streamlit run app.py
```

Done! 🎉 Open http://localhost:8501 in your browser.

---

## 📋 Manual Setup (Step-by-Step)

### Step 1: System Requirements

Ensure you have:
- Python 3.8 or higher
- pip package manager
- (Optional) MongoDB installed

Check Python version:
```bash
python --version
```

### Step 2: Clone and Navigate

```bash
git clone https://github.com/yourusername/sentiment-analysis-pipeline.git
cd sentiment-analysis-pipeline
```

### Step 3: Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- pandas, numpy, scikit-learn (data processing & ML)
- nltk (NLP)
- streamlit (web app)
- pymongo (database)
- plotly (visualizations)

### Step 5: Download NLTK Data

Run Python and execute:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
```

Or simply:
```python
import nltk
nltk.download('all')  # Downloads everything (slower but comprehensive)
```

### Step 6: Set Up Environment Variables

Create a `.env` file:
```bash
# Copy the example file
cp .env.example .env

# Edit with your settings
nano .env  # or use any text editor
```

Example `.env` content:
```bash
MONGODB_URI=mongodb://localhost:27017/
DB_NAME=sentiment_analysis_db
```

### Step 7: Prepare Your Data

Place your CSV file in the `data/` folder:
```
data/
  └── customer_reviews.csv
```

Your CSV should have a column named `Review`:
```csv
Review
"Fast delivery and great service!"
"Average quality, could be better."
"Not worth the price."
```

### Step 8: Train the Model

```bash
python train_model.py
```

This will:
- Load and preprocess your data
- Train multiple ML models
- Save the best model (typically Logistic Regression with ~88% accuracy)
- Generate visualizations and reports

Expected output:
```
Training models...
==============================================================

Training Logistic Regression...
Logistic Regression Accuracy: 0.8823

Training Naive Bayes...
Naive Bayes Accuracy: 0.8564

...

Best Model: Logistic Regression
Accuracy: 0.8823
```

### Step 9: Launch the Application

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`

---

## 🎯 Using the Application

### Dashboard
View overall sentiment distribution, metrics, and sample reviews.

### Analyze Text
- Enter any text
- Get instant sentiment prediction (Positive/Negative/Neutral)
- See confidence score
- Optionally save to database

### Bulk Analysis
- Upload CSV file
- Analyze thousands of reviews at once
- Download results

### Insights
View pain points, common themes, and actionable recommendations.

### Database
Manage stored reviews, view statistics, export data.

---

## 🗄️ MongoDB Setup (Optional but Recommended)

### Option A: Local MongoDB

**Windows:**
1. Download from https://www.mongodb.com/try/download/community
2. Install with default settings
3. MongoDB runs as a service automatically

**macOS:**
```bash
brew tap mongodb/brew
brew install mongodb-community
brew services start mongodb-community
```

**Linux:**
```bash
wget -qO - https://www.mongodb.org/static/pgp/server-6.0.asc | sudo apt-key add -
echo "deb [ arch=amd64,arm64 ] https://repo.mongodb.org/apt/ubuntu focal/mongodb-org/6.0 multiverse" | sudo tee /etc/apt/sources.list.d/mongodb-org-6.0.list
sudo apt-get update
sudo apt-get install -y mongodb-org
sudo systemctl start mongod
```

### Option B: MongoDB Atlas (Cloud)

1. Sign up at https://www.mongodb.com/cloud/atlas
2. Create a free cluster (512MB)
3. Create database user
4. Whitelist your IP (or use 0.0.0.0/0 for testing)
5. Get connection string
6. Update `.env`:
```bash
MONGODB_URI=mongodb+srv://username:password@cluster.mongodb.net/
```

---

## 🧪 Testing the Setup

### Quick Test Script

Create `test_setup.py`:
```python
from sentiment_model import SentimentAnalyzer

# Initialize
analyzer = SentimentAnalyzer()

# Test predictions
tests = [
    "This product is amazing!",
    "Terrible quality, waste of money.",
    "It's okay, nothing special."
]

print("Testing sentiment analysis...")
for text in tests:
    sentiment = analyzer.predict_sentiment(text)
    confidence = analyzer.get_confidence(text)
    print(f"\nText: {text}")
    print(f"Sentiment: {sentiment} (Confidence: {confidence:.1%})")
```

Run:
```bash
python test_setup.py
```

Expected output:
```
Testing sentiment analysis...

Text: This product is amazing!
Sentiment: Positive (Confidence: 92.3%)

Text: Terrible quality, waste of money.
Sentiment: Negative (Confidence: 89.7%)

Text: It's okay, nothing special.
Sentiment: Neutral (Confidence: 76.5%)
```

---

## 🐛 Troubleshooting

### Issue: `ModuleNotFoundError`
**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: `NLTK data not found`
**Solution:**
```python
import nltk
nltk.download('all')
```

### Issue: `MongoDB connection failed`
**Solution:**
1. Check if MongoDB is running:
   ```bash
   # Windows
   net start MongoDB
   
   # macOS
   brew services start mongodb-community
   
   # Linux
   sudo systemctl status mongod
   ```
2. Verify connection string in `.env`
3. The app works without MongoDB (some features disabled)

### Issue: `Port 8501 already in use`
**Solution:**
```bash
# Kill existing Streamlit process
streamlit run app.py --server.port 8502
```

### Issue: Low model accuracy
**Solution:**
- Ensure enough training data (500+ reviews recommended)
- Check data quality and labeling
- Try hyperparameter tuning in `sentiment_model.py`

---

## 📊 Expected Results

After setup, you should have:

**Files Created:**
```
models/
  ├── sentiment_model.pkl      # Trained model
  └── vectorizer.pkl            # TF-IDF vectorizer

Generated Reports:
  ├── confusion_matrix.png
  ├── feature_importance.png
  ├── sentiment_distribution.png
  ├── confidence_distribution.png
  └── training_report.txt
```

**Model Performance:**
- Accuracy: ~88%
- Precision: ~88%
- Recall: ~88%
- F1-Score: ~88%

---

## 🎓 Next Steps

1. **Customize the model:**
   - Edit parameters in `sentiment_model.py`
   - Try different algorithms
   - Experiment with feature extraction

2. **Enhance the UI:**
   - Modify `app.py` for custom visualizations
   - Add new pages or features

3. **Scale up:**
   - Process larger datasets
   - Deploy to cloud (Streamlit Cloud, Heroku, AWS)
   - Add API endpoints

4. **Advanced features:**
   - Add emotion detection
   - Implement topic modeling
   - Create scheduled reports

---

## 💡 Tips

- **Use GPU for faster training:** Install `tensorflow-gpu` or `pytorch`
- **Monitor performance:** Check training logs regularly
- **Version control:** Commit changes to Git frequently
- **Documentation:** Update README.md with your changes
- **Testing:** Write unit tests for critical functions

---

## 📚 Additional Resources

- [Streamlit Documentation](https://docs.streamlit.io)
- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [MongoDB Python Driver](https://pymongo.readthedocs.io)
- [NLTK Documentation](https://www.nltk.org)

---

## 🆘 Getting Help

If you encounter issues:

1. Check the [README.md](README.md) for detailed documentation
2. Review error messages carefully
3. Search existing GitHub issues
4. Open a new issue with:
   - Error message
   - Steps to reproduce
   - System information (OS, Python version)

---

## ✅ Checklist

Before running the app, ensure:

- [ ] Python 3.8+ installed
- [ ] Virtual environment activated
- [ ] All packages installed (`pip install -r requirements.txt`)
- [ ] NLTK data downloaded
- [ ] `.env` file created
- [ ] Dataset placed in `data/` folder
- [ ] Model trained (`python train_model.py`)
- [ ] MongoDB running (optional)

---

**Ready to go?** 🚀

```bash
streamlit run app.py
```

Open http://localhost:8501 and start analyzing sentiments!

---

*Made with ❤️ for the data science community*