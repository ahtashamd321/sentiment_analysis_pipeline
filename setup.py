"""
Quick setup script for Sentiment Analysis Pipeline
This script automates the initial setup process
"""

import os
import sys
import subprocess

def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 70)
    print(text.center(70))
    print("=" * 70 + "\n")

def print_step(step_num, text):
    """Print step information"""
    print(f"\n{'='*70}")
    print(f"STEP {step_num}: {text}")
    print(f"{'='*70}\n")

def check_python_version():
    """Check if Python version is compatible"""
    print_step(1, "Checking Python Version")
    
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
        return True
    else:
        print(f"❌ Python 3.8+ required. You have {version.major}.{version.minor}.{version.micro}")
        return False

def create_directories():
    """Create necessary directories"""
    print_step(2, "Creating Project Directories")
    
    directories = ['data', 'models', 'db', 'logs', 'assets']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ Created directory: {directory}/")
        else:
            print(f"ℹ️  Directory already exists: {directory}/")

def create_env_file():
    """Create .env file from template"""
    print_step(3, "Setting Up Environment Variables")
    
    if not os.path.exists('.env'):
        env_content = """# MongoDB Configuration
MONGODB_URI=mongodb://localhost:27017/
DB_NAME=sentiment_analysis_db
COLLECTION_NAME=reviews

# Application Settings
APP_HOST=localhost
APP_PORT=8501
DEBUG=True

# Model Settings
MODEL_PATH=models/
MAX_FEATURES=5000
TEST_SIZE=0.2
RANDOM_STATE=42
"""
        with open('.env', 'w') as f:
            f.write(env_content)
        print("✅ Created .env file")
        print("ℹ️  Please update MongoDB URI if using MongoDB Atlas")
    else:
        print("ℹ️  .env file already exists")

def install_requirements():
    """Install Python packages"""
    print_step(4, "Installing Python Packages")
    
    try:
        print("Installing packages from requirements.txt...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("\n✅ All packages installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("\n❌ Error installing packages")
        return False

def download_nltk_data():
    """Download required NLTK data"""
    print_step(5, "Downloading NLTK Data")
    
    try:
        import nltk
        
        data_packages = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']
        
        for package in data_packages:
            print(f"Downloading {package}...")
            try:
                nltk.data.find(f'tokenizers/{package}' if package == 'punkt' else f'corpora/{package}')
                print(f"✅ {package} already downloaded")
            except LookupError:
                nltk.download(package, quiet=True)
                print(f"✅ Downloaded {package}")
        
        print("\n✅ All NLTK data downloaded")
        return True
    except Exception as e:
        print(f"\n❌ Error downloading NLTK data: {e}")
        return False

def check_mongodb():
    """Check MongoDB connection"""
    print_step(6, "Checking MongoDB Connection")
    
    try:
        from pymongo import MongoClient
        
        client = MongoClient('mongodb://localhost:27017/', serverSelectionTimeoutMS=2000)
        client.admin.command('ping')
        print("✅ MongoDB connection successful")
        client.close()
        return True
    except Exception as e:
        print("⚠️  MongoDB connection failed")
        print("ℹ️  You can still use the app without MongoDB (limited features)")
        print("ℹ️  To use MongoDB:")
        print("   - Install MongoDB from https://www.mongodb.com/try/download/community")
        print("   - Or use MongoDB Atlas (cloud) at https://www.mongodb.com/cloud/atlas")
        return False

def create_gitkeep_files():
    """Create .gitkeep files for empty directories"""
    print_step(7, "Setting Up Git")
    
    directories = ['data', 'models', 'logs']
    
    for directory in directories:
        gitkeep_path = os.path.join(directory, '.gitkeep')
        if not os.path.exists(gitkeep_path):
            with open(gitkeep_path, 'w') as f:
                f.write('')
            print(f"✅ Created {gitkeep_path}")

def print_next_steps():
    """Print next steps for user"""
    print_header("SETUP COMPLETE! 🎉")
    
    print("Next Steps:")
    print("-" * 70)
    print("\n1. Place your dataset in data/customer_reviews.csv")
    print("   (Sample data structure: single column 'Review' with text reviews)")
    
    print("\n2. Train the model:")
    print("   python train_model.py")
    
    print("\n3. Start the Streamlit application:")
    print("   streamlit run app.py")
    
    print("\n4. Open your browser and navigate to:")
    print("   http://localhost:8501")
    
    print("\n" + "-" * 70)
    print("\nOptional:")
    print("  • Update .env file with your MongoDB connection string")
    print("  • Check README.md for detailed documentation")
    print("  • Explore the code in sentiment_model.py for customization")
    
    print("\n" + "=" * 70)
    print("Need help? Check the README.md or documentation")
    print("=" * 70 + "\n")

def main():
    """Main setup function"""
    print_header("SENTIMENT ANALYSIS PIPELINE SETUP")
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Create .env file
    create_env_file()
    
    # Install requirements
    if not install_requirements():
        print("\n⚠️  Setup incomplete. Please install requirements manually.")
        sys.exit(1)
    
    # Download NLTK data
    download_nltk_data()
    
    # Check MongoDB
    check_mongodb()
    
    # Create .gitkeep files
    create_gitkeep_files()
    
    # Print next steps
    print_next_steps()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Setup failed: {e}")
        sys.exit(1)