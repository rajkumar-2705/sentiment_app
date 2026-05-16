# Customer Review Sentiment Analysis Web Application

An end-to-end AI/ML web app that classifies customer reviews as
Positive, Negative, or Neutral using NLP and Machine Learning.

**Tech Stack:** Python · scikit-learn · NLTK · Streamlit · TF-IDF · SVM

## Setup Instructions

1. Clone the repository
   git clone https://github.com/your-username/sentiment_app.git
   cd sentiment_app

2. Install dependencies
   pip install -r requirements.txt

3. Download NLTK data (run once)
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"

4. Run the notebooks in order to generate data and train models
   notebooks/01_eda.ipynb
   notebooks/02_preprocessing.ipynb
   notebooks/03_model_training.ipynb

5. Launch the web app
   streamlit run app/app.py

## Project Structure
- app/        → Streamlit web application + NLP pipeline
- notebooks/  → EDA, preprocessing, and model training
- model/      → Saved trained model and vectorizer

## Dataset
Yelp Review Full — https://huggingface.co/datasets/yelp_review_full  
