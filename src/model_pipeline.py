import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

def create_pipeline(model_type='lr', max_features=10000, ngram_range=(1, 2)):
    """
    Creates a scikit-learn Pipeline with a TF-IDF vectorizer and a classifier.
    
    Parameters:
    -----------
    model_type : str
        'lr' for Logistic Regression, 'nb' for Multinomial Naive Bayes.
    max_features : int
        Maximum vocabulary size for TF-IDF.
    ngram_range : tuple
        The lower and upper boundary of the range of n-values for different n-grams to be extracted.
    
    Returns:
    --------
    Pipeline
        The constructed scikit-learn Pipeline.
    """
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    
    if model_type == 'lr':
        classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    elif model_type == 'nb':
        classifier = MultinomialNB(alpha=1.0)
    else:
        raise ValueError(f"Unknown model type '{model_type}'. Choose 'lr' (Logistic Regression) or 'nb' (Naive Bayes).")
        
    pipeline = Pipeline([
        ('vectorizer', vectorizer),
        ('classifier', classifier)
    ])
    
    return pipeline

def save_pipeline(pipeline, model_dir, filename="model_pipeline.joblib"):
    """
    Saves a trained pipeline to the specified directory.
    """
    os.makedirs(model_dir, exist_ok=True)
    filepath = os.path.join(model_dir, filename)
    joblib.dump(pipeline, filepath)
    print(f"Model pipeline saved to: {filepath}")

def load_pipeline(filepath):
    """
    Loads a saved pipeline from file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model pipeline file not found at: {filepath}")
    return joblib.load(filepath)
