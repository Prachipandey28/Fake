import os
import sys

from .preprocessor import TextPreprocessor
from .model_pipeline import load_pipeline

class FakeNewsClassifier:
    """
    A class that handles fake news detection inference on new news articles.
    It combines headline and body text, preprocesses them, and predicts 
    authenticity using a trained scikit-learn Pipeline.
    """
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = os.path.abspath(os.path.join(
                os.path.dirname(__file__), "..", "models", "model_pipeline.joblib"
            ))
            
        self.pipeline = load_pipeline(model_path)
        self.preprocessor = TextPreprocessor()
        self.classes = self.pipeline.classes_

    def predict(self, headline: str, body: str):
        """
        Predicts if a news article is REAL or FAKE.
        
        Parameters:
        -----------
        headline : str
            The headline/title of the article.
        body : str
            The main body text of the article.
            
        Returns:
        --------
        dict
            A dictionary containing prediction label, confidence, and class probabilities.
        """
        # Combine headline and body
        combined_text = f"{headline} {body}"
        
        # Preprocess
        preprocessed_text = self.preprocessor.preprocess(combined_text)
        
        # Handle empty/uninformative inputs
        if not preprocessed_text.strip():
            return {
                'label': 'FAKE',
                'confidence': 0.50,
                'probabilities': {'REAL': 0.50, 'FAKE': 0.50},
                'warning': 'Input text was empty or had no meaningful content after preprocessing.'
            }
            
        # Predict label
        pred_label = self.pipeline.predict([preprocessed_text])[0]
        
        # Predict probabilities
        pred_probs = self.pipeline.predict_proba([preprocessed_text])[0]
        
        prob_dict = {cls: float(prob) for cls, prob in zip(self.classes, pred_probs)}
        confidence = prob_dict[pred_label]
        
        return {
            'label': pred_label,
            'confidence': confidence,
            'probabilities': prob_dict
        }
