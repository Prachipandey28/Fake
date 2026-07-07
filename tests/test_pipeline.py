import os
import sys
import pytest
from sklearn.pipeline import Pipeline

# Add src directory to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessor import TextPreprocessor
from src.model_pipeline import create_pipeline

def test_clean_text():
    preprocessor = TextPreprocessor()
    
    # Test lowercase
    assert preprocessor.clean_text("Hello WORLD") == "hello world"
    
    # Test HTML tags removal
    assert preprocessor.clean_text("<p>Hello</p> <b>World</b>") == "hello world"
    
    # Test URL removal
    assert preprocessor.clean_text("Visit http://example.com or www.google.com for info") == "visit or for info"
    
    # Test email removal
    assert preprocessor.clean_text("Contact me at user@example.com for help") == "contact me at for help"
    
    # Test punctuation replacement with spaces
    assert preprocessor.clean_text("hello-world, this: is a test.") == "hello world this is a test"
    
    # Test extra spacing
    assert preprocessor.clean_text("   hello     world   ") == "hello world"
    
    # Test non-string input
    assert preprocessor.clean_text(None) == ""
    assert preprocessor.clean_text(123) == ""

def test_preprocess():
    preprocessor = TextPreprocessor()
    
    # Test basic preprocessing (removing stopwords, non-alpha, etc.)
    text = "the player runs quickly in 123 seconds"
    processed = preprocessor.preprocess(text)
    
    # Check that "the" is removed, "123" is removed
    assert "the" not in processed.split()
    assert "123" not in processed.split()
    assert isinstance(processed, str)
    
    # Test empty input
    assert preprocessor.preprocess("") == ""
    assert preprocessor.preprocess("    ") == ""
    assert preprocessor.preprocess("!!!") == ""

def test_create_pipeline():
    # Test Logistic Regression pipeline
    lr_pipeline = create_pipeline(model_type='lr')
    assert isinstance(lr_pipeline, Pipeline)
    assert 'vectorizer' in lr_pipeline.named_steps
    assert 'classifier' in lr_pipeline.named_steps
    
    # Test Naive Bayes pipeline
    nb_pipeline = create_pipeline(model_type='nb')
    assert isinstance(nb_pipeline, Pipeline)
    
    # Test invalid model type
    with pytest.raises(ValueError):
        create_pipeline(model_type='invalid')

def test_classifier_inference():
    from src.classifier import FakeNewsClassifier
    
    model_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "models", "model_pipeline.joblib"
    ))
    
    if os.path.exists(model_path):
        classifier = FakeNewsClassifier(model_path)
        
        # Test a prediction
        result = classifier.predict("Breaking: Aliens Land on Earth", "Some crazy alien story.")
        assert 'label' in result
        assert result['label'] in ['REAL', 'FAKE']
        assert 'confidence' in result
        assert 0.0 <= result['confidence'] <= 1.0
        
        # Test empty input handling
        empty_result = classifier.predict("", "")
        assert empty_result['label'] == 'FAKE'
        assert empty_result['confidence'] == 0.5

