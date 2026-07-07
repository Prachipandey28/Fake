import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import sys

# Add src directory to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessor import TextPreprocessor
from src.model_pipeline import create_pipeline, save_pipeline

def train_model(model_type, max_features):
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw", "fake_or_real_news.csv"))
    model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
    
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at: {data_path}")
        print("Please run 'python scripts/download_data.py' first.")
        sys.exit(1)
        
    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    
    # Check shape and columns
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Drop rows with missing values in title, text, or label
    df = df.dropna(subset=['title', 'text', 'label'])
    print(f"Shape after dropping nulls: {df.shape}")
    
    # Combine title and text
    print("Combining headlines and article bodies...")
    df['full_content'] = df['title'] + " " + df['text']
    
    # Preprocess text
    print("Initializing text preprocessor...")
    preprocessor = TextPreprocessor()
    
    print("Preprocessing text data (cleaning, tokenizing, stopword removal, lemmatization)...")
    print("This might take a minute...")
    
    total_rows = len(df)
    preprocessed_texts = []
    for idx, text in enumerate(df['full_content']):
        preprocessed_texts.append(preprocessor.preprocess(text))
        if (idx + 1) % 1000 == 0 or (idx + 1) == total_rows:
            print(f"Processed {idx + 1}/{total_rows} articles...")
            
    df['preprocessed_content'] = preprocessed_texts
    
    # Filter out empty preprocessed content
    df = df[df['preprocessed_content'].str.strip() != '']
    print(f"Shape after removing empty preprocessed content: {df.shape}")
    
    # Train-Test Split
    X = df['preprocessed_content']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    print(f"Class distribution in train set:\n{y_train.value_counts(normalize=True)}")
    
    # Create Pipeline
    print(f"Creating pipeline for model type: {model_type} (max_features={max_features})")
    pipeline = create_pipeline(model_type=model_type, max_features=max_features)
    
    # Train Pipeline
    print("Training the pipeline...")
    pipeline.fit(X_train, y_train)
    print("Training complete!")
    
    # Evaluate
    print("Evaluating model on test set...")
    y_pred = pipeline.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label='REAL')
    
    print("\n" + "="*50)
    print(f"EVALUATION RESULTS ({model_type.upper()})")
    print("="*50)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-Score (REAL): {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred, labels=['REAL', 'FAKE'])
    print(f"             Predicted REAL    Predicted FAKE")
    print(f"Actual REAL  {cm[0][0]:<17} {cm[0][1]}")
    print(f"Actual FAKE  {cm[1][0]:<17} {cm[1][1]}")
    print("="*50 + "\n")
    
    # Save model
    model_filename = f"model_pipeline_{model_type}.joblib"
    save_pipeline(pipeline, model_dir, filename=model_filename)
    
    # Save as default model_pipeline.joblib as well
    save_pipeline(pipeline, model_dir, filename="model_pipeline.joblib")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fake News Detection Classifier")
    parser.add_argument(
        "--model", 
        type=str, 
        default="lr", 
        choices=["lr", "nb"], 
        help="Model type: 'lr' for Logistic Regression, 'nb' for Naive Bayes (default: 'lr')"
    )
    parser.add_argument(
        "--max_features", 
        type=int, 
        default=10000, 
        help="Maximum vocabulary features for TF-IDF (default: 10000)"
    )
    args = parser.parse_args()
    
    train_model(args.model, args.max_features)
