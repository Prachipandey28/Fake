# Fake News Detection System 🕵️‍♂️📰

A high-performance NLP machine learning project designed to classify news articles as **REAL** or **FAKE** using text vectorization (TF-IDF) and classification models (Logistic Regression and Multinomial Naive Bayes).

This project demonstrates the complete end-to-end Machine Learning pipeline: dataset acquisition, robust preprocessing, feature engineering, model training/evaluation, and an interactive command-line interface for predictions on new text inputs.

---

## 🚀 Features

- **Robust NLP Preprocessing Pipeline**: Automatically cleans news headlines and article bodies by lowering casing, removing HTML tags, URLs, email addresses, punctuation, and extra whitespace, removing stopwords, and performing lemmatization.
- **TF-IDF Feature Representation**: Performs n-gram text vectorization to convert raw text content into mathematical representation.
- **Multiple Classifiers**: Train and compare **Logistic Regression** and **Multinomial Naive Bayes** classifiers.
- **Thorough Evaluation**: Reports detailed performance metrics including accuracy, precision, recall, F1-score, confusion matrix, and classification report.
- **Interactive CLI Predictor**: An ANSI-colored command-line interface featuring beautiful visual probability bar charts to test predictions on custom news items.
- **Fallback Operations**: Gracefully handles network issues, lack of NLTK packages, or empty inputs using robust local fallbacks.

---

## 📁 Directory Structure

```
Fake_news_detection/
├── requirements.txt            # Python dependencies (pandas, scikit-learn, nltk, joblib, etc.)
├── README.md                   # Project documentation and usage guide
├── data/
│   └── raw/                    # Location where the raw dataset is saved
├── models/                     # Saved trained models and vectorizers
├── scripts/
│   ├── download_data.py        # Dataset downloader script
│   ├── train.py                # Model training, evaluation, and serialization script
│   └── run_cli.py              # Interactive prediction CLI
├── src/
│   ├── __init__.py
│   ├── preprocessor.py         # Advanced NLP text preprocessor class
│   ├── model_pipeline.py       # Helper functions to build, save, and load pipelines
│   └── classifier.py           # Core inference engine
└── tests/
    ├── __init__.py
    └── test_pipeline.py        # Pipeline and preprocessing unit tests
```

---

## 🛠️ Installation & Setup

1. **Clone or navigate to the repository directory**:
   ```bash
   cd /Users/avinashpandey/Documents/Project/Fake_news_detection
   ```

2. **Install the required packages**:
   ```bash
   python3 -m pip install -r requirements.txt
   ```
   *Note: NLTK resources (`stopwords`, `wordnet`, `punkt`, `omw-1.4`) will be downloaded automatically on the first execution.*

---

## 📖 Usage Guide

Follow these steps to download the data, train the classifier, and run the interactive CLI.

### Step 1: Download the Dataset
We use George McIntire's Fake vs Real News Dataset (balanced dataset of 6,335 articles). Run the download script to fetch it:
```bash
python scripts/download_data.py
```
This saves the dataset to `data/raw/fake_or_real_news.csv`.

### Step 2: Train the Model
You can train either a Logistic Regression (`lr`) or Naive Bayes (`nb`) model using the training script.

**To train Logistic Regression (recommended):**
```bash
python scripts/train.py --model lr --max_features 10000
```

**To train Naive Bayes:**
```bash
python scripts/train.py --model nb --max_features 10000
```
This prints the evaluation metrics (Accuracy, F1-Score, Classification Report, Confusion Matrix) and saves the serialized pipeline to `models/model_pipeline.joblib`.

### Step 3: Run the Prediction CLI
After training the model, you can run the interactive command-line interface to check new article texts:
```bash
python scripts/run_cli.py
```

Inside the CLI, input the **News Headline** (optional) and the **Article Body** (required). The system will analyze the text and output:
- Classification decision (`REAL NEWS` vs `FAKE NEWS`)
- Prediction confidence (probability percentage)
- A visual horizontal bar chart mapping class probabilities.

To exit the CLI, simply type `exit` or `quit` at any prompt.

---

## 🧪 Running Automated Tests

Run the test suite using `pytest` to verify the preprocessor and pipeline creation function correctly:
```bash
pytest tests/
```
