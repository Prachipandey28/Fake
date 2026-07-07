import re
import string
import nltk

# Automatically download required NLTK resources
def download_nltk_resources():
    resources = {
        'stopwords': 'corpora/stopwords',
        'wordnet': 'corpora/wordnet',
        'punkt': 'tokenizers/punkt',
        'omw-1.4': 'corpora/omw-1.4'
    }
    for name, path in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception as e:
                print(f"Warning: Failed to download NLTK resource '{name}': {e}")

# Call downloader
download_nltk_resources()

# Try imports, with safe fallbacks
try:
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

class TextPreprocessor:
    def __init__(self):
        if NLTK_AVAILABLE:
            try:
                self.stop_words = set(stopwords.words('english'))
                self.lemmatizer = WordNetLemmatizer()
            except Exception:
                self.stop_words = self._get_fallback_stopwords()
                self.lemmatizer = None
        else:
            self.stop_words = self._get_fallback_stopwords()
            self.lemmatizer = None

    def _get_fallback_stopwords(self):
        # Fallback list of common English stopwords in case nltk downloads fail
        return {
            "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "arent",
            "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
            "can", "cant", "cannot", "could", "couldnt", "did", "didnt", "do", "does", "doesnt", "doing", "dont",
            "down", "during", "each", "few", "for", "from", "further", "had", "hadnt", "has", "hasnt", "have",
            "havent", "having", "he", "hed", "hell", "hes", "her", "here", "heres", "hers", "herself", "him",
            "himself", "his", "how", "hows", "i", "id", "ill", "im", "ive", "if", "in", "into", "is", "isnt",
            "it", "its", "itself", "lets", "me", "more", "most", "mustnt", "my", "myself", "no", "nor", "not",
            "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over",
            "own", "same", "shant", "she", "shed", "shell", "shes", "should", "shouldnt", "so", "some", "such",
            "than", "that", "thats", "the", "their", "theirs", "them", "themselves", "then", "there", "theres",
            "these", "they", "theyd", "theyll", "theyre", "theyve", "this", "those", "through", "to", "too",
            "under", "until", "up", "very", "was", "wasnt", "we", "wed", "well", "were", "weve", "werent",
            "what", "whats", "when", "whens", "where", "wheres", "which", "while", "who", "whos", "whom", "why",
            "whys", "with", "wont", "would", "wouldnt", "you", "youd", "youll", "youre", "youve", "your", "yours",
            "yourself", "yourselves"
        }

    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Remove emails
        text = re.sub(r'\S+@\S+', '', text)
        
        # Replace punctuation and special characters with space to prevent sticking words together
        # (e.g., "word-another" becomes "word another" instead of "wordanother")
        translator = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
        text = text.translate(translator)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    def preprocess(self, text: str) -> str:
        cleaned = self.clean_text(text)
        if not cleaned:
            return ""
            
        # Tokenize (fallback to simple split if word_tokenize fails)
        tokens = []
        if NLTK_AVAILABLE:
            try:
                tokens = word_tokenize(cleaned)
            except Exception:
                tokens = cleaned.split()
        else:
            tokens = cleaned.split()
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            # Keep only purely alphabetic tokens for text classification
            if token.isalpha():
                if token not in self.stop_words:
                    if self.lemmatizer:
                        try:
                            token = self.lemmatizer.lemmatize(token)
                        except Exception:
                            pass
                    processed_tokens.append(token)
        
        return " ".join(processed_tokens)
