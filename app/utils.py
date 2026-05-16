import re
import string
import nltk
import joblib
import logging
import numpy as np
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ─────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = '%(asctime)s — %(levelname)s — %(message)s'
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# NLTK SETUP WITH ERROR HANDLING
# ─────────────────────────────────────────────
def download_nltk_resources():
    """Download required NLTK data safely."""
    resources = [
        ('tokenizers/punkt',         'punkt'),
        ('tokenizers/punkt_tab',     'punkt_tab'),
        ('corpora/stopwords',        'stopwords'),
        ('corpora/wordnet',          'wordnet'),
        ('corpora/omw-1.4',         'omw-1.4'),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            logger.info(f"Downloading NLTK resource: {name}")
            nltk.download(name, quiet=True)

download_nltk_resources()

# ─────────────────────────────────────────────
# INITIALIZE NLP TOOLS SAFELY
# ─────────────────────────────────────────────
try:
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    logger.info("NLP tools initialized ✅")
except Exception as e:
    logger.error(f"Failed to initialize NLP tools: {e}")
    lemmatizer = None
    stop_words = set()

# ─────────────────────────────────────────────
# INPUT VALIDATION
# ─────────────────────────────────────────────
def validate_input(text):
    """
    Validate raw user input before processing.

    Returns:
        (is_valid: bool, error_message: str)
    """
    # Check None or non-string
    if text is None:
        return False, "Input cannot be None."

    if not isinstance(text, str):
        return False, "Input must be a string."

    # Check empty
    if text.strip() == '':
        return False, "Input is empty. Please enter a review."

    # Check minimum length
    if len(text.strip()) < 10:
        return False, "Review too short. Please enter at least 10 characters."

    # Check maximum length
    if len(text) > 5000:
        return False, "Review too long. Please keep it under 5000 characters."

    # Check if input is only special characters or numbers
    letters_only = re.sub(r'[^a-zA-Z]', '', text)
    if len(letters_only) < 3:
        return False, "Review must contain actual words, not just numbers or symbols."

    return True, ""

# ─────────────────────────────────────────────
# STEP 1 — CLEAN TEXT
# ─────────────────────────────────────────────
def clean_text(text):
    """Lowercase, remove URLs, punctuation, special characters."""
    try:
        if not isinstance(text, str) or text.strip() == '':
            return ''
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^a-z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    except Exception as e:
        logger.warning(f"clean_text error: {e}")
        return ''

# ─────────────────────────────────────────────
# STEP 2 — TOKENIZE
# ─────────────────────────────────────────────
def tokenize(text):
    """Split text into word tokens safely."""
    try:
        if not text or text.strip() == '':
            return []
        return word_tokenize(text)
    except LookupError:
        # Fallback if NLTK punkt not found
        logger.warning("NLTK punkt not found — using simple split fallback")
        return text.split()
    except Exception as e:
        logger.warning(f"tokenize error: {e} — using simple split")
        return text.split()

# ─────────────────────────────────────────────
# STEP 3 — REMOVE STOPWORDS
# ─────────────────────────────────────────────
def remove_stopwords(tokens):
    """Remove stopwords and short tokens safely."""
    try:
        if not tokens:
            return []
        return [
            word for word in tokens
            if word not in stop_words
            and len(word) > 2
        ]
    except Exception as e:
        logger.warning(f"remove_stopwords error: {e}")
        return tokens

# ─────────────────────────────────────────────
# STEP 4 — LEMMATIZE
# ─────────────────────────────────────────────
def lemmatize(tokens):
    """Reduce words to root form safely."""
    try:
        if lemmatizer is None:
            return tokens
        if not tokens:
            return []
        return [lemmatizer.lemmatize(token) for token in tokens]
    except Exception as e:
        logger.warning(f"lemmatize error: {e}")
        return tokens

# ─────────────────────────────────────────────
# MASTER PIPELINE
# ─────────────────────────────────────────────
def preprocess(text):
    """
    Full preprocessing pipeline with error handling.
    raw text → clean → tokenize → stopwords → lemmatize → string

    Returns:
        str: Preprocessed text or empty string on failure
    """
    try:
        cleaned  = clean_text(text)
        if not cleaned:
            return ''
        tokens   = tokenize(cleaned)
        if not tokens:
            return ''
        filtered = remove_stopwords(tokens)
        if not filtered:
            # Fallback — return cleaned text without stopword removal
            logger.warning("All tokens removed — returning cleaned text")
            return cleaned
        lemmas   = lemmatize(filtered)
        result   = ' '.join(lemmas)
        return result
    except Exception as e:
        logger.error(f"preprocess pipeline error: {e}")
        return ''

# ─────────────────────────────────────────────
# INFERENCE PIPELINE
# ─────────────────────────────────────────────
def predict_sentiment(text, model, vectorizer, label_encoder):
    """
    Full inference pipeline with complete error handling.

    Args:
        text          (str)             : Raw user input
        model                           : Trained sklearn model
        vectorizer    (TfidfVectorizer) : Fitted TF-IDF vectorizer
        label_encoder (LabelEncoder)    : Fitted label encoder

    Returns:
        dict: {
            'sentiment'  : str,
            'confidence' : float,
            'scores'     : dict,
            'error'      : str or None
        }
    """
    # Default error response
    error_response = {
        'sentiment' : 'unknown',
        'confidence': 0.0,
        'scores'    : {},
        'error'     : None
    }

    try:
        # ── Validate input ──
        is_valid, error_msg = validate_input(text)
        if not is_valid:
            error_response['error'] = error_msg
            return error_response

        # ── Check model components ──
        if model is None:
            error_response['error'] = "Model not loaded."
            return error_response
        if vectorizer is None:
            error_response['error'] = "Vectorizer not loaded."
            return error_response
        if label_encoder is None:
            error_response['error'] = "Label encoder not loaded."
            return error_response

        # ── Preprocess ──
        processed = preprocess(text)
        if not processed or processed.strip() == '':
            error_response['error'] = "Text could not be processed. Try a different review."
            return error_response

        # ── Vectorize ──
        try:
            vectorized = vectorizer.transform([processed])
        except Exception as e:
            logger.error(f"Vectorization error: {e}")
            error_response['error'] = "Failed to vectorize input text."
            return error_response

        # ── Predict ──
        try:
            prediction = model.predict(vectorized)[0]
            sentiment  = label_encoder.inverse_transform([prediction])[0]
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            error_response['error'] = "Model prediction failed."
            return error_response

        # ── Confidence scores ──
        try:
            if hasattr(model, 'predict_proba'):
                proba      = model.predict_proba(vectorized)[0]
                confidence = round(float(np.max(proba)) * 100, 2)
                scores     = {
                    label_encoder.inverse_transform([i])[0]: round(float(p) * 100, 2)
                    for i, p in enumerate(proba)
                }
            else:
                confidence = 100.0
                scores     = {sentiment: 100.0}
        except Exception as e:
            logger.warning(f"Confidence score error: {e} — using defaults")
            confidence = 100.0
            scores     = {sentiment: 100.0}

        return {
            'sentiment' : sentiment,
            'confidence': confidence,
            'scores'    : scores,
            'error'     : None
        }

    except Exception as e:
        logger.error(f"Unexpected inference error: {e}")
        error_response['error'] = f"Unexpected error: {str(e)}"
        return error_response