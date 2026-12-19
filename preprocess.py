import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from logger import get_logger

logger = get_logger("preprocess")

# Download stopwords if they're not installed yet
try:
    stopwords.words("english")

except LookupError:
    logger.warning("NLTK stopwords not found. Downloading them.")

    if not nltk.download("stopwords"):
        logger.error("Failed to download NLTK stopwords.")
        raise

    logger.info("NLTK stopwords downloaded successfully.")

_STOP_WORDS = set(stopwords.words("english"))
_stemmer = PorterStemmer()


def clean_text(text: str) -> str:

    logger.debug("Text preprocessing started.")

    try:
        text = text.lower()
        text = re.sub(r"https?://\S+|www\.\S+", " urlstring ", text)
        text = re.sub(r"[£$€]", " moneysymbol ", text)
        text = re.sub(r"\d{5,}", " longnumber ", text)
        text = re.sub(r"[^\w\s]", "", text)

        tokens = [
            w for w in text.split()
            if w not in _STOP_WORDS
        ]

        cleaned_text = " ".join(
            _stemmer.stem(w) for w in tokens
        )

        logger.debug("Text preprocessing completed successfully.")

        return cleaned_text

    except Exception:
        logger.exception("Text preprocessing failed.")
        raise