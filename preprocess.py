import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords if they're not installed yet
try:
    stopwords.words("english")
except LookupError:
    nltk.download("stopwords")

_STOP_WORDS = set(stopwords.words("english"))
_stemmer = PorterStemmer()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " urlstring ", text)
    text = re.sub(r"[£$€]", " moneysymbol ", text)
    text = re.sub(r"\d{5,}", " longnumber ", text)
    text = re.sub(r"[^\w\s]", "", text)
    tokens = [w for w in text.split() if w not in _STOP_WORDS]
    return " ".join(_stemmer.stem(w) for w in tokens)