from pathlib import Path

import joblib

from preprocess import clean_text


# ---------- Model Loading ----------

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "spam_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}. "
        "Run main.py first."
    )

_bundle = joblib.load(MODEL_PATH)

_model = _bundle["model"]
_threshold = _bundle["threshold"]

_spam_index = list(_model.classes_).index("spam")


# ---------- Message Prediction ----------

def predict_message(message: str) -> dict:

    cleaned = clean_text(message)

    spam_prob = float(
        _model.predict_proba([cleaned])[0][_spam_index]
    )

    label = (
        "spam"
        if spam_prob >= _threshold
        else "ham"
    )

    return {
        "label": label,
        "spam_probability": round(spam_prob, 4),
        "threshold": _threshold
    }


# ---------- Message Explanation ----------

def explain_message(message: str) -> dict:

    cleaned = clean_text(message)

    vectorizer = _model.named_steps["tfidfvectorizer"]
    classifier = _model.named_steps["multinomialnb"]

    features = vectorizer.transform([cleaned])

    feature_names = vectorizer.get_feature_names_out()
    feature_values = features.toarray()[0]

    spam_log_prob = classifier.feature_log_prob_[_spam_index]

    ham_index = list(classifier.classes_).index("ham")

    ham_log_prob = classifier.feature_log_prob_[ham_index]

    contributions = (
        feature_values * (spam_log_prob - ham_log_prob)
    )

    spam_words = []

    for word_index, contribution in enumerate(contributions):

        if contribution > 0:

            spam_words.append({
                "word": feature_names[word_index],
                "strength": round(float(contribution), 4)
            })

    spam_words.sort(
        key=lambda x: x["strength"],
        reverse=True
    )

    return {
        "cleaned_text": cleaned,
        "spam_words": spam_words[:5]
    }


# ---------- Testing ----------

if __name__ == "__main__":

    tests = [
        "Congratulations! You won a free iPhone. Click here to claim now!",
        "Hey, are we still meeting for lunch tomorrow?"
    ]

    for message in tests:

        print("\nMessage:", message)

        print("Prediction:", predict_message(message))

    print("\nExplanation:")

    print(explain_message(tests[0]))