from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from preprocess import clean_text


# ---------- Dataset Loading ----------

BASE_DIR = Path(__file__).parent

DATA_PATH = BASE_DIR / "dataset" / "SMSSpamCollection"
MODEL_PATH = BASE_DIR / "spam_model.joblib"

data = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("\nDataset Preview:")
print(data.head())

print("\nDataset Information:")
data.info()

print("\nMessage Distribution:")
print(data["label"].value_counts())

print("\nDataset Shape:")
print(data.shape)

print("\nPercentage Distribution:")
print(data["label"].value_counts(normalize=True) * 100)


# ---------- Text Preprocessing ----------

x = data["message"].apply(clean_text)
y = data["label"]


# ---------- Train Test Split ----------

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ---------- Validation Split ----------

x_tr, x_val, y_tr, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# ---------- Model Comparison ----------

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

for name, classifier in models.items():

    pipeline = make_pipeline(
        TfidfVectorizer(),
        classifier
    )

    pipeline.fit(x_tr, y_tr)

    predictions = pipeline.predict(x_val)

    print(f"\n{name}")
    print(classification_report(y_val, predictions))


# ---------- Threshold Tuning ----------

nb_pipeline = make_pipeline(
    TfidfVectorizer(),
    MultinomialNB()
)

nb_pipeline.fit(x_tr, y_tr)

spam_index = list(nb_pipeline.classes_).index("spam")

spam_prob = nb_pipeline.predict_proba(x_val)[:, spam_index]

for threshold in [0.3, 0.5, 0.7]:

    predictions = [
        "spam" if p >= threshold else "ham"
        for p in spam_prob
    ]

    print(f"\nThreshold: {threshold}")

    print(classification_report(y_val, predictions))


# ---------- Final Model Training ----------

final_model = make_pipeline(
    TfidfVectorizer(),
    MultinomialNB()
)

final_model.fit(x_train, y_train)


# ---------- Final Model Evaluation ----------

THRESHOLD = 0.3

spam_index = list(final_model.classes_).index("spam")

test_prob = final_model.predict_proba(x_test)[:, spam_index]

final_predictions = [
    "spam" if p >= THRESHOLD else "ham"
    for p in test_prob
]

print("\nFinal Model Results:")

print(
    "Accuracy:",
    accuracy_score(y_test, final_predictions)
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        final_predictions,
        labels=["ham", "spam"]
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        final_predictions,
        labels=["ham", "spam"],
        zero_division=0
    )
)


# ---------- Save Final Model ----------

joblib.dump(
    {
        "model": final_model,
        "threshold": THRESHOLD
    },
    MODEL_PATH
)

print("\nModel saved successfully!")
print("Model location:", MODEL_PATH)