
import sys
import re

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


# AI-assisted (ChatGPT), checked by me.

CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


def clean_text(text):
    """Clean text by keeping lowercase letters, numbers and spaces."""
    # AI-assisted (ChatGPT), checked by me.

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def build_text_model():
    """Build the required TF-IDF and Naive Bayes pipeline."""
    # AI-assisted (ChatGPT), checked by me.

    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])


def train_and_evaluate(df):
    """Train the classifier and evaluate its test performance."""
    # AI-assisted (ChatGPT), checked by me.

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42
    )

    model = build_text_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "macro_f1": round(
            f1_score(
                y_test,
                predictions,
                average="macro"
            ), 3
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=CATEGORIES
        ).tolist()
    }

    return model, metrics, X_test, y_test


def top_words(model, category, n=5):
    """Return the highest-probability words for a category."""
    # AI-assisted (ChatGPT), checked by me.

    words = model.named_steps["tfidf"].get_feature_names_out()
    category_index = list(
        model.named_steps["nb"].classes_
    ).index(category)

    probabilities = model.named_steps[
        "nb"
    ].feature_log_prob_[category_index]

    ranked = sorted(
        zip(words, probabilities),
        key=lambda item: (-item[1], item[0])
    )

    return [word for word, score in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    """Predict a ticket category or refer uncertain text to a human."""
    # AI-assisted (ChatGPT), checked by me.

    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()
    probability = round(float(probabilities[best_index]), 2)

    category = model.classes_[best_index]

    if probability < min_confidence:
        category = "needs_human"

    return category, probability


def main(argv=None):
    """Train the classifier and predict a supplied ticket."""
    # AI-assisted (ChatGPT), checked by me.

    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    df = pd.read_csv("data/tickets.csv")

    model = build_text_model()
    model.fit(df["text"], df["category"])

    ticket_text = " ".join(argv)

    category, probability = predict_ticket(
        model,
        ticket_text
    )

    if category == "needs_human":
        print(
            f"needs_human ({probability:.2f}) "
            "- send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
