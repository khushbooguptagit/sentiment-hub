"""Train a beginner-friendly 3-class Sentiment Analysis model.

Steps performed by this script:
1. Load labeled examples from data/reviews.csv
2. Split the data into training (80%) and testing (20%) sets
3. Build a pipeline: TF-IDF (text -> numbers) + Logistic Regression (classifier)
4. Train the model and print accuracy on unseen test examples
5. Save the trained pipeline to model/sentiment_model.pkl
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# File paths relative to this script's folder
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "reviews.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"


def main() -> None:
    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text", "sentiment"])
    X = df["text"].astype(str)
    y = df["sentiment"].astype(str).str.strip().str.lower()

    print(f"Loaded {len(df)} examples:")
    print(y.value_counts().to_string())
    print()

    # 2. Split into training and testing data (stratify keeps class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 3. Build the ML pipeline
    # Note: We keep stopwords (like "not" and "no") so phrases like "not good" keep their meaning.
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=5000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000),
            ),
        ]
    )

    # 4. Train and evaluate
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Test Accuracy: {accuracy:.2%}\n")
    print("Detailed Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 5. Save the trained pipeline for app.py to use
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
