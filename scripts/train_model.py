#!/usr/bin/env python3
"""
scripts/train_model.py
======================
Standalone script that:
  1. Loads profanity_detection.csv
  2. Preprocesses the text (lowercase, strip punctuation)
  3. Vectorises with TF-IDF
  4. Trains a Logistic Regression classifier
  5. Evaluates on a held-out test split
  6. Saves the model and vectorizer as .pkl files into app/ml/

Run from the project root:
    python scripts/train_model.py
"""

import sys
import re
import os
from pathlib import Path

# Ensure the project root is on the Python path so imports resolve correctly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH  = PROJECT_ROOT / "data" / "profanity_detection.csv"
MODEL_OUT  = PROJECT_ROOT / "app" / "ml" / "profanity_model.pkl"
VEC_OUT    = PROJECT_ROOT / "app" / "ml" / "tfidf_vectorizer.pkl"


# ── Text preprocessing ─────────────────────────────────────────────────────────

def preprocess(text: str) -> str:
    """
    Normalise raw text before vectorisation:
      - Lower-case
      - Remove leading/trailing quotes (CSV artefacts)
      - Collapse extra whitespace
    """
    text = str(text).lower().strip().strip('"\'')
    text = re.sub(r"\s+", " ", text)
    return text


# ── Main training routine ──────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("  Profanity Detection Model — Training Script")
    print("=" * 60)

    # 1. Load dataset
    if not DATA_PATH.exists():
        print(f"[ERROR] Dataset not found at {DATA_PATH}")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"\n[Data] Loaded {len(df)} samples.")
    print(f"       Label distribution:\n{df['label'].value_counts().to_string()}\n")

    # 2. Preprocess
    df["text_clean"] = df["text"].apply(preprocess)

    X = df["text_clean"].values
    y = df["label"].values

    # 3. Train / test split (80 / 20, stratified to preserve class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[Split] Train: {len(X_train)} samples | Test: {len(X_test)} samples")

    # 4. TF-IDF vectorisation
    #    - ngram_range=(1,2) captures single words AND bigrams (e.g. "shut up")
    #    - max_features limits vocabulary size to keep the model lightweight
    vectorizer = TfidfVectorizer(
        ngram_range=(2, 5),
        max_features=5000,
        sublinear_tf=True,   # Apply log(1 + tf) instead of raw tf
        strip_accents="unicode",
        analyzer="char",
        token_pattern=r"\w{1,}",
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)
    print(f"\n[TF-IDF] Vocabulary size: {len(vectorizer.vocabulary_)}")

    # 5. Logistic Regression
    #    C=1.0 is the default regularisation strength; increase to overfit less
    model = LogisticRegression(
        C=1.0,
        max_iter=500,
        solver="lbfgs",
        class_weight="balanced",   # Handle class imbalance gracefully
        random_state=42,
    )
    model.fit(X_train_vec, y_train)
    print("[Model] Logistic Regression training complete.")

    # 6. Evaluation
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print(f"  Test Accuracy : {acc * 100:.2f}%")
    print("=" * 60)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Clean", "Profanity"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print()

    # 7. Save artifacts
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    joblib.dump(vectorizer, VEC_OUT)
    print(f"[Saved] Model     → {MODEL_OUT}")
    print(f"[Saved] Vectorizer → {VEC_OUT}")
    print("\nTraining complete! You can now start the API server.")


if __name__ == "__main__":
    train()
