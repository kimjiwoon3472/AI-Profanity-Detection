# app/ml/predictor.py
# Loads the trained ML model and polite-conversion lookup at startup,
# and exposes prediction + conversion helpers to the rest of the app.

import os
import re
import joblib
import pandas as pd
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "app" / "ml" / "profanity_model.pkl"
VECTORIZER_PATH = BASE_DIR / "app" / "ml" / "tfidf_vectorizer.pkl"
PAIRS_CSV = BASE_DIR / "data" / "profanity_polite_pairs.csv"


class ProfanityPredictor:
    """
    Wraps the scikit-learn TF-IDF + Logistic Regression pipeline.

    Responsibilities
    ----------------
    1. Load the saved model and vectorizer from disk.
    2. Predict whether a sentence is offensive (is_profanity).
    3. Convert an offensive sentence to its polite equivalent using
       the lookup table built from profanity_polite_pairs.csv.
       If no exact/fuzzy match exists, return a generic polite fallback.
    """

    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.polite_pairs: dict[str, str] = {}
        self._loaded = False

    # ── Initialisation ─────────────────────────────────────────────────────────

    def load(self):
        """Load the model, vectorizer, and polite-pairs lookup from disk."""
        if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            raise FileNotFoundError(
                "Trained model files not found. "
                "Please run:  python scripts/train_model.py"
            )

        self.model = joblib.load(MODEL_PATH)
        self.vectorizer = joblib.load(VECTORIZER_PATH)
        self._load_polite_pairs()
        self._loaded = True
        print("[ML] Model and vectorizer loaded successfully.")

    def _load_polite_pairs(self):
        """
        Build a normalised lookup dict from profanity_polite_pairs.csv.
        Keys are lower-cased, stripped versions of the original sentences.
        """
        if not PAIRS_CSV.exists():
            print(f"[ML] Warning: {PAIRS_CSV} not found — conversion will use fallback only.")
            return

        df = pd.read_csv(PAIRS_CSV)
        # Strip surrounding quotes that CSV might retain
        for _, row in df.iterrows():
            key = self._normalise(str(row["original"]))
            self.polite_pairs[key] = str(row["polite"]).strip().strip('"')

        print(f"[ML] Loaded {len(self.polite_pairs)} polite-pair mappings.")

    # ── Public API ─────────────────────────────────────────────────────────────

    def predict(self, text: str) -> bool:
        """Return True if the model classifies *text* as profanity."""
        self._assert_loaded()
        vec = self.vectorizer.transform([text])
        prediction = self.model.predict(vec)[0]
        return bool(prediction == 1)

    def convert_to_polite(self, text: str) -> str:
        """
        Return a polite version of *text*.

        Strategy
        --------
        1. Exact normalised match in the pairs lookup.
        2. Longest partial-key match (handles slight variations).
        3. Generic fallback message.
        """
        self._assert_loaded()
        normalised = self._normalise(text)

        # 1. Exact match
        if normalised in self.polite_pairs:
            return self.polite_pairs[normalised]

        # 2. Partial/fuzzy match — find the pair key with most word overlap
        best_match = self._fuzzy_match(normalised)
        if best_match:
            return self.polite_pairs[best_match]

        # 3. Generic polite fallback
        return "I would appreciate a more respectful way of expressing that thought."

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalise(text: str) -> str:
        """Lower-case, strip punctuation edges, collapse whitespace."""
        text = text.lower().strip().strip('"\'')
        text = re.sub(r"\s+", " ", text)
        return text

    def _fuzzy_match(self, normalised: str) -> str | None:
        """
        Return the key with the highest word-overlap Jaccard similarity,
        provided it exceeds a 0.4 threshold.
        """
        query_words = set(normalised.split())
        best_key = None
        best_score = 0.0

        for key in self.polite_pairs:
            key_words = set(key.split())
            intersection = query_words & key_words
            union = query_words | key_words
            if not union:
                continue
            score = len(intersection) / len(union)
            if score > best_score:
                best_score = score
                best_key = key

        return best_key if best_score >= 0.4 else None

    def _assert_loaded(self):
        if not self._loaded:
            raise RuntimeError("Predictor has not been loaded. Call .load() first.")


# ── Singleton instance used app-wide ──────────────────────────────────────────
predictor = ProfanityPredictor()
