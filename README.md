# AI-Based Profanity Detection and Polite Expression Conversion System

A production-quality FastAPI project that uses **Machine Learning** (TF-IDF + Logistic Regression)
to detect profanity in text and convert offensive sentences into polite alternatives.

---

## Project Structure

```
profanity_detector/
├── app/
│   ├── main.py                    # FastAPI app factory, lifespan events
│   ├── database.py                # SQLAlchemy engine, session, Base
│   ├── models/
│   │   └── models.py              # ORM models: Conversation, ProfanityWord
│   ├── schemas/
│   │   └── schemas.py             # Pydantic request / response schemas
│   ├── routers/
│   │   ├── predict.py             # POST /predict
│   │   ├── history.py             # GET /history, GET /history/{id}
│   │   └── profanity_words.py     # GET/POST /profanity-words
│   ├── services/
│   │   ├── prediction_service.py  # ML orchestration + DB persistence
│   │   ├── history_service.py     # Conversation CRUD
│   │   └── profanity_word_service.py # ProfanityWord CRUD + seeding
│   └── ml/
│       ├── predictor.py           # Model loader, predict(), convert_to_polite()
│       ├── profanity_model.pkl    # Saved Logistic Regression model (generated)
│       └── tfidf_vectorizer.pkl   # Saved TF-IDF vectorizer (generated)
├── data/
│   ├── profanity_detection.csv    # Labelled dataset (text, label)
│   └── profanity_polite_pairs.csv # Offensive → polite sentence pairs
├── scripts/
│   └── train_model.py             # ML training script
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the machine learning model

```bash
python scripts/train_model.py
```

This will:
- Load `data/profanity_detection.csv`
- Train a TF-IDF + Logistic Regression pipeline
- Print accuracy and classification report
- Save `app/ml/profanity_model.pkl` and `app/ml/tfidf_vectorizer.pkl`

### 4. Start the API server

```bash
uvicorn app.main:app --reload
```

The server starts at **http://127.0.0.1:8000**

On first start, the app automatically:
- Creates the SQLite database (`profanity_detector.db`)
- Creates the `conversations` and `profanity_words` tables
- Seeds the `profanity_words` table with 15 default entries
- Loads the trained ML model and polite-pairs lookup

---

## API Reference

### Interactive Docs

| URL | Description |
|-----|-------------|
| http://127.0.0.1:8000/docs | Swagger UI (try it live) |
| http://127.0.0.1:8000/redoc | ReDoc documentation |

---

### POST `/predict`

Analyse a sentence for profanity. If offensive, returns a polite conversion.

**Request**
```json
{ "text": "You are such an idiot" }
```

**Response**
```json
{
  "original_text": "You are such an idiot",
  "is_profanity": true,
  "converted_text": "I think there may be a misunderstanding here"
}
```

**Clean text response**
```json
{
  "original_text": "Thank you for your help",
  "is_profanity": false,
  "converted_text": null
}
```

---

### GET `/history`

Return all stored conversations (newest first).

```bash
curl http://127.0.0.1:8000/history
```

---

### GET `/history/{id}`

Return a single conversation by ID.

```bash
curl http://127.0.0.1:8000/history/1
```

Returns `404` if the ID does not exist.

---

### GET `/profanity-words`

List all words in the profanity dictionary.

```bash
curl http://127.0.0.1:8000/profanity-words
```

---

### POST `/profanity-words`

Add a new word to the profanity dictionary.

**Request**
```json
{ "word": "scumbag", "category": "insult", "severity": 0.8 }
```

**Response** (201 Created)
```json
{ "id": 16, "word": "scumbag", "category": "insult", "severity": 0.8 }
```

Returns `409 Conflict` if the word already exists.

---

## Machine Learning Details

| Component | Choice | Reason |
|-----------|--------|--------|
| Vectoriser | TF-IDF (1–2 ngrams) | Captures both individual words and short phrases |
| Classifier | Logistic Regression | Fast, interpretable, handles sparse features well |
| Class balance | `class_weight="balanced"` | Handles uneven clean/profane ratio |
| Test split | 80 / 20, stratified | Preserves class proportions in both splits |
| Accuracy | ~87.5% on held-out set | — |

### Polite Conversion Strategy

1. **Exact match** — normalised input matched against `profanity_polite_pairs.csv`
2. **Fuzzy match** — Jaccard word-overlap similarity ≥ 0.4 threshold
3. **Generic fallback** — `"I would appreciate a more respectful way of expressing that thought."`

---

## Database Schema

### `conversations`

| Column | Type | Notes |
|--------|------|-------|
| id | INTEGER PK | Auto-increment |
| original_text | VARCHAR | User input |
| converted_text | VARCHAR | Polite version (nullable) |
| is_profanity | BOOLEAN | ML classification result |
| created_at | DATETIME | Auto-set on insert |

### `profanity_words`

| Column | Type | Notes |
|--------|------|-------|
| id | INTEGER PK | Auto-increment |
| word | VARCHAR UNIQUE | Lower-cased profanity term |
| category | VARCHAR | `insult`, `curse`, `vulgar`, `slur`, etc. |
| severity | FLOAT | 0.0 (mild) – 1.0 (severe) |

---

## Example curl Session

```bash
# 1. Detect profanity
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "What a jerk you are"}'

# 2. Clean sentence
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I appreciate your hard work"}'

# 3. View history
curl -s http://127.0.0.1:8000/history

# 4. Add a word
curl -s -X POST http://127.0.0.1:8000/profanity-words \
  -H "Content-Type: application/json" \
  -d '{"word": "creep", "category": "insult", "severity": 0.6}'
```
