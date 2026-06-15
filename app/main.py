# app/main.py
# FastAPI application factory — wires together routers, lifespan events,
# database creation, and ML model loading.

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.database import engine, Base
from app.ml.predictor import predictor
from app.routers import predict_router, history_router, profanity_words_router
from app.services.profanity_word_service import seed_default_words
from app.database import SessionLocal


# ── Lifespan: startup & shutdown ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once at startup (before any requests are handled):
      1. Create all database tables defined by SQLAlchemy models.
      2. Seed the ProfanityWord table with default entries.
      3. Load the trained ML model and vectorizer from disk.
    """
    # 1. Create tables
    Base.metadata.create_all(bind=engine)
    print("[DB] Tables created / verified.")

    # 2. Seed profanity word dictionary
    db = SessionLocal()
    try:
        seed_default_words(db)
        print("[DB] Default profanity words seeded.")
    finally:
        db.close()

    # 3. Load ML model
    predictor.load()

    yield  # Application runs here

    # Shutdown hook (nothing to clean up for SQLite / in-process model)
    print("[App] Shutting down.")


# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Profanity Detection & Polite Conversion API",
        description=(
            "Classifies text as offensive or clean using a TF-IDF + Logistic Regression model, "
            "and converts offensive sentences into polite alternatives."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # Allow all origins for local development / school demo
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(predict_router)
    app.include_router(history_router)
    app.include_router(profanity_words_router)

    @app.get("/", tags=["Root"])
    def root():
        return {
            "message": "AI Profanity Detection API is running.",
            "docs": "/docs",
            "redoc": "/redoc",
        }

    return app


app = create_app()
