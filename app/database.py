# app/database.py
# Database configuration and session management using SQLAlchemy

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# SQLite database URL — stored in the project root
SQLALCHEMY_DATABASE_URL = "sqlite:///./profanity_detector.db"

# Create the SQLAlchemy engine
# check_same_thread=False is needed for SQLite to allow multi-threaded access (FastAPI uses threads)
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False}
)

# SessionLocal is a factory that creates new database sessions
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for all SQLAlchemy ORM models
Base = declarative_base()


def get_db():
    """
    Dependency that provides a database session to route handlers.
    Ensures the session is always closed after the request finishes.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
