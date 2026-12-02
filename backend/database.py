"""SQLite database models, engine initialization, and default account seeding."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DB_PATH = ARTIFACTS_DIR / "poi_recsys.db"
DATABASE_URL = os.environ.get("POI_RECSYS_DB_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    """Registered web application user."""

    __tablename__ = "users"

    user_id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(16), nullable=False, default="user")
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    logs = relationship("RecommendationLog", back_populates="owner", cascade="all, delete-orphan")
    preferences = relationship("PoiPreference", back_populates="owner", cascade="all, delete-orphan")


class RecommendationLog(Base):
    """Audit trail of recommendation runs initiated by users."""

    __tablename__ = "recommendation_logs"

    log_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    target_dataset_user_idx = Column(Integer, nullable=False)
    model_name = Column(String(32), nullable=False)
    decay_type = Column(String(24), nullable=False)
    decay_alpha = Column(Float, nullable=False)
    weight_geo = Column(Float, nullable=False)
    top_k = Column(Integer, nullable=False)
    anchor_lat = Column(Float, nullable=False)
    anchor_lon = Column(Float, nullable=False)
    pure_avg_dist = Column(Float, nullable=False)
    fused_avg_dist = Column(Float, nullable=False)
    result_json = Column(Text, nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)

    owner = relationship("User", back_populates="logs")


class PoiPreference(Base):
    """User-managed POI whitelist (favorite) and blacklist (blocked) rules."""

    __tablename__ = "poi_preferences"

    pref_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    poi_idx = Column(Integer, nullable=False)
    poi_name = Column(String(128), nullable=False)
    pref_type = Column(String(16), nullable=False)  # 'favorite' or 'blocked'
    note = Column(String(256), nullable=False, default="")
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    owner = relationship("User", back_populates="preferences")


def get_db():
    """FastAPI dependency providing a scoped database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create tables if missing and seed default demo/admin accounts."""
    from backend.auth import hash_password

    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        defaults = [
            ("demo", "Demo123!", "user"),
            ("admin", "Admin123!", "admin"),
        ]
        for uname, raw_pwd, role in defaults:
            existing = db.query(User).filter(User.username == uname).first()
            if existing is None:
                db.add(
                    User(
                        username=uname,
                        password_hash=hash_password(raw_pwd),
                        role=role,
                    )
                )
        db.commit()
    finally:
        db.close()
