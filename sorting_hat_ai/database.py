"""SQLite persistence for Sorting Hat results and leaderboard."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from sorting_hat_ai.config import RESULTS_DB_PATH


def init_db(db_path: Path = RESULTS_DB_PATH) -> None:
    """Create the results table if it does not already exist."""

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sorting_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL,
                house TEXT NOT NULL,
                confidence REAL NOT NULL,
                courage REAL NOT NULL,
                curiosity REAL NOT NULL,
                ambition REAL NOT NULL,
                loyalty REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def save_result(
    student_name: str,
    house: str,
    confidence: float,
    personality_scores: dict[str, float],
    db_path: Path = RESULTS_DB_PATH,
) -> None:
    """Save a completed sorting ceremony to SQLite."""

    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sorting_results
            (student_name, house, confidence, courage, curiosity, ambition, loyalty, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_name.strip() or "Mysterious Student",
                house,
                float(confidence),
                float(personality_scores.get("courage", 0.0)),
                float(personality_scores.get("curiosity", 0.0)),
                float(personality_scores.get("ambition", 0.0)),
                float(personality_scores.get("loyalty", 0.0)),
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def leaderboard(limit: int = 25, db_path: Path = RESULTS_DB_PATH) -> pd.DataFrame:
    """Return the most recent students and their assigned houses."""

    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT student_name, house, ROUND(confidence * 100, 1) AS confidence_percent, created_at
            FROM sorting_results
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(limit,),
        )
