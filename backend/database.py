
import sqlite3
import json
from pathlib import Path
from datetime import datetime

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "truthlens.db"


# Connect to SQLite database
def get_connection():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# Create analysis history table
def init_db():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                language_code TEXT,
                language_name TEXT,
                model_score REAL,
                credible_score REAL,
                misinformation_score REAL,
                evidence TEXT,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

    finally:
        connection.close()


# Save an analysis result
def save_analysis(claim_text, result):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        language = result.get("language", {})
        evidence = result.get("evidence", [])

        cursor.execute("""
            INSERT INTO analysis_history (
                claim_text,
                prediction,
                language_code,
                language_name,
                model_score,
                credible_score,
                misinformation_score,
                evidence,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            claim_text,
            result.get("prediction"),
            language.get("language_code"),
            language.get("language_name"),
            result.get("confidence"),
            result.get("credible_probability"),
            result.get("misinformation_probability"),
            json.dumps(evidence, ensure_ascii=False),
            datetime.now().isoformat(timespec="seconds")
        ))

        connection.commit()

        return cursor.lastrowid

    finally:
        connection.close()


# Retrieve recent analysis history
def get_recent_analyses(limit=20):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT *
            FROM analysis_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))

        records = [dict(row) for row in cursor.fetchall()]

        for record in records:
            record["evidence"] = json.loads(
                record["evidence"] or "[]"
            )

        return records

    finally:
        connection.close()

def get_dashboard_stats():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        # Total number of analyzed claims
        cursor.execute("""
            SELECT COUNT(*) AS total
            FROM analysis_history
        """)
        total = cursor.fetchone()["total"]

        # Prediction distribution
        cursor.execute("""
            SELECT prediction, COUNT(*) AS count
            FROM analysis_history
            GROUP BY prediction
        """)
        prediction_counts = {
            row["prediction"]: row["count"]
            for row in cursor.fetchall()
        }

        # Language distribution
        cursor.execute("""
            SELECT language_name, COUNT(*) AS count
            FROM analysis_history
            GROUP BY language_name
            ORDER BY count DESC
        """)
        language_counts = {
            row["language_name"]: row["count"]
            for row in cursor.fetchall()
        }

        return {
            "total_analyses": total,
            "prediction_counts": prediction_counts,
            "language_counts": language_counts
        }

    finally:
        connection.close()
