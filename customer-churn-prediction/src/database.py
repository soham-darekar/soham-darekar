import sqlite3
from pathlib import Path

from src.config import DATABASE_PATH


def connect(database_path=DATABASE_PATH):
    Path(database_path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(database_path=DATABASE_PATH):
    connection = connect(database_path)
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                password_iterations INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS prediction_activity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                total_count INTEGER NOT NULL,
                churn_count INTEGER NOT NULL,
                non_churn_count INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_activity_user_created
                ON prediction_activity(user_id, created_at DESC);
            """
        )
        connection.commit()
    finally:
        connection.close()


def create_user(username, email, password_hash, password_salt, iterations,
                database_path=DATABASE_PATH):
    connection = connect(database_path)
    try:
        cursor = connection.execute(
            """
            INSERT INTO users
                (username, email, password_hash, password_salt, password_iterations)
            VALUES (?, ?, ?, ?, ?)
            """,
            (username, email, password_hash, password_salt, iterations),
        )
        connection.commit()
        return cursor.lastrowid
    finally:
        connection.close()


def find_user(identifier, database_path=DATABASE_PATH):
    connection = connect(database_path)
    try:
        row = connection.execute(
            """
            SELECT id, username, email, password_hash, password_salt,
                   password_iterations
            FROM users
            WHERE username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE
            """,
            (identifier, identifier),
        ).fetchone()
        return dict(row) if row else None
    finally:
        connection.close()


def record_prediction_activity(user_id, total_count, churn_count,
                               database_path=DATABASE_PATH):
    connection = connect(database_path)
    try:
        connection.execute(
            """
            INSERT INTO prediction_activity
                (user_id, total_count, churn_count, non_churn_count)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, total_count, churn_count, total_count - churn_count),
        )
        connection.commit()
    finally:
        connection.close()


def get_activity_summary(user_id, database_path=DATABASE_PATH):
    connection = connect(database_path)
    try:
        row = connection.execute(
            """
            SELECT COALESCE(SUM(total_count), 0) AS total_count,
                   COALESCE(SUM(churn_count), 0) AS churn_count,
                   COALESCE(SUM(non_churn_count), 0) AS non_churn_count
            FROM prediction_activity
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
        return dict(row)
    finally:
        connection.close()


def get_recent_activity(user_id, limit=8, database_path=DATABASE_PATH):
    connection = connect(database_path)
    try:
        rows = connection.execute(
            """
            SELECT total_count, churn_count, non_churn_count, created_at
            FROM prediction_activity
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()
