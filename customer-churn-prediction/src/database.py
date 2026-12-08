import hmac
import math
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
                name TEXT NOT NULL DEFAULT '',
                password_scheme TEXT NOT NULL DEFAULT 'pbkdf2_sha256',
                email_verified INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS email_otps (
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                purpose TEXT NOT NULL CHECK (purpose IN ('registration', 'password_reset')),
                otp_hash TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                window_started_at INTEGER NOT NULL,
                send_count INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (user_id, purpose)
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
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(users)")
        }
        migrations = {
            "name": "ALTER TABLE users ADD COLUMN name TEXT NOT NULL DEFAULT ''",
            "password_scheme": (
                "ALTER TABLE users ADD COLUMN password_scheme "
                "TEXT NOT NULL DEFAULT 'pbkdf2_sha256'"
            ),
            "email_verified": (
                "ALTER TABLE users ADD COLUMN email_verified "
                "INTEGER NOT NULL DEFAULT 1"
            ),
        }
        for column, statement in migrations.items():
            if column not in columns:
                connection.execute(statement)
        connection.commit()
    finally:
        connection.close()


def create_user(
    username,
    email,
    password_hash,
    password_salt,
    iterations,
    database_path=DATABASE_PATH,
    *,
    name="",
    password_scheme="argon2id",
    email_verified=False,
):
    connection = connect(database_path)
    try:
        cursor = connection.execute(
            """
            INSERT INTO users
                (username, email, password_hash, password_salt, password_iterations,
                 name, password_scheme, email_verified)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                username,
                email,
                password_hash,
                password_salt,
                iterations,
                name,
                password_scheme,
                int(email_verified),
            ),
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
                   password_iterations, name, password_scheme, email_verified
            FROM users
            WHERE username = ? COLLATE NOCASE OR email = ? COLLATE NOCASE
            """,
            (identifier, identifier),
        ).fetchone()
        return dict(row) if row else None
    finally:
        connection.close()


def update_user_password(user_id, password_hash, database_path=DATABASE_PATH):
    connection = connect(database_path)
    try:
        connection.execute(
            """
            UPDATE users
            SET password_hash = ?, password_salt = '', password_iterations = 0,
                password_scheme = 'argon2id'
            WHERE id = ?
            """,
            (password_hash, user_id),
        )
        connection.commit()
    finally:
        connection.close()


def store_email_otp(
    user_id,
    purpose,
    otp_hash,
    now,
    expires_at,
    cooldown_seconds,
    window_seconds,
    hourly_send_limit,
    database_path=DATABASE_PATH,
):
    connection = connect(database_path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        previous = connection.execute(
            """
            SELECT created_at, window_started_at, send_count
            FROM email_otps
            WHERE user_id = ? AND purpose = ?
            """,
            (user_id, purpose),
        ).fetchone()
        if previous is None:
            window_started_at = now
            send_count = 0
        else:
            cooldown_remaining = cooldown_seconds - (now - previous["created_at"])
            if cooldown_remaining > 0:
                connection.rollback()
                return math.ceil(cooldown_remaining)
            if now - previous["window_started_at"] >= window_seconds:
                window_started_at = now
                send_count = 0
            else:
                window_started_at = previous["window_started_at"]
                send_count = previous["send_count"]
        if send_count >= hourly_send_limit:
            retry_after = window_started_at + window_seconds - now
            connection.rollback()
            return max(1, math.ceil(retry_after))

        connection.execute(
            """
            INSERT INTO email_otps
                (user_id, purpose, otp_hash, created_at, expires_at, attempts,
                 window_started_at, send_count)
            VALUES (?, ?, ?, ?, ?, 0, ?, ?)
            ON CONFLICT(user_id, purpose) DO UPDATE SET
                otp_hash = excluded.otp_hash,
                created_at = excluded.created_at,
                expires_at = excluded.expires_at,
                attempts = 0,
                window_started_at = excluded.window_started_at,
                send_count = excluded.send_count
            """,
            (
                user_id,
                purpose,
                otp_hash,
                now,
                expires_at,
                window_started_at,
                send_count + 1,
            ),
        )
        connection.commit()
        return 0
    finally:
        connection.close()


def finalize_email_otp(
    user_id,
    purpose,
    candidate_hash,
    now,
    max_attempts,
    new_password_hash=None,
    database_path=DATABASE_PATH,
):
    connection = connect(database_path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        record = connection.execute(
            """
            SELECT otp_hash, expires_at, attempts
            FROM email_otps
            WHERE user_id = ? AND purpose = ?
            """,
            (user_id, purpose),
        ).fetchone()
        if record is None:
            connection.rollback()
            return "missing"
        if now >= record["expires_at"]:
            connection.execute(
                "DELETE FROM email_otps WHERE user_id = ? AND purpose = ?",
                (user_id, purpose),
            )
            connection.commit()
            return "expired"
        if record["attempts"] >= max_attempts:
            connection.rollback()
            return "locked"
        if not hmac.compare_digest(record["otp_hash"], candidate_hash):
            attempts = record["attempts"] + 1
            connection.execute(
                """
                UPDATE email_otps SET attempts = ?
                WHERE user_id = ? AND purpose = ?
                """,
                (attempts, user_id, purpose),
            )
            connection.commit()
            return "locked" if attempts >= max_attempts else "invalid"

        if purpose == "registration":
            cursor = connection.execute(
                "UPDATE users SET email_verified = 1 WHERE id = ? AND email_verified = 0",
                (user_id,),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                return "missing"
        elif purpose == "password_reset":
            if not new_password_hash:
                connection.rollback()
                raise ValueError("A new password hash is required for password reset.")
            cursor = connection.execute(
                """
                UPDATE users
                SET password_hash = ?, password_salt = '', password_iterations = 0,
                    password_scheme = 'argon2id'
                WHERE id = ? AND email_verified = 1
                """,
                (new_password_hash, user_id),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                return "missing"
        else:
            connection.rollback()
            raise ValueError("Unsupported email OTP purpose.")

        connection.execute(
            "DELETE FROM email_otps WHERE user_id = ? AND purpose = ?",
            (user_id, purpose),
        )
        connection.commit()
        return "success"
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
