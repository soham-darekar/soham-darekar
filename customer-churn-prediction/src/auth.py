import hashlib
import hmac
import re
import secrets
import sqlite3

import streamlit as st

from src.database import create_user, find_user


PASSWORD_ITERATIONS = 600_000
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthenticationError(ValueError):
    """An expected registration or sign-in validation error."""


def hash_password(password, salt=None, iterations=PASSWORD_ITERATIONS):
    salt_bytes = bytes.fromhex(salt) if salt else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt_bytes, iterations
    )
    return salt_bytes.hex(), digest.hex()


def verify_password(password, salt, expected_hash, iterations):
    _, actual_hash = hash_password(password, salt, iterations)
    return hmac.compare_digest(actual_hash, expected_hash)


def register_user(username, email, password, database_path=None):
    username = username.strip()
    email = email.strip().lower()
    if not USERNAME_PATTERN.fullmatch(username):
        raise AuthenticationError(
            "Username must be 3–30 characters and use letters, numbers, '.', '_' or '-'."
        )
    if not EMAIL_PATTERN.fullmatch(email):
        raise AuthenticationError("Enter a valid email address.")
    if len(password) < 10:
        raise AuthenticationError("Password must contain at least 10 characters.")
    if not any(char.islower() for char in password) or not any(
        char.isupper() for char in password
    ) or not any(char.isdigit() for char in password):
        raise AuthenticationError(
            "Password must include an uppercase letter, a lowercase letter, and a number."
        )

    salt, password_hash = hash_password(password)
    try:
        if database_path is None:
            user_id = create_user(
                username, email, password_hash, salt, PASSWORD_ITERATIONS
            )
        else:
            user_id = create_user(
                username, email, password_hash, salt, PASSWORD_ITERATIONS,
                database_path=database_path,
            )
    except sqlite3.IntegrityError as exc:
        if database_path is None:
            existing = find_user(username)
        else:
            existing = find_user(username, database_path=database_path)
        if existing and existing["username"].casefold() == username.casefold():
            raise AuthenticationError("That username is already registered.") from exc
        raise AuthenticationError("That email address is already registered.") from exc
    return {"id": user_id, "username": username, "email": email}


def authenticate_user(identifier, password, database_path=None):
    if database_path is None:
        user = find_user(identifier.strip())
    else:
        user = find_user(identifier.strip(), database_path=database_path)
    if user is None or not verify_password(
        password,
        user["password_salt"],
        user["password_hash"],
        user["password_iterations"],
    ):
        raise AuthenticationError("Username/email or password is incorrect.")
    return {"id": user["id"], "username": user["username"], "email": user["email"]}


def logout():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
