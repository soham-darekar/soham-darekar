import hashlib
import hmac
import re
import sqlite3
import time

import streamlit as st
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from src.database import (
    create_user,
    finalize_email_otp,
    find_user,
    store_email_otp,
    update_user_password,
)
from src.email_service import (
    EmailServiceError,
    generate_otp,
    hash_otp,
    send_otp_email,
    validate_email_configuration,
)


OTP_LIFETIME_SECONDS = 5 * 60
OTP_COOLDOWN_SECONDS = 60
OTP_WINDOW_SECONDS = 60 * 60
OTP_SEND_LIMIT_PER_HOUR = 5
OTP_MAX_ATTEMPTS = 5
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PASSWORD_HASHER = PasswordHasher()


class AuthenticationError(ValueError):
    """An expected registration, sign-in, or email-verification error."""


def hash_password(password):
    return PASSWORD_HASHER.hash(password)


def verify_password(
    password,
    salt,
    expected_hash,
    iterations,
    scheme="pbkdf2_sha256",
):
    if scheme == "argon2id":
        try:
            return PASSWORD_HASHER.verify(expected_hash, password)
        except (InvalidHashError, VerificationError, TypeError, ValueError):
            return False
    if scheme != "pbkdf2_sha256":
        return False
    try:
        salt_bytes = bytes.fromhex(salt)
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt_bytes, int(iterations)
        )
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(digest.hex(), expected_hash)


def _validate_registration(username, name, email, password):
    username = username.strip()
    name = name.strip()
    email = email.strip().casefold()
    if not USERNAME_PATTERN.fullmatch(username):
        raise AuthenticationError(
            "Username must be 3–30 characters and use letters, numbers, '.', '_' or '-'."
        )
    if not name or len(name) > 100 or any(ord(char) < 32 for char in name):
        raise AuthenticationError("Enter a name of 1–100 characters.")
    if not EMAIL_PATTERN.fullmatch(email):
        raise AuthenticationError("Enter a valid email address.")
    _validate_password(password)
    return username, name, email


def _validate_password(password):
    if len(password) < 10:
        raise AuthenticationError("Password must contain at least 10 characters.")
    if not any(char.islower() for char in password) or not any(
        char.isupper() for char in password
    ) or not any(char.isdigit() for char in password):
        raise AuthenticationError(
            "Password must include an uppercase letter, a lowercase letter, and a number."
        )


def _database_options(database_path):
    return {} if database_path is None else {"database_path": database_path}


def _get_user(identifier, database_path):
    return find_user(identifier, **_database_options(database_path))


def _otp_digest(user_id, purpose, otp):
    try:
        return hash_otp(user_id, purpose, otp)
    except EmailServiceError as exc:
        raise AuthenticationError(
            "Email verification is unavailable. Check the server configuration."
        ) from exc


def register_user(username, email, password, database_path=None, name=None):
    username, name, email = _validate_registration(
        username, name if name is not None else username, email, password
    )
    try:
        validate_email_configuration()
    except EmailServiceError as exc:
        raise AuthenticationError(str(exc)) from exc
    existing = _get_user(username, database_path)
    if existing and existing["username"].casefold() == username.casefold():
        raise AuthenticationError("That username is already registered.")
    existing = _get_user(email, database_path)
    if existing:
        raise AuthenticationError("That email address is already registered.")
    password_hash = hash_password(password)
    try:
        user_id = create_user(
            username,
            email,
            password_hash,
            "",
            0,
            name=name,
            password_scheme="argon2id",
            email_verified=False,
            **_database_options(database_path),
        )
    except sqlite3.IntegrityError as exc:
        existing = _get_user(username, database_path)
        if existing and existing["username"].casefold() == username.casefold():
            raise AuthenticationError("That username is already registered.") from exc
        raise AuthenticationError("That email address is already registered.") from exc
    return {
        "id": user_id,
        "username": username,
        "name": name,
        "email": email,
        "email_verified": False,
    }


def _issue_otp(user, purpose, database_path=None, now=None):
    try:
        validate_email_configuration()
        issued_at = int(time.time() if now is None else now)
        otp = generate_otp()
        otp_hash = hash_otp(user["id"], purpose, otp)
        retry_after = store_email_otp(
            user["id"],
            purpose,
            otp_hash,
            issued_at,
            issued_at + OTP_LIFETIME_SECONDS,
            OTP_COOLDOWN_SECONDS,
            OTP_WINDOW_SECONDS,
            OTP_SEND_LIMIT_PER_HOUR,
            **_database_options(database_path),
        )
        if retry_after:
            raise AuthenticationError(
                f"Wait {retry_after} seconds before requesting another code."
            )
        send_otp_email(user["email"], otp, purpose, user.get("name", ""))
    except EmailServiceError as exc:
        raise AuthenticationError(str(exc)) from exc


def send_registration_otp(email, database_path=None, now=None):
    normalized_email = email.strip().casefold()
    if not EMAIL_PATTERN.fullmatch(normalized_email):
        raise AuthenticationError("Enter a valid email address.")
    user = _get_user(normalized_email, database_path)
    if user is None or user["email_verified"]:
        return False
    _issue_otp(user, "registration", database_path, now)
    return True


def verify_registration_otp(email, otp, database_path=None, now=None):
    normalized_email = email.strip().casefold()
    if not EMAIL_PATTERN.fullmatch(normalized_email):
        raise AuthenticationError("The verification code is invalid or expired.")
    user = _get_user(normalized_email, database_path)
    if user is None or user["email_verified"]:
        raise AuthenticationError("The verification code is invalid or expired.")
    result = finalize_email_otp(
        user["id"],
        "registration",
        _otp_digest(user["id"], "registration", otp),
        int(time.time() if now is None else now),
        OTP_MAX_ATTEMPTS,
        **_database_options(database_path),
    )
    messages = {
        "missing": "Request a new verification code.",
        "expired": "The verification code expired. Request a new one.",
        "invalid": "The verification code is incorrect.",
        "locked": "Too many incorrect attempts. Request a new code.",
    }
    if result != "success":
        raise AuthenticationError(messages.get(result, "The verification code is invalid."))
    return {"id": user["id"], "email": user["email"]}


def request_password_reset_otp(email, database_path=None, now=None):
    normalized_email = email.strip().casefold()
    if not EMAIL_PATTERN.fullmatch(normalized_email):
        raise AuthenticationError("Enter a valid email address.")
    user = _get_user(normalized_email, database_path)
    if user is None or not user["email_verified"]:
        return False
    _issue_otp(user, "password_reset", database_path, now)
    return True


def reset_password_with_otp(email, otp, new_password, database_path=None, now=None):
    _validate_password(new_password)
    normalized_email = email.strip().casefold()
    if not EMAIL_PATTERN.fullmatch(normalized_email):
        raise AuthenticationError("The reset code is invalid or expired.")
    user = _get_user(normalized_email, database_path)
    if user is None or not user["email_verified"]:
        raise AuthenticationError("The reset code is invalid or expired.")
    result = finalize_email_otp(
        user["id"],
        "password_reset",
        _otp_digest(user["id"], "password_reset", otp),
        int(time.time() if now is None else now),
        OTP_MAX_ATTEMPTS,
        new_password_hash=hash_password(new_password),
        **_database_options(database_path),
    )
    if result != "success":
        raise AuthenticationError(
            "The reset code is invalid or expired. Request a new one if needed."
        )


def authenticate_user(identifier, password, database_path=None):
    user = _get_user(identifier.strip(), database_path)
    if user is None or not verify_password(
        password,
        user["password_salt"],
        user["password_hash"],
        user["password_iterations"],
        user["password_scheme"],
    ):
        raise AuthenticationError("Username/email or password is incorrect.")
    if not user["email_verified"]:
        raise AuthenticationError("Verify your email address before logging in.")

    if user["password_scheme"] != "argon2id" or PASSWORD_HASHER.check_needs_rehash(
        user["password_hash"]
    ):
        update_user_password(
            user["id"],
            hash_password(password),
            **_database_options(database_path),
        )
    return {
        "id": user["id"],
        "username": user["username"],
        "name": user["name"],
        "email": user["email"],
    }


def logout():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
