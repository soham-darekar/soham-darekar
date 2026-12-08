import hashlib
import hmac
import os
import secrets
import smtplib
import ssl
from email.message import EmailMessage

from dotenv import load_dotenv

from src.config import PROJECT_ROOT


OTP_PURPOSES = {"registration", "password_reset"}
load_dotenv(PROJECT_ROOT / ".env", override=False)


class EmailServiceError(ValueError):
    """An expected email delivery or OTP configuration error."""


def _otp_secret():
    secret = os.environ.get("OTP_HASH_SECRET", "")
    if len(secret.encode("utf-8")) < 32:
        raise EmailServiceError(
            "OTP_HASH_SECRET must be configured with at least 32 characters."
        )
    return secret.encode("utf-8")


def generate_otp():
    return f"{secrets.randbelow(1_000_000):06d}"


def hash_otp(user_id, purpose, otp):
    if purpose not in OTP_PURPOSES:
        raise ValueError("Unsupported email OTP purpose.")
    message = f"{int(user_id)}:{purpose}:{otp}".encode("utf-8")
    return hmac.new(_otp_secret(), message, hashlib.sha256).hexdigest()


def _smtp_configuration():
    host = os.environ.get("SMTP_HOST", "").strip()
    username = os.environ.get("SMTP_USERNAME", "").strip()
    password = os.environ.get("SMTP_PASSWORD", "")
    use_ssl = os.environ.get("SMTP_USE_SSL", "false").strip().casefold() in {
        "1",
        "true",
        "yes",
    }
    default_port = "465" if use_ssl else "587"
    try:
        port = int(os.environ.get("SMTP_PORT", default_port))
    except ValueError as exc:
        raise EmailServiceError("SMTP_PORT must be a valid port number.") from exc
    sender = os.environ.get("SMTP_FROM_EMAIL", username).strip()
    if not host or not username or not password or not sender:
        raise EmailServiceError(
            "Configure SMTP_HOST, SMTP_USERNAME, SMTP_PASSWORD, and SMTP_FROM_EMAIL."
        )
    if port < 1 or port > 65535:
        raise EmailServiceError("SMTP_PORT must be between 1 and 65535.")
    if any(character in sender for character in "\r\n"):
        raise EmailServiceError("SMTP_FROM_EMAIL is invalid.")
    return {
        "host": host,
        "port": port,
        "username": username,
        "password": password,
        "sender": sender,
        "use_ssl": use_ssl,
    }


def validate_email_configuration():
    _otp_secret()
    _smtp_configuration()


def send_otp_email(recipient, otp, purpose, name=""):
    configuration = _smtp_configuration()
    if purpose == "registration":
        subject = "Verify your Customer Churn account"
        action = "verify your email address"
    elif purpose == "password_reset":
        subject = "Reset your Customer Churn password"
        action = "reset your password"
    else:
        raise ValueError("Unsupported email OTP purpose.")

    greeting = f"Hello {name.strip()}," if name.strip() else "Hello,"
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = configuration["sender"]
    message["To"] = recipient
    message.set_content(
        f"{greeting}\n\n"
        f"Use this one-time code to {action}:\n\n"
        f"{otp}\n\n"
        "This code expires in 5 minutes. If you did not request it, you can "
        "ignore this email.\n"
    )

    try:
        context = ssl.create_default_context()
        if configuration["use_ssl"]:
            with smtplib.SMTP_SSL(
                configuration["host"],
                configuration["port"],
                timeout=15,
                context=context,
            ) as server:
                server.login(configuration["username"], configuration["password"])
                server.send_message(message)
        else:
            with smtplib.SMTP(
                configuration["host"],
                configuration["port"],
                timeout=15,
            ) as server:
                server.ehlo()
                server.starttls(context=context)
                server.ehlo()
                server.login(configuration["username"], configuration["password"])
                server.send_message(message)
    except (OSError, smtplib.SMTPException, ValueError) as exc:
        raise EmailServiceError(
            "Unable to send the email. Check SMTP settings and try again."
        ) from exc
