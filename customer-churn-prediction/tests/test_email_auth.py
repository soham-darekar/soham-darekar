import hashlib
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from argon2 import PasswordHasher

from src.auth import (
    AuthenticationError,
    authenticate_user,
    register_user,
    request_password_reset_otp,
    reset_password_with_otp,
    send_registration_otp,
    verify_registration_otp,
)
from src.database import initialize_database
from src.email_service import EmailServiceError, send_otp_email


TEST_TIME = 1_700_000_000
TEST_ENVIRONMENT = {
    "OTP_HASH_SECRET": "test-otp-secret-" + ("x" * 48),
    "SMTP_HOST": "smtp.example.test",
    "SMTP_USERNAME": "test@example.test",
    "SMTP_PASSWORD": "test-smtp-password",
    "SMTP_FROM_EMAIL": "test@example.test",
}


class EmailAuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "users.sqlite3"
        initialize_database(self.database_path)
        self.sent = []
        self.environment_patcher = patch.dict(os.environ, TEST_ENVIRONMENT)
        self.environment_patcher.start()
        self.mailer_patcher = patch(
            "src.auth.send_otp_email", side_effect=self._capture_email
        )
        self.mailer_patcher.start()

    def tearDown(self):
        self.mailer_patcher.stop()
        self.environment_patcher.stop()
        self.temporary_directory.cleanup()

    def _capture_email(self, email, otp, purpose, name=""):
        self.sent.append(
            {"email": email, "otp": otp, "purpose": purpose, "name": name}
        )

    def _register_pending(self):
        return register_user(
            "customer_1",
            "customer@example.com",
            "StrongPassword123",
            database_path=self.database_path,
            name="Casey Customer",
        )

    def _register_verified(self):
        user = self._register_pending()
        send_registration_otp(
            user["email"], database_path=self.database_path, now=TEST_TIME
        )
        verify_registration_otp(
            user["email"],
            self.sent[-1]["otp"],
            database_path=self.database_path,
            now=TEST_TIME + 1,
        )
        return user

    def test_registration_stays_inactive_until_otp_then_login_works(self):
        user = self._register_pending()
        with self.assertRaisesRegex(AuthenticationError, "Verify your email"):
            authenticate_user(
                user["email"],
                "StrongPassword123",
                database_path=self.database_path,
            )

        send_registration_otp(
            user["email"], database_path=self.database_path, now=TEST_TIME
        )
        otp = self.sent[-1]["otp"]
        connection = sqlite3.connect(self.database_path)
        row = connection.execute(
            """
            SELECT u.password_hash, u.password_scheme, u.email_verified, o.otp_hash
            FROM users u JOIN email_otps o ON o.user_id = u.id
            WHERE u.id = ?
            """,
            (user["id"],),
        ).fetchone()
        connection.close()

        self.assertEqual(row[1], "argon2id")
        self.assertEqual(row[2], 0)
        self.assertNotEqual(row[0], "StrongPassword123")
        self.assertNotEqual(row[3], otp)
        self.assertEqual(len(row[3]), 64)

        verified = verify_registration_otp(
            user["email"],
            otp,
            database_path=self.database_path,
            now=TEST_TIME + 120,
        )
        authenticated = authenticate_user(
            user["email"],
            "StrongPassword123",
            database_path=self.database_path,
        )

        self.assertEqual(verified["id"], user["id"])
        self.assertEqual(authenticated["name"], "Casey Customer")
        self.assertEqual(authenticated["id"], user["id"])

    def test_otp_expiration_and_attempt_limit(self):
        user = self._register_pending()
        send_registration_otp(
            user["email"], database_path=self.database_path, now=TEST_TIME
        )
        with self.assertRaisesRegex(AuthenticationError, "expired"):
            verify_registration_otp(
                user["email"],
                self.sent[-1]["otp"],
                database_path=self.database_path,
                now=TEST_TIME + 300,
            )

        with patch("src.auth.generate_otp", return_value="246810"):
            send_registration_otp(
                user["email"], database_path=self.database_path, now=TEST_TIME + 60
            )
        real_otp = self.sent[-1]["otp"]
        for _ in range(5):
            with self.assertRaises(AuthenticationError):
                verify_registration_otp(
                    user["email"],
                    "000000",
                    database_path=self.database_path,
                    now=TEST_TIME + 61,
                )
        with self.assertRaisesRegex(AuthenticationError, "Too many"):
            verify_registration_otp(
                user["email"],
                real_otp,
                database_path=self.database_path,
                now=TEST_TIME + 62,
            )

    def test_resend_obeys_cooldown_and_replaces_previous_code(self):
        user = self._register_pending()
        with patch(
            "src.auth.generate_otp",
            side_effect=["012345", "654321", "987654"],
        ):
            send_registration_otp(
                user["email"], database_path=self.database_path, now=TEST_TIME
            )
            with self.assertRaisesRegex(AuthenticationError, "Wait"):
                send_registration_otp(
                    user["email"],
                    database_path=self.database_path,
                    now=TEST_TIME + 59,
                )
            send_registration_otp(
                user["email"],
                database_path=self.database_path,
                now=TEST_TIME + 60,
            )

        with self.assertRaisesRegex(AuthenticationError, "incorrect"):
            verify_registration_otp(
                user["email"],
                "012345",
                database_path=self.database_path,
                now=TEST_TIME + 61,
            )
        verify_registration_otp(
            user["email"],
            "987654",
            database_path=self.database_path,
            now=TEST_TIME + 62,
        )

    def test_password_reset_uses_email_code_and_invalidates_old_password(self):
        user = self._register_verified()
        self.assertTrue(
            request_password_reset_otp(
                user["email"], database_path=self.database_path, now=TEST_TIME + 60
            )
        )
        reset_otp = self.sent[-1]["otp"]
        reset_password_with_otp(
            user["email"],
            reset_otp,
            "NewStrongPassword456",
            database_path=self.database_path,
            now=TEST_TIME + 61,
        )

        with self.assertRaisesRegex(AuthenticationError, "incorrect"):
            authenticate_user(
                user["email"],
                "StrongPassword123",
                database_path=self.database_path,
            )
        self.assertEqual(
            authenticate_user(
                user["email"],
                "NewStrongPassword456",
                database_path=self.database_path,
            )["id"],
            user["id"],
        )

    def test_password_reset_does_not_send_to_unknown_addresses(self):
        self.assertFalse(
            request_password_reset_otp(
                "nobody@example.com", database_path=self.database_path
            )
        )
        self.assertEqual(self.sent, [])


class EmailDeliveryTests(unittest.TestCase):
    def test_smtp_uses_tls_and_places_code_only_in_email(self):
        with (
            patch.dict(os.environ, TEST_ENVIRONMENT),
            patch("src.email_service.smtplib.SMTP") as smtp_factory,
        ):
            server = smtp_factory.return_value.__enter__.return_value
            send_otp_email(
                "customer@example.com",
                "012345",
                "registration",
                "Casey Customer",
            )

        smtp_factory.assert_called_once()
        server.starttls.assert_called_once()
        server.login.assert_called_once_with(
            TEST_ENVIRONMENT["SMTP_USERNAME"],
            TEST_ENVIRONMENT["SMTP_PASSWORD"],
        )
        sent_message = server.send_message.call_args.args[0]
        self.assertIn("012345", sent_message.get_content())
        self.assertNotIn("012345", sent_message["Subject"])

    def test_smtp_failure_does_not_expose_otp_or_credentials(self):
        with (
            patch.dict(os.environ, TEST_ENVIRONMENT),
            patch("src.email_service.smtplib.SMTP") as smtp_factory,
        ):
            server = smtp_factory.return_value.__enter__.return_value
            server.starttls.side_effect = OSError("private transport details")
            with self.assertRaises(EmailServiceError) as error:
                send_otp_email(
                    "customer@example.com",
                    "765432",
                    "password_reset",
                )

        self.assertNotIn("765432", str(error.exception))
        self.assertNotIn(TEST_ENVIRONMENT["SMTP_PASSWORD"], str(error.exception))
        self.assertNotIn("private transport details", str(error.exception))


class LegacyAccountMigrationTests(unittest.TestCase):
    def test_existing_pbkdf2_account_remains_verified_and_upgrades_on_login(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "legacy.sqlite3"
            salt = b"existing-user-salt"
            password = "LegacyPassword123"
            digest = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), salt, 1_000
            ).hex()
            connection = sqlite3.connect(database_path)
            connection.execute(
                """
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    password_iterations INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            connection.execute(
                """
                INSERT INTO users
                    (username, email, password_hash, password_salt, password_iterations)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "legacy_user",
                    "legacy@example.com",
                    digest,
                    salt.hex(),
                    1_000,
                ),
            )
            connection.commit()
            connection.close()

            initialize_database(database_path)
            authenticated = authenticate_user(
                "legacy_user", password, database_path=database_path
            )
            connection = sqlite3.connect(database_path)
            password_hash, scheme, verified = connection.execute(
                """
                SELECT password_hash, password_scheme, email_verified
                FROM users WHERE id = ?
                """,
                (authenticated["id"],),
            ).fetchone()
            connection.close()

        self.assertEqual(scheme, "argon2id")
        self.assertEqual(verified, 1)
        self.assertTrue(PasswordHasher().verify(password_hash, password))


if __name__ == "__main__":
    unittest.main()
