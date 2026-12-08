import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.auth import (
    AuthenticationError,
    authenticate_user,
    register_user,
    send_registration_otp,
    verify_registration_otp,
)
from src.data_processing import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    DatasetValidationError,
    load_csv_upload,
    prepare_evaluation_data,
    prepare_prediction_data,
)
from src.database import initialize_database
from src.modeling import evaluate_labeled_customers, predict_customers, train_models


def sample_frame(size=40, include_target=True):
    rows = []
    for index in range(size):
        row = {
            "customerID": f"C{index:04d}",
            "SeniorCitizen": index % 2,
            "tenure": (index % 72) + 1,
            "MonthlyCharges": 30.0 + index,
            "TotalCharges": "" if index == 0 else str((30.0 + index) * (index % 72 + 1)),
        }
        row.update(
            {column: "Yes" if index % 2 else "No" for column in CATEGORICAL_FEATURES}
        )
        row["gender"] = "Female" if index % 2 else "Male"
        row["Contract"] = ["Month-to-month", "One year", "Two year"][index % 3]
        if include_target:
            row["Churn"] = "Yes" if index % 2 else "No"
        rows.append(row)
    return pd.DataFrame(rows)


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "users.sqlite3"
        initialize_database(self.database_path)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def register_verified_user(self, username, email, password):
        smtp_environment = {
            "OTP_HASH_SECRET": "test-otp-secret-" + ("x" * 48),
            "SMTP_HOST": "smtp.example.test",
            "SMTP_USERNAME": "test@example.test",
            "SMTP_PASSWORD": "test-smtp-password",
            "SMTP_FROM_EMAIL": "test@example.test",
        }
        with (
            patch.dict(os.environ, smtp_environment),
            patch("src.auth.send_otp_email") as send_email,
        ):
            user = register_user(
                username,
                email,
                password,
                database_path=self.database_path,
            )
            send_registration_otp(email, database_path=self.database_path)
            otp = send_email.call_args.args[1]
            verify_registration_otp(
                email,
                otp,
                database_path=self.database_path,
            )
        return user

    def test_password_is_hashed_and_login_accepts_email(self):
        user = self.register_verified_user(
            "customer_1",
            "customer@example.com",
            "StrongPassword123",
        )
        authenticated = authenticate_user(
            "customer@example.com",
            "StrongPassword123",
            database_path=self.database_path,
        )
        self.assertEqual(authenticated["id"], user["id"])
        self.assertNotIn("password", authenticated)

    def test_login_rejects_wrong_password(self):
        self.register_verified_user(
            "customer_2",
            "customer2@example.com",
            "StrongPassword123",
        )
        with self.assertRaises(AuthenticationError):
            authenticate_user("customer_2", "wrong", database_path=self.database_path)


class DatasetAndModelTests(unittest.TestCase):
    def test_csv_loader_rejects_non_csv_and_empty_payload(self):
        with self.assertRaises(DatasetValidationError):
            load_csv_upload(b"a,b\n1,2\n", "data.txt")
        with self.assertRaises(DatasetValidationError):
            load_csv_upload(b"", "data.csv")
        with self.assertRaisesRegex(DatasetValidationError, "upload limit"):
            load_csv_upload(b"a,b\n1,2\n", "data.csv", max_bytes=4)
        with self.assertRaisesRegex(DatasetValidationError, "Malformed CSV row"):
            load_csv_upload(b"a,b\n1,2,3\n", "malformed.csv")

    def test_prediction_validation_rejects_target_leakage(self):
        frame = sample_frame(include_target=True)
        with self.assertRaisesRegex(DatasetValidationError, "must not include Churn"):
            prepare_prediction_data(frame)

    def test_labeled_csv_is_evaluated_without_using_churn_as_a_feature(self):
        labelled = sample_frame()
        model = train_models(labelled)
        evaluation = evaluate_labeled_customers(model, labelled.head(10))

        self.assertNotIn("Churn", model["feature_columns"])
        self.assertEqual(
            set(evaluation["metrics"]),
            {"Accuracy", "Precision", "Recall", "F1-score"},
        )
        self.assertEqual(len(evaluation["confusion_matrix"]), 2)
        self.assertEqual(sum(map(sum, evaluation["confusion_matrix"])), 10)
        self.assertIn("Churn", evaluation["results"])
        self.assertIn("PredictedChurn", evaluation["results"])
        self.assertIn("ChurnProbability", evaluation["results"])

    def test_missing_feature_and_invalid_churn_labels_are_reported(self):
        incomplete = sample_frame(include_target=False).drop(columns=["tenure"])
        with self.assertRaisesRegex(DatasetValidationError, "Missing required columns: tenure"):
            prepare_prediction_data(incomplete)

        invalid_labels = sample_frame()
        invalid_labels.loc[0, "Churn"] = "Maybe"
        with self.assertRaisesRegex(DatasetValidationError, "Churn must contain only Yes or No"):
            prepare_evaluation_data(invalid_labels)

    def test_pipeline_trains_and_predicts_without_identifier_or_target_features(self):
        labelled = sample_frame()
        model = train_models(labelled)
        self.assertNotIn("Churn", model["feature_columns"])
        self.assertNotIn("customerID", model["feature_columns"])
        self.assertEqual(len(model["comparison"]), 2)
        self.assertIn("F1-score", model["metrics"])

        unlabelled = sample_frame(size=3, include_target=False)
        predictions, _ = predict_customers(model, unlabelled)
        self.assertEqual(len(predictions), 3)
        self.assertIn("PredictedChurn", predictions)
        self.assertIn("ChurnProbability", predictions)
        self.assertTrue(set(predictions["PredictedChurn"]).issubset({"Yes", "No"}))

        labelled_predictions, _ = predict_customers(model, labelled.head(3))
        self.assertIn("Churn", labelled_predictions)
        self.assertIn("PredictedChurn", labelled_predictions)
        self.assertNotIn("Churn", model["feature_columns"])

    def test_extra_columns_are_warned_and_removed_from_features(self):
        frame = sample_frame(include_target=False).assign(unused_field="not modeled")
        features, _normalized, warnings = prepare_prediction_data(frame)
        self.assertEqual(list(features.columns), list(FEATURE_COLUMNS))
        self.assertTrue(any("unused_field" in warning for warning in warnings))

    def test_numeric_feature_errors_are_explained(self):
        frame = sample_frame(include_target=False)
        frame["tenure"] = frame["tenure"].astype(object)
        frame.loc[0, "tenure"] = "not-a-number"
        with self.assertRaisesRegex(DatasetValidationError, "tenure"):
            prepare_prediction_data(frame)


if __name__ == "__main__":
    unittest.main()
