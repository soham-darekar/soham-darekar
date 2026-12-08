import json
import socket
import unittest
from io import BytesIO
from unittest.mock import MagicMock, Mock, patch

import pandas as pd
import requests
from sqlalchemy.engine import URL

from src.data_connectors import (
    DataSourceError,
    build_database_url,
    data_quality_report,
    fetch_rest_dataset,
    load_uploaded_dataset,
    load_database_table,
    test_database_connection,
    validate_read_only_query,
)
from src.data_processing import (
    CATEGORICAL_FEATURES,
    DatasetValidationError,
    apply_column_mapping,
    auto_map_columns,
    prepare_prediction_data,
)
from src.modeling import predict_customers, train_models


def telco_frame(size=40):
    rows = []
    for index in range(size):
        row = {
            "customerID": f"TEST-{index:04d}",
            "SeniorCitizen": index % 2,
            "tenure": (index % 36) + 1,
            "MonthlyCharges": 25.0 + index,
            "TotalCharges": str((25.0 + index) * (index % 36 + 1)),
        }
        row.update(
            {
                column: "Yes" if index % 2 else "No"
                for column in CATEGORICAL_FEATURES
            }
        )
        row["gender"] = "Female" if index % 2 else "Male"
        row["Contract"] = ["Month-to-month", "One year", "Two year"][index % 3]
        row["Churn"] = "Yes" if index % 2 else "No"
        rows.append(row)
    return pd.DataFrame(rows)


class FileSourceTests(unittest.TestCase):
    def test_csv_and_excel_are_loaded_with_previewable_rows(self):
        source = pd.DataFrame(
            {"monthly_charges": [42.5, 65.0], "tenure_months": [4, 18]}
        )
        csv_payload = source.to_csv(index=False).encode("utf-8")
        excel_buffer = BytesIO()
        source.to_excel(excel_buffer, index=False)

        csv_frame = load_uploaded_dataset(csv_payload, "customers.csv")
        excel_frame = load_uploaded_dataset(excel_buffer.getvalue(), "customers.xlsx")

        pd.testing.assert_frame_equal(csv_frame, source)
        pd.testing.assert_frame_equal(excel_frame, source)

    def test_corrupted_excel_and_unsupported_workbooks_are_reported(self):
        with self.assertRaisesRegex(DataSourceError, "corrupted"):
            load_uploaded_dataset(b"not an xlsx archive", "customers.xlsx")
        with self.assertRaisesRegex(DataSourceError, r"\.csv"):
            load_uploaded_dataset(b"a,b\n1,2\n", "customers.xls")

    def test_quality_report_counts_missing_and_duplicate_rows(self):
        frame = pd.DataFrame({"value": [1, 1, None], "group": ["A", "A", "B"]})

        report = data_quality_report(frame)

        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["columns"], 2)
        self.assertEqual(report["missing_cells"], 1)
        self.assertEqual(report["duplicate_rows"], 1)
        self.assertEqual(report["quality_score"], 75.0)
        self.assertEqual(report["missing_by_column"], {"value": 1})


class FeatureMappingTests(unittest.TestCase):
    def test_aliases_map_to_model_features_and_use_existing_pipeline(self):
        original = telco_frame()
        model = train_models(original)
        source = original.rename(
            columns={
                "tenure": "tenure_months",
                "MonthlyCharges": "monthly_charges",
                "SeniorCitizen": "senior_citizen",
            }
        )

        mapping = auto_map_columns(source)
        normalized = apply_column_mapping(source, mapping)
        predictions, _ = predict_customers(model, normalized)

        self.assertIn("tenure", normalized)
        self.assertIn("MonthlyCharges", normalized)
        self.assertIn("SeniorCitizen", normalized)
        self.assertEqual(len(predictions), len(source))
        self.assertNotIn("Churn", model["feature_columns"])

    def test_incomplete_or_duplicate_mappings_fail_explicitly(self):
        frame = pd.DataFrame({"tenure_months": [2], "tenure": [3]})
        with self.assertRaisesRegex(DatasetValidationError, "duplicate target"):
            apply_column_mapping(frame, {"tenure": "tenure_months"})

        incomplete = pd.DataFrame({"monthly_charges": [50]})
        normalized = apply_column_mapping(
            incomplete,
            auto_map_columns(incomplete),
        )
        with self.assertRaisesRegex(DatasetValidationError, "Missing required columns"):
            prepare_prediction_data(normalized)


class DatabaseSourceTests(unittest.TestCase):
    def test_database_urls_use_expected_drivers_and_hide_password(self):
        for database_type, driver, port in (
            ("MySQL", "mysql+pymysql", 3306),
            ("PostgreSQL", "postgresql+pg8000", 5432),
        ):
            url = build_database_url(
                {
                    "database_type": database_type,
                    "host": "db.example.test",
                    "port": port,
                    "username": "analytics",
                    "password": "never-display-this",
                },
                "customers",
            )
            self.assertIsInstance(url, URL)
            self.assertEqual(url.drivername, driver)
            self.assertNotIn(
                "never-display-this",
                url.render_as_string(hide_password=True),
            )

    def test_connection_test_lists_databases_and_disposes_engine(self):
        database_connection = MagicMock()
        database_connection.execute.side_effect = [
            None,
            [("customer_data",), ("analytics",)],
        ]
        context = MagicMock()
        context.__enter__.return_value = database_connection
        engine = MagicMock()
        engine.connect.return_value = context

        with patch(
            "src.data_connectors._open_database_engine",
            return_value=(engine, "mysql"),
        ):
            databases = test_database_connection({"database_type": "MySQL"})

        self.assertEqual(databases, ["analytics", "customer_data"])
        engine.dispose.assert_called_once()

    def test_table_load_uses_inspected_table_and_bounded_result(self):
        result = MagicMock()
        result.fetchmany.return_value = [(7, 42.5)]
        result.keys.return_value = ["id", "MonthlyCharges"]
        database_connection = MagicMock()
        database_connection.execute.return_value = result
        context = MagicMock()
        context.__enter__.return_value = database_connection
        engine = MagicMock()
        engine.connect.return_value = context
        inspector = MagicMock()
        inspector.get_table_names.return_value = ["customers"]
        table_object = MagicMock()
        statement = MagicMock()
        statement.limit.return_value = statement

        with (
            patch(
                "src.data_connectors._open_database_engine",
                return_value=(engine, "mysql"),
            ),
            patch("src.data_connectors.inspect", return_value=inspector),
            patch("src.data_connectors.Table", return_value=table_object),
            patch("src.data_connectors.select", return_value=statement),
        ):
            frame = load_database_table(
                {"database_type": "MySQL"},
                "customer_data",
                None,
                "customers",
            )

        self.assertEqual(frame.to_dict(orient="records"), [{"id": 7, "MonthlyCharges": 42.5}])
        statement.limit.assert_called_once()
        engine.dispose.assert_called_once()

    def test_custom_sql_requires_single_bound_select_on_chosen_table(self):
        query, parameters = validate_read_only_query(
            "SELECT * FROM customers WHERE Contract = :contract",
            "PostgreSQL",
            "billing",
            "public",
            "customers",
            {"contract": "Month-to-month"},
        )
        self.assertIn("Contract = :contract", query)
        self.assertIn("LIMIT", query)
        self.assertEqual(parameters, {"contract": "Month-to-month"})

        for unsafe in (
            "DELETE FROM customers",
            "SELECT * FROM other_table WHERE Contract = :contract",
            "SELECT * FROM customers WHERE Contract = 'Month-to-month'",
            "SELECT * FROM customers; DROP TABLE customers",
            "SELECT LOWER(Contract) FROM customers",
            "SELECT * FROM customers FOR UPDATE",
            "SELECT * INTO exported_customers FROM customers",
        ):
            with self.subTest(query=unsafe):
                with self.assertRaises(DataSourceError):
                    validate_read_only_query(
                        unsafe,
                        "PostgreSQL",
                        "billing",
                        "public",
                        "customers",
                        {"contract": "Month-to-month"},
                    )


class RestSourceTests(unittest.TestCase):
    def test_json_api_uses_bearer_token_and_supports_nested_records(self):
        payload = {
            "data": {
                "customers": [
                    {"monthly_charges": 48, "tenure_months": 8},
                    {"monthly_charges": 72, "tenure_months": 20},
                ]
            }
        }
        response = Mock()
        response.status_code = 200
        response.headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(json.dumps(payload))),
        }
        response.iter_content.return_value = [json.dumps(payload).encode("utf-8")]
        response.close = Mock()
        address = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))

        with (
            patch("src.data_connectors.socket.getaddrinfo", return_value=[address]),
            patch("src.data_connectors.requests.get", return_value=response) as get,
        ):
            frame = fetch_rest_dataset(
                "https://api.example.test/v1/customers",
                "unit-test-token",
                records_path="data.customers",
            )

        self.assertEqual(len(frame), 2)
        self.assertIn("monthly_charges", frame)
        self.assertEqual(
            get.call_args.kwargs["headers"]["Authorization"],
            "Bearer unit-test-token",
        )
        self.assertNotIn("unit-test-token", frame.to_json())
        response.close.assert_called_once()

    def test_api_rejects_private_urls_redirects_and_timeouts(self):
        with self.assertRaisesRegex(DataSourceError, "Private"):
            fetch_rest_dataset("https://127.0.0.1/customers")

        address = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        redirect = Mock()
        redirect.status_code = 302
        redirect.headers = {"Content-Type": "application/json"}
        redirect.close = Mock()
        with (
            patch("src.data_connectors.socket.getaddrinfo", return_value=[address]),
            patch("src.data_connectors.requests.get", return_value=redirect) as get,
        ):
            with self.assertRaisesRegex(DataSourceError, "redirected"):
                fetch_rest_dataset("https://api.example.test/customers")
        self.assertFalse(get.call_args.kwargs["allow_redirects"])

        with (
            patch("src.data_connectors.socket.getaddrinfo", return_value=[address]),
            patch(
                "src.data_connectors.requests.get",
                side_effect=requests.Timeout,
            ),
        ):
            with self.assertRaisesRegex(DataSourceError, "timed out"):
                fetch_rest_dataset("https://api.example.test/customers")


if __name__ == "__main__":
    unittest.main()
