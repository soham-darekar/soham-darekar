import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pandas as pd
from groq import APIError

from src.business_report import generate_business_report
from src.chatbot import (
    _validate_groq_answer,
    answer_question,
    build_dataset_facts,
    classify_intent,
)
from src.data_processing import CATEGORICAL_FEATURES
from src.explainability import explain_customer
from src.modeling import predict_customers, train_models
from src.retention import build_retention_table, recommendations_for_customer


def labelled_frame(size=40, include_target=True):
    rows = []
    for index in range(size):
        row = {
            "customerID": f"TEST-{index:04d}",
            "SeniorCitizen": index % 2,
            "tenure": (index % 72) + 1,
            "MonthlyCharges": 25.0 + index * 2,
            "TotalCharges": str((25.0 + index * 2) * (index % 72 + 1)),
        }
        row.update(
            {column: "Yes" if index % 2 else "No" for column in CATEGORICAL_FEATURES}
        )
        row["gender"] = "Female" if index % 2 else "Male"
        row["Contract"] = ["Month-to-month", "One year", "Two year"][index % 3]
        row["TechSupport"] = "No" if index % 2 else "Yes"
        row["OnlineSecurity"] = "No" if index % 2 else "Yes"
        row["PaymentMethod"] = (
            "Electronic check" if index % 2 else "Bank transfer (automatic)"
        )
        if include_target:
            row["Churn"] = "Yes" if index % 2 else "No"
        rows.append(row)
    return pd.DataFrame(rows)


class GroundedChatTests(unittest.TestCase):
    def test_churn_rate_answer_uses_uploaded_labels(self):
        frame = labelled_frame()
        answer, notice = answer_question(
            "What is the churn rate in this dataset?",
            frame,
            api_key="",
        )

        self.assertIsNone(notice)
        self.assertIn("50.0%", answer)
        self.assertIn("20 of 40 customers", answer)

    def test_chat_routes_f1_questions_to_saved_model_metrics(self):
        frame = labelled_frame()
        model = train_models(frame)
        answer, notice = answer_question(
            "What is the F1-score?",
            frame,
            model_bundle=model,
            api_key="",
        )

        self.assertIsNone(notice)
        self.assertIn("holdout metrics", answer)
        self.assertIn("F1-score:", answer)

    def test_groq_receives_only_allowlisted_intent_terms(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps({"intent": "contract_churn"})
                    )
                )
            ]
        )
        create = Mock(return_value=response)
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        )
        with patch("src.chatbot.Groq", return_value=client) as groq_factory:
            intent, notice = classify_intent(
                "Which contract has churn for private customer 8492-ABCD?",
                api_key="test-only-key",
            )

        sent_message = groq_factory.call_args.kwargs["api_key"]
        self.assertEqual(sent_message, "test-only-key")
        self.assertEqual(intent, "contract_churn")
        self.assertIsNone(notice)
        request = create.call_args.kwargs
        sent_terms = request["messages"][1]["content"]
        self.assertIn("contract", sent_terms)
        self.assertIn("churn", sent_terms)
        self.assertNotIn("8492", sent_terms)
        self.assertNotIn("private", sent_terms)

    def test_chat_uses_prior_turns_without_sending_customer_rows(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "answer": "Month-to-month contracts have a 50.0% churn rate.",
                                "fact_ids": ["contracts"],
                            }
                        )
                    )
                )
            ]
        )
        create = Mock(return_value=response)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        history = [
            {"role": "user", "content": "Which contract has the highest churn?"},
            {"role": "assistant", "content": "Month-to-month was highest at 50.0%."},
        ]

        with patch("src.chatbot.Groq", return_value=client):
            answer, notice = answer_question(
                "What about those customers?",
                labelled_frame(),
                api_key="test-only-key",
                history=history,
            )

        self.assertIsNone(notice)
        self.assertIn("Month-to-month", answer)
        request = create.call_args.kwargs
        self.assertIn("Which contract has the highest churn?", request["messages"][2]["content"])
        self.assertIn("Month-to-month was highest", request["messages"][2]["content"])
        self.assertNotIn("TEST-", request["messages"][1]["content"])

    def test_chat_answers_demographic_and_retention_questions_locally(self):
        frame = labelled_frame()

        demographics, _ = answer_question(
            "Which demographic groups have churn?",
            frame,
            api_key="",
        )
        recommendations, _ = answer_question(
            "How can we reduce churn?",
            frame,
            api_key="",
        )

        self.assertIn("gender:", demographics)
        self.assertIn("SeniorCitizen:", demographics)
        self.assertIn("Data-based retention suggestions:", recommendations)

    def test_chat_facts_identify_monthly_charge_and_tenure_metrics(self):
        facts = build_dataset_facts(labelled_frame())

        self.assertIn("monthly_charges_by_status", facts["fact_ids"])
        self.assertIn("tenure_by_status_months", facts["fact_ids"])

    def test_chat_accepts_numbers_in_tenure_range_labels(self):
        facts = build_dataset_facts(labelled_frame())
        response = json.dumps(
            {
                "answer": "The 0-12 months tenure segment has a 50.0% churn rate.",
                "fact_ids": ["tenure_segments"],
            }
        )

        answer = _validate_groq_answer(response, facts)

        self.assertIn("0-12 months", answer)

    def test_chat_rejects_ungrounded_numeric_claims_and_falls_back(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {"answer": "The churn rate is 99.9%.", "fact_ids": ["overall"]}
                        )
                    )
                )
            ]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=Mock(return_value=response))
            )
        )

        with patch("src.chatbot.Groq", return_value=client):
            answer, notice = answer_question(
                "What is the churn rate?",
                labelled_frame(),
                api_key="test-only-key",
            )

        self.assertIn("50.0%", answer)
        self.assertIn("could not be validated", notice)

    def test_chat_falls_back_when_groq_api_fails(self):
        failure = APIError(
            "temporary failure",
            httpx.Request("POST", "https://api.groq.com"),
            body=None,
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=Mock(side_effect=failure))
            )
        )

        with patch("src.chatbot.Groq", return_value=client):
            answer, notice = answer_question(
                "What is the churn rate?",
                labelled_frame(),
                api_key="test-only-key",
            )

        self.assertIn("50.0%", answer)
        self.assertIn("temporarily unavailable", notice)


class RetentionAndReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = labelled_frame()
        cls.model = train_models(cls.frame)
        cls.scored, _ = predict_customers(cls.model, cls.frame)

    def test_recommendations_reference_observed_customer_features(self):
        customer = self.frame.iloc[3]
        recommendations = recommendations_for_customer(customer, charge_threshold=40)

        self.assertTrue(any("monthly plan" in item for item in recommendations))
        self.assertTrue(any("onboarding" in item for item in recommendations))
        self.assertTrue(any("support-options" in item for item in recommendations))

    def test_retention_table_orders_customers_by_computed_probability(self):
        table = build_retention_table(self.frame, self.scored)

        self.assertEqual(len(table), len(self.frame))
        self.assertEqual(
            table["Risk score"].tolist(),
            sorted(table["Risk score"].tolist(), reverse=True),
        )
        self.assertTrue(set(table["Risk level"]).issubset({"High", "Medium", "Low"}))

    def test_shap_explanation_and_pdf_use_saved_model(self):
        explanation = explain_customer(
            self.model,
            self.frame,
            self.frame.index[0],
            sample_size=20,
            background_size=10,
        )
        self.assertFalse(explanation["global_importance"].empty)
        self.assertFalse(explanation["local_importance"].empty)
        self.assertNotIn("Churn", explanation["global_importance"]["Feature"].tolist())
        self.assertGreaterEqual(explanation["churn_probability"], 0)
        self.assertLessEqual(explanation["churn_probability"], 1)

        report = generate_business_report(
            self.frame,
            self.scored,
            self.model,
            explanation["global_importance"],
        )
        self.assertTrue(report.startswith(b"%PDF"))
        self.assertGreater(len(report), 1000)


if __name__ == "__main__":
    unittest.main()
