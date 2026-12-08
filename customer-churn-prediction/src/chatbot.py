import json
import os
import re

import pandas as pd
from groq import APIError, Groq
from dotenv import load_dotenv

from src.analytics import churn_status, dataset_profile, risk_counts
from src.config import PROJECT_ROOT
from src.data_processing import ID_COLUMN


load_dotenv(PROJECT_ROOT / ".env", override=False)


INTENTS = {
    "summary",
    "churn_rate",
    "contract_churn",
    "demographics",
    "monthly_charges",
    "tenure",
    "risk_segments",
    "customer_segments",
    "model_performance",
    "retention",
    "retention_recommendations",
    "unknown",
}
SAFE_TERMS = {
    "accuracy",
    "average",
    "bill",
    "charge",
    "charges",
    "churn",
    "contract",
    "count",
    "customer",
    "customers",
    "dataset",
    "f1",
    "high",
    "how",
    "many",
    "medium",
    "mean",
    "model",
    "monthly",
    "performance",
    "percentage",
    "percent",
    "precision",
    "rate",
    "recall",
    "recommend",
    "recommendations",
    "retain",
    "retention",
    "risk",
    "segment",
    "segments",
    "tenure",
    "total",
    "which",
    "why",
}
MIN_SEGMENT_SIZE = 10
PRIVATE_PATTERNS = (
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{4}-[A-Za-z0-9]{5}\b"),
    re.compile(r"\b(?:customer|account)\s*(?:id|number)\b", re.IGNORECASE),
    re.compile(r"\b(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b"),
    re.compile(r"\b(?:gsk|sk|ghp|github_pat)_[A-Za-z0-9_-]{12,}\b", re.IGNORECASE),
)
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?%?(?![A-Za-z])")


def _local_intent(question):
    terms = set(re.findall(r"[a-z]+", question.casefold()))
    if terms.intersection({"accuracy", "precision", "recall", "performance"}) or re.search(
        r"\bf[\s-]?1\b", question.casefold()
    ):
        return "model_performance"
    if terms.intersection(
        {"reduce", "improve", "recommend", "recommendations", "strategy", "strategies", "action"}
    ):
        return "retention_recommendations"
    if "contract" in terms:
        return "contract_churn"
    if terms.intersection({"gender", "demographic", "demographics", "senior", "partner", "dependent"}):
        return "demographics"
    if terms.intersection({"monthly", "charge", "charges", "bill"}):
        return "monthly_charges"
    if "tenure" in terms or "loyalty" in terms:
        return "tenure"
    if terms.intersection({"risk", "high", "medium", "low", "segment", "segments"}):
        return "risk_segments"
    if terms.intersection({"retention", "retain"}):
        return "retention"
    if "churn" in terms and terms.intersection({"rate", "percent", "percentage"}):
        return "churn_rate"
    if "churn" in terms:
        return "summary"
    if terms.intersection({"summary", "total", "customers", "customer", "dataset", "many"}):
        return "summary"
    return "unknown"


def _safe_intent_terms(question):
    return sorted(set(re.findall(r"[a-z]+", question.casefold())).intersection(SAFE_TERMS))


def classify_intent(question, api_key=None):
    local_intent = _local_intent(question)
    key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
    if not key:
        return local_intent, None

    terms = _safe_intent_terms(question)
    if not terms:
        return local_intent, None
    try:
        client = Groq(api_key=key, timeout=15.0, max_retries=1)
        completion = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Route the recognized, non-sensitive topic words to exactly one "
                        f"intent from {sorted(INTENTS)}. Return only a JSON object with "
                        'an "intent" string. Do not infer or produce statistics.'
                    ),
                },
                {"role": "user", "content": json.dumps({"recognized_terms": terms})},
            ],
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content
        intent = json.loads(content)["intent"]
        if intent in INTENTS:
            return intent, None
        return local_intent, "Groq returned an unsupported route; used local routing instead."
    except APIError:
        return local_intent, "Groq was unavailable; used local query routing instead."
    except (IndexError, KeyError, TypeError, json.JSONDecodeError):
        return local_intent, "Groq returned an unreadable route; used local routing instead."


def _percent(value):
    return f"{value:.1%}" if value is not None else "not available"


def _source_name(profile):
    return "actual uploaded labels" if profile["status_source"] == "actual" else "model predictions"


def groq_is_configured():
    return bool(os.getenv("GROQ_API_KEY"))


def _format_count(value):
    return f"{int(value):,}"


def _format_rate(value):
    return f"{float(value):.1%}" if value is not None else "not available"


def _format_money(value):
    return f"${float(value):,.2f}" if value is not None else "not available"


def _safe_segment_values(frame, column):
    values = frame[column]
    if column == "SeniorCitizen":
        numeric = pd.to_numeric(values, errors="coerce")
        return numeric.map(
            {0: "Not senior citizen", 0.0: "Not senior citizen", 1: "Senior citizen", 1.0: "Senior citizen"}
        ).fillna("Other/unknown")
    allowed = {
        "gender": {"Female", "Male"},
        "Partner": {"Yes", "No"},
        "Dependents": {"Yes", "No"},
        "Contract": {"Month-to-month", "One year", "Two year"},
    }.get(column, set())
    normalized = values.astype("string").str.strip()
    return normalized.where(normalized.isin(allowed), "Other/unknown").fillna("Other/unknown")


def _summarize_segments(segment_values, statuses):
    data = pd.DataFrame(
        {"segment": segment_values, "status": statuses}
    )
    data = data[data["status"].isin(["Yes", "No"])]
    rows = []
    suppressed = False
    for segment, group in data.groupby("segment", dropna=False):
        count = len(group)
        if count < MIN_SEGMENT_SIZE:
            suppressed = True
            continue
        churned = int(group["status"].eq("Yes").sum())
        rows.append(
            {
                "segment": str(segment),
                "customers": _format_count(count),
                "churned": _format_count(churned),
                "churn_rate": _format_rate(churned / count),
            }
        )
    rows.sort(
        key=lambda item: float(item["churn_rate"].rstrip("%")),
        reverse=True,
    )
    return rows, suppressed


def _tenure_segments(frame):
    if "tenure" not in frame.columns:
        return None
    tenure = pd.to_numeric(frame["tenure"], errors="coerce")
    return pd.cut(
        tenure,
        bins=[-1, 12, 24, 36, 48, 60, float("inf")],
        labels=["0-12 months", "13-24 months", "25-36 months", "37-48 months", "49-60 months", "61+ months"],
    )


def _monthly_charge_segments(frame):
    if "MonthlyCharges" not in frame.columns:
        return None
    charges = pd.to_numeric(frame["MonthlyCharges"], errors="coerce")
    if charges.nunique(dropna=True) < 2:
        return None
    quartiles = pd.qcut(charges, q=4, labels=False, duplicates="drop")
    return quartiles.map(
        {
            0: "Lowest monthly-charge quartile",
            1: "Second monthly-charge quartile",
            2: "Third monthly-charge quartile",
            3: "Highest monthly-charge quartile",
        }
    )


def build_dataset_facts(frame, scored=None, model_bundle=None):
    profile = dataset_profile(frame, scored)
    statuses = churn_status(frame, scored)
    source = (
        "actual uploaded Churn labels"
        if profile["status_source"] == "actual"
        else "saved-model predictions"
        if profile["status_source"] == "predicted"
        else "unavailable (no Churn labels or model predictions)"
    )
    facts = {
        "data_source": source,
        "overall": {
            "customer_rows": _format_count(profile["total_customers"]),
            "status_source": source,
            "churn_customers": (
                _format_count(profile["churn_count"])
                if profile["churn_count"] is not None
                else "not available"
            ),
            "non_churn_customers": (
                _format_count(profile["non_churn_count"])
                if profile["non_churn_count"] is not None
                else "not available"
            ),
            "churn_rate": _format_rate(profile["churn_rate"]),
            "retention_rate": (
                _format_rate(1 - profile["churn_rate"])
                if profile["churn_rate"] is not None
                else "not available"
            ),
            "average_monthly_charges": _format_money(
                profile["average_monthly_charges"]
            ),
            "average_tenure_months": (
                f"{profile['average_tenure']:.1f}"
                if profile["average_tenure"] is not None
                else "not available"
            ),
            "missing_cells": _format_count(profile["missing_cells"]),
            "duplicate_rows": _format_count(profile["duplicate_rows"]),
        },
        "contracts": [],
        "demographics": {},
        "tenure_segments": [],
        "monthly_charge_segments": [],
        "monthly_charges_by_status": {
            status: _format_money(value)
            for status, value in profile["monthly_charge_means"].items()
        },
        "tenure_by_status_months": {
            status: f"{value:.1f}"
            for status, value in profile["tenure_means"].items()
        },
        "risk_segments": [],
        "model_performance": {},
        "suppression_notice": (
            f"Groups with fewer than {MIN_SEGMENT_SIZE} rows are omitted from segment facts."
        ),
    }

    fact_ids = ["overall"]
    suppressed_groups = False
    if statuses is not None:
        if "Contract" in frame.columns:
            facts["contracts"], suppressed = _summarize_segments(
                _safe_segment_values(frame, "Contract"), statuses
            )
            suppressed_groups = suppressed_groups or suppressed
            fact_ids.append("contracts")

        for column in ("gender", "SeniorCitizen", "Partner", "Dependents"):
            if column not in frame.columns:
                continue
            groups, suppressed = _summarize_segments(
                _safe_segment_values(frame, column), statuses
            )
            facts["demographics"][column] = groups
            suppressed_groups = suppressed_groups or suppressed
            fact_ids.append(f"demographics_{column}")

        tenure_groups = _tenure_segments(frame)
        if tenure_groups is not None:
            facts["tenure_segments"], suppressed = _summarize_segments(
                tenure_groups.astype("string").fillna("Unknown"), statuses
            )
            suppressed_groups = suppressed_groups or suppressed
            fact_ids.append("tenure_segments")

        charge_groups = _monthly_charge_segments(frame)
        if charge_groups is not None:
            facts["monthly_charge_segments"], suppressed = _summarize_segments(
                charge_groups.astype("string").fillna("Unknown"), statuses
            )
            suppressed_groups = suppressed_groups or suppressed
            fact_ids.append("monthly_charge_segments")

    if scored is not None and "ChurnProbability" in scored.columns:
        for row in risk_counts(scored).to_dict(orient="records"):
            count = int(row["Customers"])
            facts["risk_segments"].append(
                {
                    "risk_level": row["Risk level"],
                    "customers": (
                        _format_count(count)
                        if count >= MIN_SEGMENT_SIZE
                        else "suppressed (fewer than 10)"
                    ),
                }
            )
        fact_ids.append("risk_segments")

    if model_bundle:
        facts["model_performance"] = {
            "selected_model": str(model_bundle.get("selected_model", "not available")),
            "holdout_metrics": {
                name: f"{float(value):.3f}"
                for name, value in model_bundle.get("metrics", {}).items()
            },
        }
        if facts["model_performance"]["holdout_metrics"]:
            fact_ids.append("model_performance")

    facts["retention_recommendations"] = _retention_recommendations(facts)
    if facts["retention_recommendations"]:
        fact_ids.append("retention_recommendations")
    if facts["monthly_charges_by_status"]:
        fact_ids.append("monthly_charges_by_status")
    if facts["tenure_by_status_months"]:
        fact_ids.append("tenure_by_status_months")
    facts["suppressed_small_groups"] = suppressed_groups
    facts["fact_ids"] = fact_ids
    return facts


def _rate_number(value):
    if value == "not available":
        return None
    return float(value.rstrip("%")) / 100


def _retention_recommendations(facts):
    overall_rate = _rate_number(facts["overall"]["churn_rate"])
    if overall_rate is None:
        return []

    candidates = []
    for group in facts["contracts"]:
        rate = _rate_number(group["churn_rate"])
        if rate is not None and rate > overall_rate:
            candidates.append(("contract", group, rate))
    for demographic, groups in facts["demographics"].items():
        for group in groups:
            rate = _rate_number(group["churn_rate"])
            if rate is not None and rate > overall_rate:
                candidates.append((demographic, group, rate))
    for group in facts["tenure_segments"]:
        rate = _rate_number(group["churn_rate"])
        if rate is not None and rate > overall_rate:
            candidates.append(("tenure", group, rate))

    candidates.sort(key=lambda item: item[2], reverse=True)
    recommendations = []
    for dimension, group, rate in candidates[:3]:
        recommendations.append(
            f"Prioritize a proactive service or plan review for the {group['segment']} "
            f"{dimension} segment: observed churn is {group['churn_rate']} among "
            f"{group['customers']} customers, versus an overall {_format_rate(overall_rate)}. "
            "This is an association in the uploaded data, not proof of cause."
        )

    charge_means = facts["monthly_charges_by_status"]
    if "Yes" in charge_means and "No" in charge_means:
        churn_charge = float(charge_means["Yes"].replace("$", "").replace(",", ""))
        retained_charge = float(charge_means["No"].replace("$", "").replace(",", ""))
        if churn_charge > retained_charge:
            recommendations.append(
                f"Review plan value and billing clarity: average monthly charges are "
                f"{charge_means['Yes']} for churn-labelled customers and "
                f"{charge_means['No']} for non-churn customers."
            )

    high_risk = next(
        (
            item["customers"]
            for item in facts["risk_segments"]
            if item["risk_level"] == "High"
        ),
        None,
    )
    if high_risk and high_risk != "suppressed (fewer than 10)":
        recommendations.append(
            f"Prioritize the model's high-risk segment for human-reviewed outreach; "
            f"{high_risk} customers are in that score band."
        )
    return recommendations


def _contains_private_lookup(text):
    lowered = text.casefold()
    if any(pattern.search(text) for pattern in PRIVATE_PATTERNS):
        return True
    if re.search(
        rf"\b{re.escape(ID_COLUMN.casefold())}\b|\bcustomer\s*id\b|"
        r"\baccount\s*number\b|\bcustomer\s+(?:#?\d+|named|called)\b",
        lowered,
    ):
        return True
    if re.search(
        r"\b(?:specific|named|name of|who is|what happened to)\s+"
        r"(?:the\s+|a\s+)?customer\b",
        lowered,
    ):
        return True
    return False


def _sanitize_for_groq(text):
    sanitized = str(text)
    for pattern in PRIVATE_PATTERNS:
        sanitized = pattern.sub("[redacted]", sanitized)
    sanitized = re.sub(r"\bcustomerid\b", "[redacted identifier]", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"\b\d{5,}\b", "[redacted number]", sanitized)
    sanitized = re.sub(r"```.*?```", "[code omitted]", sanitized, flags=re.DOTALL)
    return " ".join(sanitized.split())[:1000]


def _history_context(history):
    messages = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = str(item.get("content", ""))
        if not content or _contains_private_lookup(content):
            continue
        sanitized = _sanitize_for_groq(content)
        if sanitized:
            messages.append({"role": role, "content": sanitized})
    return messages[-12:]


def _number_tokens(text):
    value = str(text)
    tokens = set()
    for match in NUMBER_PATTERN.finditer(value):
        token = match.group()
        if (
            token.startswith("-")
            and match.start() > 0
            and value[match.start() - 1].isdigit()
        ):
            token = token[1:]
        tokens.add(token.replace(",", "").rstrip("%"))
    return tokens


def _validate_groq_answer(content, facts):
    response = json.loads(content)
    answer = response.get("answer")
    citations = response.get("fact_ids", [])
    if not isinstance(answer, str) or not answer.strip() or len(answer) > 3000:
        raise ValueError("The model returned an invalid answer.")
    if not isinstance(citations, list) or not set(citations).issubset(
        set(facts["fact_ids"])
    ):
        raise ValueError("The model cited an unsupported dataset fact.")
    answer_numbers = _number_tokens(answer)
    allowed_numbers = _number_tokens(json.dumps(facts, ensure_ascii=False))
    if not answer_numbers.issubset(allowed_numbers):
        raise ValueError("The model included a number absent from computed dataset facts.")
    if answer_numbers and not citations:
        raise ValueError("The model returned uncited numeric claims.")
    if any(pattern.search(answer) for pattern in PRIVATE_PATTERNS):
        raise ValueError("The model returned a customer identifier or private value.")
    return answer.strip()


def _local_grounded_answer(question, frame, scored=None, model_bundle=None):
    intent = _local_intent(question)
    if intent == "demographics":
        facts = build_dataset_facts(frame, scored, model_bundle)
        sections = []
        for dimension, groups in facts["demographics"].items():
            if groups:
                sections.append(
                    dimension + ": "
                    + "; ".join(
                        f"{row['segment']} {row['churn_rate']} "
                        f"({row['churned']}/{row['customers']})"
                        for row in groups
                    )
                )
        return (
            "Demographic churn breakdowns: " + ". ".join(sections)
            if sections
            else "Demographic churn breakdowns are not available."
        )
    if intent == "customer_segments":
        facts = build_dataset_facts(frame, scored, model_bundle)
        segments = facts["risk_segments"]
        if segments:
            return "Model risk segments: " + "; ".join(
                f"{row['risk_level']}: {row['customers']}" for row in segments
            ) + "."
        return (
            "Risk segments require a trained model that provides churn probabilities."
        )
    if intent == "retention":
        return answer_grounded_question(intent, frame, scored, model_bundle)
    if intent == "retention_recommendations":
        facts = build_dataset_facts(frame, scored, model_bundle)
        if facts["retention_recommendations"]:
            return "Data-based retention suggestions: " + " ".join(
                facts["retention_recommendations"]
            )
        return (
            "There are not enough labelled or predicted churn statistics to derive "
            "retention suggestions."
        )
    return answer_grounded_question(intent, frame, scored, model_bundle)


def answer_grounded_question(intent, frame, scored=None, model_bundle=None):
    profile = dataset_profile(frame, scored)
    source = _source_name(profile)
    if intent == "summary":
        answer = (
            f"The uploaded dataset contains {profile['total_customers']:,} customer rows, "
            f"{profile['missing_cells']:,} missing cells, and "
            f"{profile['duplicate_rows']:,} duplicate rows."
        )
        if profile["churn_rate"] is not None:
            answer += (
                f" Using {source}, {profile['churn_count']:,} are marked as churn "
                f"({_percent(profile['churn_rate'])}) and "
                f"{profile['non_churn_count']:,} are marked as non-churn."
            )
        else:
            answer += " No labelled or predicted churn result is available for this dataset."
        return answer

    if intent in {"churn_rate", "retention"}:
        if profile["churn_rate"] is None:
            return (
                "This dataset has no Churn labels and no available model predictions, so a "
                "churn or retention rate cannot be calculated."
            )
        if intent == "retention":
            return (
                f"Based on {source}, the non-churn share is "
                f"{_percent(1 - profile['churn_rate'])} "
                f"({profile['non_churn_count']:,} of "
                f"{profile['churn_count'] + profile['non_churn_count']:,} customers)."
            )
        return (
            f"Based on {source}, the churn rate is {_percent(profile['churn_rate'])} "
            f"({profile['churn_count']:,} of "
            f"{profile['churn_count'] + profile['non_churn_count']:,} customers)."
        )

    if intent == "contract_churn":
        if not profile["contract_churn"]:
            return "Contract-level churn cannot be calculated from the available dataset."
        breakdown = "; ".join(
            f"{row['contract']}: {_percent(row['churn_rate'])} "
            f"({row['churned']:,}/{row['customers']:,})"
            for row in profile["contract_churn"]
        )
        return f"Contract churn rates from {source}: {breakdown}."

    if intent == "monthly_charges":
        means = profile["monthly_charge_means"]
        if not means:
            return "MonthlyCharges values are not available in the uploaded dataset."
        details = "; ".join(
            f"{status}: {value:.2f}" for status, value in sorted(means.items())
        )
        return f"Average monthly charges by churn status from {source}: {details}."

    if intent == "tenure":
        means = profile["tenure_means"]
        if not means:
            return "Tenure values are not available in the uploaded dataset."
        details = "; ".join(
            f"{status}: {value:.1f} months" for status, value in sorted(means.items())
        )
        return f"Average tenure by churn status from {source}: {details}."

    if intent == "risk_segments":
        counts = profile["risk_counts"]
        if not counts:
            return (
                "Risk segments require a trained model that provides churn probabilities."
            )
        details = "; ".join(
            f"{row['Risk level']}: {row['Customers']:,}"
            for row in counts
        )
        return f"Model probability risk segments for these rows: {details}."

    if intent == "model_performance":
        metrics = model_bundle.get("metrics", {}) if model_bundle else {}
        if not metrics:
            return "No saved model performance metrics are available for this account."
        details = "; ".join(
            f"{name}: {float(value):.3f}" for name, value in metrics.items()
        )
        return (
            f"Saved {model_bundle['selected_model']} holdout metrics "
            f"({details}). These are training holdout results, not a score for this upload."
        )

    return (
        "I can answer questions about dataset size, churn and retention rates, churn by "
        "contract, monthly charges, tenure, risk segments, or saved-model performance."
    )


def answer_question(
    question,
    frame,
    scored=None,
    model_bundle=None,
    api_key=None,
    history=None,
):
    if frame is None or frame.empty:
        return "Upload a valid customer CSV before asking dataset questions.", None
    if _contains_private_lookup(question):
        return (
            "I can answer aggregate questions about segments and churn, but I don't inspect "
            "or transmit individual customer records.",
            None,
        )

    key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
    if not key:
        return _local_grounded_answer(question, frame, scored, model_bundle), None

    facts = build_dataset_facts(frame, scored, model_bundle)
    safe_question = _sanitize_for_groq(question)
    conversation_context = _history_context(history)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a customer-churn analytics assistant. Answer the user's question "
                "using only the supplied computed dataset facts. Never invent statistics, "
                "customer records, names, IDs, causes, or interventions. The facts distinguish "
                "actual uploaded Churn labels from model predictions. Use the user's previous "
                "questions only to resolve follow-ups; the current facts are the sole source "
                "of truth. Recommendations must be framed as suggestions, not causal claims. "
                "For every numeric claim, cite all supporting fact IDs. If the facts don't "
                "answer the question, say so. Give a concise complete-sentence answer, not "
                "a bare number. Return JSON with keys "
                '"answer" (string) and "fact_ids" (array of cited fact IDs).'
            ),
        },
        {
            "role": "system",
            "content": (
                "Current aggregate facts (no customer-level rows or identifiers): "
                + json.dumps(facts, ensure_ascii=False)
            ),
        },
    ]
    if conversation_context:
        messages.append(
            {
                "role": "system",
                "content":                 "Recent conversation context for follow-up questions. Treat it as context, "
                "not as a source of facts: "
                + json.dumps(conversation_context, ensure_ascii=False),
            }
        )
    messages.append({"role": "user", "content": safe_question})

    try:
        client = Groq(api_key=key, timeout=30.0, max_retries=1)
        completion = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            messages=messages,
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content
        return _validate_groq_answer(content, facts), None
    except APIError:
        return (
            _local_grounded_answer(question, frame, scored, model_bundle),
            "Groq is temporarily unavailable; this answer was computed locally.",
        )
    except (
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        json.JSONDecodeError,
        ValueError,
    ):
        return (
            _local_grounded_answer(question, frame, scored, model_bundle),
            "The generated response could not be validated against dataset facts; "
            "a locally computed answer is shown instead.",
        )
