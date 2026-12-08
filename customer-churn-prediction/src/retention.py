import pandas as pd

from src.analytics import risk_band
from src.data_processing import ID_COLUMN


def recommendations_for_customer(customer, charge_threshold=None):
    recommendations = []
    contract = str(customer.get("Contract", "")).strip()
    tenure = pd.to_numeric(pd.Series([customer.get("tenure")]), errors="coerce").iloc[0]
    monthly_charges = pd.to_numeric(
        pd.Series([customer.get("MonthlyCharges")]), errors="coerce"
    ).iloc[0]

    if contract == "Month-to-month":
        recommendations.append(
            "Offer a plan review and clearly compare the customer's current monthly plan "
            "with longer-term options."
        )
    if pd.notna(tenure) and tenure <= 12:
        recommendations.append(
            "Consider a proactive onboarding check-in and confirm the customer can use "
            "their subscribed services."
        )
    if (
        charge_threshold is not None
        and pd.notna(monthly_charges)
        and monthly_charges >= charge_threshold
    ):
        recommendations.append(
            "Review the current bill and service usage together; discuss an appropriate "
            "lower-cost plan if available."
        )
    if str(customer.get("TechSupport", "")).strip().casefold() == "no":
        recommendations.append(
            "Offer a support-options review and ask whether recent technical issues need "
            "follow-up."
        )
    if str(customer.get("OnlineSecurity", "")).strip().casefold() == "no":
        recommendations.append(
            "Explain available security options without assuming the customer needs an "
            "add-on."
        )
    if str(customer.get("PaymentMethod", "")).strip().casefold() == "electronic check":
        recommendations.append(
            "Offer information about available payment methods and their convenience."
        )
    if not recommendations:
        recommendations.append(
            "Review recent customer feedback and service interactions before selecting an "
            "outreach action."
        )
    return recommendations


def build_retention_table(frame, scored, limit=None):
    if "ChurnProbability" not in scored.columns:
        raise ValueError("The saved model does not provide churn probabilities.")

    charges = (
        pd.to_numeric(frame["MonthlyCharges"], errors="coerce").dropna()
        if "MonthlyCharges" in frame.columns
        else pd.Series(dtype=float)
    )
    charge_threshold = float(charges.quantile(0.75)) if not charges.empty else None
    rows = []
    for index, result in scored.iterrows():
        customer = frame.loc[index]
        probability = float(result["ChurnProbability"])
        identifier = customer.get(ID_COLUMN)
        if pd.isna(identifier) or str(identifier).strip() == "":
            identifier = f"Row {index + 1}"
        rows.append(
            {
                "Customer": str(identifier),
                "Risk score": probability,
                "Risk level": risk_band(probability),
                "Predicted churn": str(result["PredictedChurn"]),
                "Recommended actions": recommendations_for_customer(
                    customer, charge_threshold
                ),
            }
        )
    rows.sort(key=lambda row: row["Risk score"], reverse=True)
    if limit is not None:
        rows = rows[:limit]
    return pd.DataFrame(rows)
