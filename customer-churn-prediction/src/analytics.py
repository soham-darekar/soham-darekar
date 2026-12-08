import pandas as pd

from src.data_processing import TARGET_COLUMN


def risk_band(probability):
    probability = float(probability)
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def churn_status(frame, scored=None):
    if TARGET_COLUMN in frame.columns:
        return frame[TARGET_COLUMN].astype("string").str.strip().str.title()
    if scored is not None and "PredictedChurn" in scored.columns:
        return scored["PredictedChurn"].astype("string").str.strip().str.title()
    return None


def risk_counts(scored):
    if scored is None or "ChurnProbability" not in scored.columns:
        return pd.DataFrame(columns=["Risk level", "Customers"])
    levels = scored["ChurnProbability"].map(risk_band)
    counts = levels.value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    return pd.DataFrame(
        [{"Risk level": level, "Customers": int(counts[level])} for level in counts.index]
    )


def dataset_profile(frame, scored=None):
    statuses = churn_status(frame, scored)
    if statuses is None:
        churn_count = None
        non_churn_count = None
        churn_rate = None
        contract_churn = []
        monthly_means = {}
        tenure_means = {}
        status_source = None
    else:
        churn_count = int(statuses.eq("Yes").sum())
        non_churn_count = int(statuses.eq("No").sum())
        labelled_count = churn_count + non_churn_count
        churn_rate = churn_count / labelled_count if labelled_count else None
        status_source = "actual" if TARGET_COLUMN in frame.columns else "predicted"
        contract_churn = []
        if "Contract" in frame.columns:
            contract_data = pd.DataFrame(
                {"Contract": frame["Contract"], "Churn": statuses}
            )
            for contract, group in contract_data.groupby("Contract", dropna=False):
                valid = group["Churn"].isin(["Yes", "No"])
                total = int(valid.sum())
                yes = int(group.loc[valid, "Churn"].eq("Yes").sum())
                contract_churn.append(
                    {
                        "contract": str(contract),
                        "customers": total,
                        "churned": yes,
                        "churn_rate": yes / total if total else None,
                    }
                )
            contract_churn.sort(
                key=lambda item: item["churn_rate"] if item["churn_rate"] is not None else -1,
                reverse=True,
            )

        monthly_means = _mean_by_status(frame, statuses, "MonthlyCharges")
        tenure_means = _mean_by_status(frame, statuses, "tenure")

    return {
        "total_customers": int(len(frame)),
        "status_source": status_source,
        "churn_count": churn_count,
        "non_churn_count": non_churn_count,
        "churn_rate": churn_rate,
        "contract_churn": contract_churn,
        "monthly_charge_means": monthly_means,
        "tenure_means": tenure_means,
        "average_monthly_charges": _mean(frame, "MonthlyCharges"),
        "average_tenure": _mean(frame, "tenure"),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "risk_counts": (
            risk_counts(scored).to_dict(orient="records")
            if scored is not None and "ChurnProbability" in scored.columns
            else []
        ),
    }


def _mean(frame, column):
    if column not in frame.columns:
        return None
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else None


def _mean_by_status(frame, statuses, column):
    if column not in frame.columns:
        return {}
    values = pd.to_numeric(frame[column], errors="coerce")
    grouped = pd.DataFrame({"status": statuses, "value": values}).dropna()
    means = grouped.groupby("status")["value"].mean()
    return {str(status): float(value) for status, value in means.items()}
