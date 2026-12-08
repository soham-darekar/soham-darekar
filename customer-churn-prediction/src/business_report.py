from html import escape
from io import BytesIO

import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.analytics import churn_status, dataset_profile
from src.retention import build_retention_table


NAVY = colors.HexColor("#101A33")
PURPLE = colors.HexColor("#8B5CF6")
CYAN = colors.HexColor("#22D3EE")
PALE = colors.HexColor("#E2E8F0")


def _chart_image(figure):
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="#0D1427")
    plt.close(figure)
    buffer.seek(0)
    image = Image(buffer)
    max_width = 6.7 * inch
    max_height = 3.2 * inch
    scale = min(max_width / image.drawWidth, max_height / image.drawHeight, 1)
    image.drawWidth *= scale
    image.drawHeight *= scale
    return image


def _status_chart(frame, scored):
    status = churn_status(frame, scored)
    figure, axis = plt.subplots(figsize=(7, 3.2))
    figure.patch.set_facecolor("#0D1427")
    axis.set_facecolor("#0D1427")
    if status is not None:
        counts = status.value_counts().reindex(["No", "Yes"], fill_value=0)
        axis.bar(["Non-churn", "Churn"], counts.values, color=["#22D3EE", "#A78BFA"])
        axis.set_ylabel("Customers", color="#E2E8F0")
    axis.set_title("Churn distribution", color="#F8FAFC")
    axis.tick_params(colors="#CBD5E1")
    axis.spines[["top", "right"]].set_visible(False)
    return _chart_image(figure)


def _contract_chart(profile):
    figure, axis = plt.subplots(figsize=(7, 3.2))
    figure.patch.set_facecolor("#0D1427")
    axis.set_facecolor("#0D1427")
    rows = profile["contract_churn"]
    if rows:
        labels = [row["contract"] for row in rows]
        rates = [
            100 * row["churn_rate"] if row["churn_rate"] is not None else 0
            for row in rows
        ]
        axis.bar(labels, rates, color="#8B5CF6")
    axis.set_ylabel("Churn rate (%)", color="#E2E8F0")
    axis.set_title("Churn by contract", color="#F8FAFC")
    axis.tick_params(colors="#CBD5E1", axis="both", labelsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    return _chart_image(figure)


def _shap_chart(importance):
    top = importance.head(10).sort_values("Mean |SHAP|")
    figure, axis = plt.subplots(figsize=(7, 4))
    figure.patch.set_facecolor("#0D1427")
    axis.set_facecolor("#0D1427")
    axis.barh(top["Feature"], top["Mean |SHAP|"], color="#22D3EE")
    axis.set_title("Global SHAP feature importance", color="#F8FAFC")
    axis.tick_params(colors="#CBD5E1", axis="both", labelsize=8)
    axis.spines[["top", "right"]].set_visible(False)
    return _chart_image(figure)


def _table(rows, widths=None):
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1E293B")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def generate_business_report(frame, scored, model_bundle, shap_importance):
    if model_bundle is None:
        raise ValueError("Train a model before generating a business report.")
    if shap_importance is None or shap_importance.empty:
        raise ValueError("Generate SHAP insights before generating a business report.")

    profile = dataset_profile(frame, scored)
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.65 * inch,
        title="Customer Churn Business Report",
        author="Customer Churn Intelligence",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=NAVY,
            fontSize=22,
            leading=26,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            textColor=NAVY,
            fontSize=14,
            leading=18,
            spaceBefore=12,
            spaceAfter=7,
        )
    )
    story = [
        Paragraph("Customer Churn Intelligence", styles["ReportTitle"]),
        Paragraph(
            "Business report generated from the currently selected customer dataset "
            "and the account's saved model.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Paragraph("Dataset summary", styles["SectionHeading"]),
    ]

    source = (
        "Actual uploaded Churn labels"
        if profile["status_source"] == "actual"
        else "Saved model predictions"
        if profile["status_source"] == "predicted"
        else "Not available"
    )
    summary_rows = [
        ["Measure", "Computed value"],
        ["Customer rows", f"{profile['total_customers']:,}"],
        ["Churn status source", source],
        ["Churn customers", str(profile["churn_count"]) if profile["churn_count"] is not None else "Not available"],
        ["Churn rate", f"{profile['churn_rate']:.1%}" if profile["churn_rate"] is not None else "Not available"],
        ["Missing cells", f"{profile['missing_cells']:,}"],
        ["Duplicate rows", f"{profile['duplicate_rows']:,}"],
    ]
    story.append(_table(summary_rows, [2.4 * inch, 4.0 * inch]))
    story.extend(
        [
            Spacer(1, 10),
            Paragraph("Churn analysis", styles["SectionHeading"]),
            _status_chart(frame, scored),
            Spacer(1, 6),
            _contract_chart(profile),
            Paragraph("Saved model performance", styles["SectionHeading"]),
        ]
    )
    metric_rows = [["Metric", "Holdout score"]]
    metric_rows.extend(
        [[str(name), f"{float(value):.3f}"] for name, value in model_bundle.get("metrics", {}).items()]
    )
    metric_rows.insert(1, ["Selected model", str(model_bundle.get("selected_model", "Unavailable"))])
    story.append(_table(metric_rows, [3.0 * inch, 3.4 * inch]))
    story.append(
        Paragraph(
            "Model metrics are from the saved training holdout split; they are not an "
            "evaluation of the currently uploaded rows.",
            styles["Italic"],
        )
    )

    story.extend(
        [
            Paragraph("Explainability (SHAP)", styles["SectionHeading"]),
            _shap_chart(shap_importance),
        ]
    )
    top_features = shap_importance.head(10)
    feature_rows = [["Feature", "Mean absolute SHAP"]]
    feature_rows.extend(
        [
            [escape(str(row["Feature"])), f"{float(row['Mean |SHAP|']):.5f}"]
            for _, row in top_features.iterrows()
        ]
    )
    story.append(_table(feature_rows, [3.5 * inch, 2.9 * inch]))

    if scored is not None and "ChurnProbability" in scored.columns:
        retention = build_retention_table(frame, scored, limit=5)
        story.append(Paragraph("Priority retention review", styles["SectionHeading"]))
        retention_rows = [["Customer", "Risk", "Suggested actions"]]
        for _, row in retention.iterrows():
            action_text = "<br/>".join(
                f"• {escape(action)}" for action in row["Recommended actions"]
            )
            retention_rows.append(
                [
                    escape(str(row["Customer"])),
                    f"{row['Risk level']} ({float(row['Risk score']):.1%})",
                    Paragraph(action_text, styles["BodyText"]),
                ]
            )
        story.append(
            _table(
                retention_rows,
                [1.2 * inch, 1.25 * inch, 3.95 * inch],
            )
        )
        story.append(
            Paragraph(
                "Recommendations are suggestions based on recorded customer attributes "
                "and model risk scores, not evidence that a specific intervention will "
                "change an outcome.",
                styles["Italic"],
            )
        )

    def page_footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(CYAN)
        canvas.setLineWidth(0.6)
        canvas.line(doc.leftMargin, 0.45 * inch, letter[0] - doc.rightMargin, 0.45 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(NAVY)
        canvas.drawRightString(letter[0] - doc.rightMargin, 0.3 * inch, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    return buffer.getvalue()
