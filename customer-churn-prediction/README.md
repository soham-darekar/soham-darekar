# Customer Churn Prediction

A Streamlit application for importing customer data from CSV, Excel, MySQL, PostgreSQL, or a REST API, then training churn models and generating customer-level predictions. It builds on the original project's dataset, cleaning work, EDA script, and saved reports.

## Features

- Username/email registration and login with salted PBKDF2 password hashes.
- SQLite account and prediction-activity storage; each account has its own saved model and activity history.
- Unified data-source dashboard for CSV/XLSX files, MySQL/PostgreSQL tables or safe custom queries, and JSON REST APIs.
- File, API, and database inputs receive preview, missing-value/duplicate reports, automatic column mapping, and schema validation before activation.
- SQL and REST credentials are kept in the signed-in Streamlit session only; they are not written to SQLite or source files.
- Sample-data or labelled-upload training with preprocessing pipelines, Logistic Regression, and Random Forest.
- Model comparison by accuracy, precision, recall, and churn-class F1-score; the highest-F1 model is saved with Joblib.
- Per-customer Yes/No predictions, churn probabilities, and downloadable CSV results.
- Interactive Plotly dashboard with animated churn/retention/model KPI rings, actual-or-predicted churn analysis, contract and monthly-charge charts, and customer risk segments.
- Local SHAP global feature importance and individual customer explanations.
- Dataset-grounded Groq assistant with multi-turn follow-ups, locally computed customer demographics/segments, and retention recommendations. Only aggregate facts are provided to the model; raw customer rows and identifiers stay local.
- Customer-specific, feature-based retention suggestions with risk bands and downloadable CSV review.
- In-memory PDF business reports with dataset analysis, saved holdout metrics, SHAP insights, charts, and priority retention recommendations.
- Dark navy AI SaaS theme with locally bundled animated gradient artwork, glass cards, responsive layouts, and reduced-motion accessibility support.
- The original `main.py` EDA workflow and its report images remain available.

The model supports the IBM Telco schema. Required features are `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, and `TotalCharges`. The Data Sources page detects common name variants and lets you adjust feature mappings before activating a dataset. `customerID` is optional and excluded from model features. Other columns are reported and ignored. `Churn` is optional: when present it is separated from features and used for evaluation; when absent the model predicts churn without labels. Incompatible or incomplete schemas are not activated.

## Technologies

Python 3.12, Streamlit, Pandas, NumPy, scikit-learn, SHAP, Plotly, Groq, Argon2, SQLAlchemy, MySQL/PyMySQL, PostgreSQL/pg8000, REST/Requests, openpyxl, Matplotlib, Seaborn, SQLite, Joblib, and ReportLab.

## Project layout

```text
app.py                 Streamlit entry point
main.py                Existing command-line EDA workflow
data_cleaning.py       Existing dataset cleaning utility
.streamlit/config.toml Streamlit theme and upload limit
src/
  auth.py              Registration, login, Argon2, email verification, password reset
  config.py            Project paths and upload limits
  dashboard.py         Dashboard and insights views
  data_processing.py   CSV parsing and IBM Telco schema validation
  data_connectors.py   CSV/XLSX, SQL, and REST source readers and validation
  data_source_page.py  Unified source selection, mapping, and quality UI
  session_data.py      Session-scoped active data, source metadata, and cached predictions
  analytics.py         Computed churn and risk summaries
  database.py          SQLite schema and account activity
  email_service.py     SMTP delivery and keyed OTP hashing
  modeling.py          Preprocessing, training, evaluation, prediction
  pages.py             Authentication, training, and prediction flows
  ai_pages.py          Explainability, chatbot, retention, and PDF pages
  explainability.py    SHAP global and customer-level explanations
  chatbot.py           Groq chat and locally grounded answers
  retention.py         Feature-based retention suggestions
  business_report.py   In-memory PDF report generation
  visualizations.py    Churn and model charts
data/
  Telco-Customer-Churn.csv
reports/               Existing EDA images
assets/                Local background artwork
tests/                 Focused application tests
```

## Installation

Use Python 3.12 (the project has been tested with Python 3.12.10). From the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Windows Application Control blocks SQLAlchemy's compiled extension in the virtual environment, install its supported pure-Python build:

```powershell
$env:DISABLE_SQLALCHEMY_CEXT = "1"
python -m pip install --no-binary SQLAlchemy --force-reinstall "SQLAlchemy>=2.0,<3.0"
Remove-Item Env:\DISABLE_SQLALCHEMY_CEXT
```

## Run the application

```powershell
streamlit run app.py
```

The app creates `data/churn_app.sqlite3` for accounts and prediction summaries, and saves each user's trained pipeline under `models/`. These runtime artifacts are ignored by Git. Uploaded customer rows remain in the signed-in Streamlit session and are not written to SQLite; logout clears the session.

### Groq assistant configuration

If you do not already have a `.env`, copy the example and then replace its placeholders. If `.env` already exists, preserve it and add the SMTP and OTP settings from `.env.example` rather than overwriting it:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set the SMTP host, port, username, password/app-password, and verified sender address in `.env`. STARTTLS is used by default on port 587; set `SMTP_USE_SSL=true` for implicit TLS (typically port 465). Generate a separate OTP hashing secret of at least 32 characters, for example:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Put the generated value in `OTP_HASH_SECRET`. OTPs are stored in SQLite only as keyed HMAC digests, expire after five minutes, and are limited to five verification attempts. Resends have a 60-second cooldown and a five-per-hour cap. Email credentials and the OTP hashing secret are read from environment variables or `.env`; they are not stored in the account database. Never commit `.env` or share its contents.

Alternatively, provide the variables through the process environment or a secret manager. The chatbot loads `.env` locally, sends aggregate dataset facts and a redacted question to Groq, and validates generated numeric claims against those facts. It never sends customer rows or identifiers.

## Register and log in

Open the local Streamlit URL, choose **Create account**, and enter your name, a 3–30 character username, email address, and password. Passwords must be at least 10 characters and contain uppercase, lowercase, and numeric characters. Verify the email code before logging in. Use **Resend verification code** if needed; the resend cooldown and attempt limits apply. Use **Forgot password** to request a reset code and set a new password. Existing accounts are preserved as verified during database migration; legacy PBKDF2 hashes are upgraded to Argon2 after a successful login. Use **Log out** in the sidebar to end the current app session.

## Import data from multiple sources

Open **Data Sources**, choose one source type, preview the records, verify the automatic feature mappings, and select **Validate mapping and use this dataset**. The mapped active dataset is shared with the existing training, prediction, dashboard, chatbot, SHAP, retention, and report pages for the signed-in session.

- **CSV:** UTF-8 `.csv`, up to 10 MB.
- **Excel:** `.xlsx` workbooks up to 10 MB; choose a worksheet before previewing it.
- **MySQL / PostgreSQL:** enter the host, port, user, and password, test the connection, select an accessible database/schema/table, then load it. Credentials exist only in the current Streamlit session and are cleared on logout or disconnect. Custom queries must be a single read-only `SELECT` against the selected table, without subqueries, functions, comments, or statement separators. Use named bind parameters (for example `WHERE Contract = :contract`) and provide their values as a JSON object; returned rows are capped at 100,000.
- **REST API:** use a public HTTPS GET endpoint and an optional bearer token. Redirects, embedded URL credentials, query strings, and private/local destinations are rejected. Nested JSON APIs can specify a dot-separated records path such as `data.customers`. Tokens are used for the request and are not saved with the dataset.

The preview reports row and column counts, missing values by column, exact duplicate rows, data types, and a quality score. The score is the mean of the non-missing-cell rate and the non-duplicate-row rate. Choose whether to keep or remove exact duplicates when activating a source. Missing model values are handled by the existing scikit-learn pipeline; invalid numeric values and missing required model features produce explicit validation errors.

## Upload, train, and predict

1. Sign in and open **Data Sources** to import and map CSV, Excel, database, or API data; alternatively, use the bundled Telco dataset or a labelled CSV in **Train model**.
2. Select the active dataset or bundled Telco dataset, or upload a labelled CSV with the required features and a `Churn` column containing `Yes`/`No`.
3. Review the dataset preview and quality summary, then select **Train and compare models**. The app fits preprocessing only on the training split, evaluates both classifiers on the held-out split, and saves the higher-F1 pipeline for your account.
4. Open **Predict customers** to analyze the active dataset or optionally replace it with a CSV. If it contains `Churn`, the app compares model predictions with those labels and displays Accuracy, Precision, Recall, F1-score, and a confusion matrix. If it does not contain `Churn`, the app predicts churn directly.
5. Review the customer-level predictions and probabilities, then download the results as CSV. For labelled uploads, the CSV keeps the actual `Churn` column alongside `PredictedChurn`.
6. Use **Dashboard** for live segmentation and interactive churn analysis; use **Insights** for training comparisons and the confusion matrix.
7. Open **Why customers churn** to compute SHAP global and individual explanations. Select a customer and generate the explanation on demand.
8. Use **AI Chatbot** for natural-language questions about churn, contracts, monthly charges, demographics, risk segments, model performance, and data-based retention recommendations. A trained model is needed for predictions on unlabelled CSVs.
9. Open **AI retention strategy** for scored customers and suggestions based on recorded contract, tenure, billing, support, and payment attributes.
10. Use **AI business report** to generate and download a PDF. It includes computed dataset summaries, holdout model metrics, SHAP insights, charts, and recommendations for the highest-risk rows.

File uploads and REST responses are limited to 10 MB; database/API results are capped at 100,000 rows. Extra non-schema columns are shown in a warning and excluded from model features. The `Churn` label is never passed to the model. Labelled-data metrics describe agreement on the selected rows; if those rows were used for training, the metrics are not an independent test result. Raw imported rows and external-source credentials are not stored in the account database; prediction summaries are kept for dashboard history.

Risk bands (High ≥70%, Medium 40–69.9%, Low <40%) are descriptive probability thresholds, not guarantees of churn or intervention success. Retention suggestions are prompts for human review and do not claim causal effects.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## Screenshots

Add screenshots of the dashboard, model insights, and prediction results here when available.

## Existing EDA

The original analysis remains available:

```powershell
python main.py
```

It reads `data/Telco-Customer-Churn.csv` and writes the EDA charts to `reports/`.

## Author

**Soham Darekar** · [GitHub](https://github.com/soham-darekar)