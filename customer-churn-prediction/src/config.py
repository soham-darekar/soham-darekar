from pathlib import Path


APP_NAME = "Customer Churn Intelligence"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DATA_PATH = DATA_DIR / "Telco-Customer-Churn.csv"
DATABASE_PATH = DATA_DIR / "churn_app.sqlite3"
MODEL_DIR = PROJECT_ROOT / "models"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
