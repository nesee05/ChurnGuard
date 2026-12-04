"""Central settings: paths, column names and thresholds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"
MODEL_FILES = {
    "Logistic Regression": MODEL_DIR / "logistic_model.pkl",
    "Random Forest": MODEL_DIR / "random_forest_model.pkl",
}
METRICS_PATH = MODEL_DIR / "metrics.json"
SCORES_PATH = MODEL_DIR / "risk_scores.csv"

ID_COL = "customerID"
TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
INTERNET_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Display bands chosen for prioritising work. They are NOT validated business rules.
MEDIUM_RISK = 0.30
HIGH_RISK = 0.60

# The dataset does not label its currency. "$" is a display assumption; change it here.
CURRENCY = "$"
