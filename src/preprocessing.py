"""Data loading, cleaning and the preprocessing transformer."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def load_data(path=config.DATA_PATH) -> pd.DataFrame:
    """Read the CSV and apply cleaning that needs no learning from the data."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    missing = set(config.FEATURES + [config.ID_COL, config.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Blank totals belong to customers with tenure 0 (not billed yet), so 0 is correct.
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def split_xy(df: pd.DataFrame):
    """Features and 0/1 target. customerID is left out on purpose."""
    return df[config.FEATURES], df[config.TARGET].map({"No": 0, "Yes": 1})


def build_preprocessor() -> ColumnTransformer:
    """Scaling and encoding. Fitted only inside a Pipeline, so no test-data leakage."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", numeric, config.NUMERIC),
                              ("cat", categorical, config.CATEGORICAL)])
