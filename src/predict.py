"""Loading the saved model, validating input, predicting and explaining."""
import json

import joblib
import pandas as pd

from src import config


def load_metadata() -> dict:
    if not config.METRICS_PATH.exists():
        raise FileNotFoundError("Models not found. Run: python -m src.train")
    return json.loads(config.METRICS_PATH.read_text())


def load_model(name: str):
    path = config.MODEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError("Models not found. Run: python -m src.train")
    return joblib.load(path)


def validate(customer: dict) -> list:
    """Return a list of problems. An empty list means the input is acceptable."""
    errors = [f"Missing value: {f}" for f in config.FEATURES if customer.get(f) is None]
    if errors:
        return errors
    errors += [f"{c} cannot be negative." for c in config.NUMERIC if customer[c] < 0]
    if customer["tenure"] == 0 and customer["TotalCharges"] > 0:
        errors.append("A customer with 0 months tenure should have total charges of 0.")
    if customer["tenure"] > 0 and customer["TotalCharges"] == 0:
        errors.append("Total charges cannot be 0 when tenure is above 0.")
    if customer["InternetService"] == "No":
        if any(customer[c] != "No internet service" for c in config.INTERNET_ADDONS):
            errors.append("Without internet, add-ons must be 'No internet service'.")
    elif any(customer[c] == "No internet service" for c in config.INTERNET_ADDONS):
        errors.append("With internet, add-ons must be 'Yes' or 'No'.")
    if (customer["PhoneService"] == "No") != (customer["MultipleLines"] == "No phone service"):
        errors.append("Multiple lines does not match phone service.")
    return errors


def risk_category(prob: float, medium=config.MEDIUM_RISK, high=config.HIGH_RISK) -> str:
    return "High" if prob >= high else "Medium" if prob >= medium else "Low"


def predict_one(model, customer: dict, threshold: float) -> dict:
    row = pd.DataFrame([customer])[config.FEATURES]
    prob = float(model.predict_proba(row)[0, 1])
    return {"probability": prob, "churn": "Yes" if prob >= threshold else "No",
            "risk": risk_category(prob)}


def explain(model, customer: dict, baseline: dict) -> pd.DataFrame:
    """What-if explanation: swap one feature for the typical value and re-predict.

    A positive effect means the customer's actual value gives a HIGHER estimate
    than the typical value would. This is an association in the model, not a cause.
    Features are changed one at a time, so related features are not adjusted together.
    """
    rows = [dict(customer)]
    changed = [f for f in config.FEATURES if customer[f] != baseline[f]]
    for feature in changed:
        rows.append({**customer, feature: baseline[feature]})
    probs = model.predict_proba(pd.DataFrame(rows)[config.FEATURES])[:, 1]
    out = pd.DataFrame({
        "feature": changed,
        "customer_value": [str(customer[f]) for f in changed],
        "typical_value": [str(baseline[f]) for f in changed],
        "effect": probs[0] - probs[1:],
    })
    return out.sort_values("effect", key=abs, ascending=False).reset_index(drop=True)
