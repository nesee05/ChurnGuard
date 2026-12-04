"""Business summaries and retention ideas, all computed from the data."""
import pandas as pd


def churn_rate(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = df.groupby(column, observed=True)["Churn"].agg(
        customers="size", churn_rate=lambda s: (s == "Yes").mean() * 100)
    return out.reset_index().sort_values("churn_rate", ascending=False)


def describe(df: pd.DataFrame, column: str, label: str) -> str:
    t = churn_rate(df, column)
    if len(t) < 2:
        return f"Only one {label} group is present, so there is nothing to compare."
    top, low = t.iloc[0], t.iloc[-1]
    return (f"By {label}, churn is highest for **{top[column]}** ({top['churn_rate']:.1f}% of "
            f"{top['customers']:,.0f}) and lowest for **{low[column]}** "
            f"({low['churn_rate']:.1f}% of {low['customers']:,.0f}).")


def suggestions(c: dict) -> list:
    """Ideas to investigate, linked to this customer's characteristics."""
    ideas = []
    if c["Contract"] == "Month-to-month":
        ideas.append("Month-to-month contract: test an incentive for a longer contract.")
    if c["tenure"] <= 12:
        ideas.append("First year: check onboarding and arrange a follow-up call.")
    if c["InternetService"] != "No" and c["TechSupport"] == "No":
        ideas.append("No tech support: consider a trial of technical support.")
    if c["InternetService"] != "No" and c["OnlineSecurity"] == "No":
        ideas.append("No online security: consider a bundled security offer.")
    if c["PaymentMethod"] == "Electronic check":
        ideas.append("Electronic check: ask about payment friction and offer auto-pay.")
    if c["InternetService"] == "Fiber optic":
        ideas.append("Fibre customer: review service quality and price satisfaction.")
    return ideas or ["No rule-based suggestion applies. Ask the customer for feedback."]


def banded(df: pd.DataFrame, column: str, edges: list, labels: list) -> pd.DataFrame:
    """Churn rate and customer count per numeric band, kept in band order."""
    band = pd.cut(df[column], bins=edges, labels=labels, include_lowest=True)
    out = df.assign(band=band).groupby("band", observed=False)["Churn"].agg(
        customers="size", churn_rate=lambda s: (s == "Yes").mean() * 100)
    return out.reset_index()


def tenure_bands(df):
    return banded(df, "tenure", [0, 12, 24, 48, 72], ["0-12", "13-24", "25-48", "49-72"])


def charge_bands(df):
    return banded(df, "MonthlyCharges", [0, 40, 70, 100, float("inf")],
                  ["up to 40", "40-70", "70-100", "over 100"])
