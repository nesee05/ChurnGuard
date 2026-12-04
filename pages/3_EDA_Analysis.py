import plotly.express as px
import streamlit as st

from src import insights, ui

df = ui.safe(ui.get_data)
ui.header("Exploratory analysis", "Churn Analytics",
          "Explore segments without mistaking association for causation.")


def category_card(column, field, label, title, action):
    """One card showing churn rate for each group of a text column."""
    with column, ui.card(field, "Observed data", title):
        ui.rate_chart(insights.churn_rate(df, field), field)
        st.caption(f"{insights.describe(df, field, label)} {action}")


def band_card(column, table, label, title, action):
    """One card showing churn rate for each range of a number column."""
    top = table.loc[table["churn_rate"].idxmax()]
    with column, ui.card(label, "Observed data", title):
        ui.rate_chart(table, "band")
        st.caption(f"The highest churn rate is in the **{top['band']}** {label} band "
                   f"({top['churn_rate']:.1f}%). {action}")


col1, col2, col3 = st.columns(3)
band_card(col1, insights.tenure_bands(df), "month", "Churn by tenure",
          "Review the early-month experience.")
band_card(col2, insights.charge_bands(df), "charge", "Churn by monthly charges",
          "Check whether price matches perceived value.")
category_card(col3, "Contract", "contract", "Churn by contract",
              "Ask why flexible contracts differ.")

col1, col2, col3 = st.columns(3)
category_card(col1, "PaymentMethod", "payment method", "Churn by payment method",
              "Look for billing friction.")
category_card(col2, "InternetService", "internet service", "Churn by internet service",
              "Review service quality and pricing.")
category_card(col3, "TechSupport", "technical support", "Technical support availability",
              "Explore whether support is linked to staying.")

col1, col2, col3 = st.columns(3)
category_card(col1, "SeniorCitizen", "senior citizen status",
              "Churn by senior citizen status", "Ask whether support needs differ.")

numbers = df[["tenure", "MonthlyCharges", "TotalCharges"]].assign(
    SeniorCitizen=(df["SeniorCitizen"] == "Yes").astype(int),
    Churned=(df["Churn"] == "Yes").astype(int))
with ui.card("corr", "Numerical context", "Correlation analysis"):
    ui.show(px.imshow(numbers.corr(), text_auto=".3f", zmin=-1, zmax=1,
                      color_continuous_scale="RdBu_r"), height=420)
    st.caption("The Churned row shows each feature's linear relationship with churn. Tenure "
               "and total charges overlap strongly, so do not read them independently.")
