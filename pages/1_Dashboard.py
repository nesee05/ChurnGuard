import plotly.express as px
import streamlit as st

from src import config, insights, ui

data = ui.safe(ui.get_data)
ui.header("Executive view", "A clearer view of customer retention.",
          "Understand where churn is concentrated, then decide what to investigate.")

a, b, _ = st.columns([1, 1, 2])
contract = a.selectbox("Contract", ["All contracts"] + sorted(data["Contract"].unique()))
status = b.selectbox("Status", ["All statuses", "Churned", "Retained"])
df = data
if contract != "All contracts":
    df = df[df["Contract"] == contract]
if status != "All statuses":
    df = df[df["Churn"] == ("Yes" if status == "Churned" else "No")]
if df.empty:
    st.info("No customers match these filters.")
    st.stop()

# ---- Headline numbers ----
total = len(df)
churned = int((df["Churn"] == "Yes").sum())
retained = total - churned
average_charge = f"{config.CURRENCY}{df['MonthlyCharges'].mean():.2f}"

col1, col2, col3 = st.columns(3)
ui.kpi(col1, "👥", ui.BLUE, "Total customers", f"{total:,}", "Records in current view")
ui.kpi(col2, "📉", ui.RED, "Churned customers", f"{churned:,}", "Observed churn = Yes")
ui.kpi(col3, "🛡️", ui.TEAL, "Retained customers", f"{retained:,}", "Observed churn = No")

col1, col2, col3 = st.columns(3)
ui.kpi(col1, "🎯", ui.AMBER, "Churn rate", f"{churned / total:.1%}", "Within current view")
ui.kpi(col2, "💳", ui.BLUE, "Avg. monthly charges", average_charge, "Average per customer")
ui.kpi(col3, "⏱️", ui.TEAL, "Avg. tenure", f"{df['tenure'].mean():.1f} mo", "Months observed")

# A readable Churned/Retained column for the chart legends.
named = df.assign(Status=df["Churn"].map({"Yes": "Churned", "No": "Retained"}))

# ---- First row of charts ----
left, middle, right = st.columns(3)

with left, ui.card("mix", "Customer mix", "Churned vs retained"):
    ui.donut(["Churned", "Retained"], [churned, retained], ui.STATUS_COLORS)

with middle, ui.card("contract", "Segment signal", "Customers by contract"):
    counts = named.groupby(["Contract", "Status"]).size().reset_index(name="customers")
    fig = px.bar(counts, x="Contract", y="customers", color="Status", barmode="group",
                 color_discrete_map=ui.STATUS_COLORS,
                 labels={"Contract": "", "customers": ""})
    fig.update_xaxes(tickangle=0)
    ui.show(fig)

with right, ui.card("payment", "Behavioural pattern", "Payment method mix"):
    counts = named.groupby(["PaymentMethod", "Status"]).size().reset_index(name="customers")
    # Shorter names so the labels fit inside the card.
    counts["PaymentMethod"] = counts["PaymentMethod"].str.replace(
        " (automatic)", " (auto)", regex=False)
    fig = px.bar(counts, x="customers", y="PaymentMethod", color="Status",
                 orientation="h", color_discrete_map=ui.STATUS_COLORS,
                 labels={"PaymentMethod": "", "customers": ""})
    fig.update_xaxes(tickangle=0)
    ui.show(fig)

# ---- Second row of charts ----
left, middle, right = st.columns(3)

with left, ui.card("tenure", "Lifecycle", "Tenure distribution"):
    ui.show(px.bar(insights.tenure_bands(df), x="band", y="customers",
                   color_discrete_sequence=[ui.BLUE], labels={"band": "Months"}))

with middle, ui.card("charges", "Billing", "Monthly charges distribution"):
    ui.show(px.histogram(df, x="MonthlyCharges", nbins=30,
                         color_discrete_sequence=[ui.BLUE]))

with right, ui.card("internet", "Service", "Churn rate by internet service"):
    ui.rate_chart(insights.churn_rate(df, "InternetService"), "InternetService")

# ---- Written signals ----
# These use ALL customers: churn rates are meaningless under a status filter.
signals = [
    insights.describe(data, "Contract", "contract"),
    insights.describe(data, "PaymentMethod", "payment method"),
    insights.describe(data, "InternetService", "internet service"),
]
items = "".join(f"<li>{text.replace('**', '')}</li>" for text in signals)
ui.dark(f"<b>Signals worth a closer look (all customers)</b><ol>{items}</ol>")

# ---- Shortcuts ----
col1, col2, col3 = st.columns(3)
col1.page_link("pages/5_Churn_Prediction.py", label="Predict one customer")
col2.page_link("pages/6_Risk_Analysis.py", label="See high-risk customers")
col3.page_link("pages/7_Reports.py", label="Read the report")
