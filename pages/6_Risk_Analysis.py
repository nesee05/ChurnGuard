import streamlit as st

from src import config, insights, predict, ui

scored = ui.safe(ui.get_scored).copy()
ui.header("Risk prioritisation", "High-Risk Customers",
          "Customers ranked by model-estimated churn probability.")

medium, high = st.slider("Medium and High thresholds", 0.05, 0.95,
                         (config.MEDIUM_RISK, config.HIGH_RISK), 0.05)
current = st.checkbox("Only customers who have not churned", value=True)
scored["risk"] = scored["probability"].apply(predict.risk_category, args=(medium, high))
if current:
    scored = scored[scored["Churn"] == "No"]

left, right = st.columns([3, 2])
with left, ui.card("dist", "Population distribution", "Risk categories"):
    counts = scored["risk"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    ui.donut(list(counts.index), list(counts.values), ui.RISK_COLORS)
    st.caption(" · ".join(f"{level}: {n:,}" for level, n in counts.items()))
with right:
    ui.dark(f"<b>Prioritise with context</b><p>Tiers are adjustable defaults, not validated "
            f"business rules.</p><ul><li>High: {high:.0%} and above</li>"
            f"<li>Medium: {medium:.0%} to below {high:.0%}</li>"
            f"<li>Low: below {medium:.0%}</li></ul>"
            "<p>Each customer is scored by the selected model type trained without that "
            "customer, so scores can differ slightly from Predict Churn.</p>")

with st.container(border=True, key="card_ranked"):
    a, b, d = st.columns(3)
    search = a.text_input("Search customer ID").strip()
    levels = b.multiselect("Risk category", ["High", "Medium", "Low"], default=["High"])
    ascending = d.selectbox("Sort", ["Highest first", "Lowest first"]) == "Lowest first"
    view = scored[scored["risk"].isin(levels)]
    if search:
        view = view[view["customerID"].str.contains(search, case=False, regex=False)]
    view = view.sort_values("probability", ascending=ascending)
    st.caption(f"{len(view):,} customers")
    if view.empty:
        st.info("No customers match. Change the filters.")
        st.stop()
    columns = ["customerID", "risk", "probability", "Contract", "tenure", "MonthlyCharges"]
    st.dataframe(view[columns], hide_index=True, width="stretch", column_config={
        "customerID": "Customer ID", "risk": "Risk", "tenure": "Tenure (months)",
        "probability": st.column_config.ProgressColumn(
            "Probability", min_value=0, max_value=1, format="percent"),
        "MonthlyCharges": st.column_config.NumberColumn(
            "Monthly charges", format=f"{config.CURRENCY}%.2f")})
    ui.csv_button(view[columns], "Export list", "risk_customers.csv")

with ui.card("detail", "Customer details", "Inspect one customer"):
    chosen = st.selectbox("Customer ID", view["customerID"])
    row = view[view["customerID"] == chosen].iloc[0]
    a, b = st.columns(2)
    a.dataframe(row.astype(str).rename("value"), width="stretch")
    b.markdown("**Ideas to investigate**")
    for idea in insights.suggestions(row.to_dict()):
        b.markdown(f"- {idea}")
