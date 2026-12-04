import streamlit as st

from src import config, ui

df = ui.safe(ui.get_data)
ui.header("Data explorer", "Customer Explorer",
          "Search, segment and inspect the records behind every view.")

with st.container(border=True, key="card_table"):
    search = st.text_input("Search by customer ID").strip()
    view = df
    if search:
        view = view[view["customerID"].str.contains(search, case=False, regex=False)]
    col1, col2, col3, col4 = st.columns(4)
    contracts = col1.multiselect("Contract", sorted(df["Contract"].unique()))
    payments = col2.multiselect("Payment method", sorted(df["PaymentMethod"].unique()))
    internet = col3.multiselect("Internet service", sorted(df["InternetService"].unique()))
    churn = col4.multiselect("Churned?", ["No", "Yes"])

    # An empty selection means "show all".
    if contracts:
        view = view[view["Contract"].isin(contracts)]
    if payments:
        view = view[view["PaymentMethod"].isin(payments)]
    if internet:
        view = view[view["InternetService"].isin(internet)]
    if churn:
        view = view[view["Churn"].isin(churn)]

    top = int(df["tenure"].max())
    low, high = st.slider("Tenure (months)", 0, top, (0, top))
    view = view[view["tenure"].between(low, high)]

    st.caption(f"{len(view):,} of {len(df):,} records")
    if view.empty:
        st.info("No customers match these filters.")
    else:
        table = view.assign(Status=view["Churn"].map({"Yes": "🔴 Churned", "No": "🟢 Retained"}))
        first = ["customerID", "Contract", "tenure", "MonthlyCharges",
                 "InternetService", "Status"]
        rest = [c for c in view.columns if c not in first and c != "Churn"]
        st.dataframe(table[first + rest], hide_index=True, width="stretch", height=450,
                     column_config={
                         "customerID": "Customer ID",
                         "tenure": st.column_config.NumberColumn("Tenure", format="%d mo"),
                         "MonthlyCharges": st.column_config.NumberColumn(
                             "Monthly charges", format=f"{config.CURRENCY}%.2f")})
        ui.csv_button(view, "Export CSV", "filtered_customers.csv")
