"""ChurnGuard entry point. Run: streamlit run app.py"""
import streamlit as st

from src import ui

st.set_page_config(page_title="ChurnGuard", page_icon="🛡️", layout="wide")
ui.load_css()
st.logo("assets/logo.svg", size="large")

pages = {"Workspace": [
    st.Page("pages/1_Dashboard.py", title="Overview", icon=":material/dashboard:",
            default=True),
    st.Page("pages/2_Data_Explorer.py", title="Customer Explorer", icon=":material/group:"),
    st.Page("pages/3_EDA_Analysis.py", title="Churn Analytics", icon=":material/bar_chart:"),
    st.Page("pages/4_Model_Comparison.py", title="Model Performance",
            icon=":material/psychology:"),
    st.Page("pages/5_Churn_Prediction.py", title="Predict Churn", icon=":material/target:"),
    st.Page("pages/6_Risk_Analysis.py", title="High-Risk Customers", icon=":material/speed:"),
    st.Page("pages/7_Reports.py", title="Insights & Reports", icon=":material/description:"),
]}
page = st.navigation(pages)
df = ui.safe(ui.get_data)
st.sidebar.markdown(f"✅ **Dataset connected**  \n{len(df):,} customers analysed")
st.sidebar.caption("Educational risk prioritisation. No causal or time-horizon claim.")
page.run()
