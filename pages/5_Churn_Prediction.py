import plotly.express as px
import streamlit as st

from src import config, insights, predict, ui

df = ui.safe(ui.get_data)
meta = ui.safe(ui.get_metadata)
ui.header("Individual prediction", "Predict Churn",
          "Run a real prediction through a trained pipeline.")

yes_no = ["No", "Yes"]
form, output = st.columns([3, 2])
c = {}  # the customer's details, one entry per model feature

with form, ui.card("form", "Customer profile", "Customer attributes"):
    col1, col2, col3 = st.columns(3)

    with col1:
        c["gender"] = st.selectbox("Gender", ["Female", "Male"])
        c["SeniorCitizen"] = st.selectbox("Senior citizen", yes_no)
        c["Partner"] = st.selectbox("Partner", yes_no)
        c["Dependents"] = st.selectbox("Dependents", yes_no)
        c["tenure"] = st.number_input("Tenure (months)", 0, 120, 8)
        c["Contract"] = st.selectbox("Contract",
                                     ["Month-to-month", "One year", "Two year"])

    with col2:
        c["PhoneService"] = st.selectbox("Phone service", ["Yes", "No"])
        lines = yes_no if c["PhoneService"] == "Yes" else ["No phone service"]
        c["MultipleLines"] = st.selectbox("Multiple lines", lines)
        c["InternetService"] = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        # Internet add-ons only make sense when the customer has internet.
        addon = yes_no if c["InternetService"] != "No" else ["No internet service"]
        c["OnlineSecurity"] = st.selectbox("Online security", addon)
        c["OnlineBackup"] = st.selectbox("Online backup", addon)
        c["DeviceProtection"] = st.selectbox("Device protection", addon)

    with col3:
        c["TechSupport"] = st.selectbox("Tech support", addon)
        c["StreamingTV"] = st.selectbox("Streaming TV", addon)
        c["StreamingMovies"] = st.selectbox("Streaming movies", addon)
        c["PaperlessBilling"] = st.selectbox("Paperless billing", ["Yes", "No"])
        c["PaymentMethod"] = st.selectbox(
            "Payment method", ["Electronic check", "Mailed check",
                               "Bank transfer (automatic)", "Credit card (automatic)"])
        c["MonthlyCharges"] = st.number_input("Monthly charges", 0.0, 500.0, 79.85, 1.0)
        c["TotalCharges"] = st.number_input("Total charges", 0.0, 50000.0, 639.0, 10.0)

    names = list(meta["models"])
    name = st.selectbox("Model", names, index=names.index(meta["selected_model"]))
    clicked = st.button("Predict churn", type="primary", icon=":material/target:")

with output, ui.card("result", "Model output", "Prediction"):
    errors = predict.validate(c) if clicked else []
    if not clicked:
        st.info("Complete the profile and press Predict churn to see the result.")
    elif errors:
        for error in errors:
            st.error(error)
    else:
        if c["tenure"] > df["tenure"].max() or not (
                df["MonthlyCharges"].min() <= c["MonthlyCharges"]
                <= df["MonthlyCharges"].max()):
            st.warning("Some values are outside the training range. Treat with care.")
        model = ui.safe(ui.get_model, name)
        threshold = meta["models"][name]["threshold"]
        result = predict.predict_one(model, c, threshold)
        x, y, z = st.columns(3)
        x.metric("Churn", result["churn"])
        y.metric("Probability", f"{result['probability']:.1%}")
        z.metric("Risk", result["risk"])
        st.progress(result["probability"])
        st.caption(f"Churn is 'Yes' from {threshold:.0%}. Risk is Medium from "
                   f"{config.MEDIUM_RISK:.0%} and High from {config.HIGH_RISK:.0%}.")

        st.markdown("**What influenced this estimate**")
        effects = predict.explain(model, c, meta["baseline"]).head(8)
        effects["points"] = effects["effect"] * 100
        ui.show(px.bar(effects.iloc[::-1], x="points", y="feature", orientation="h",
                       hover_data=["customer_value", "typical_value"],
                       color_discrete_sequence=[ui.BLUE],
                       labels={"points": "Percentage points", "feature": ""}))
        st.caption("Change versus a typical value, one feature at a time. Not causes.")

        st.markdown("**Retention ideas to investigate**")
        if result["risk"] == "Low":
            st.write("Low estimated risk. No priority action is needed.")
        else:
            for idea in insights.suggestions(c):
                st.markdown(f"- {idea}")
