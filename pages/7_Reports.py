import pandas as pd
import streamlit as st

from src import config, insights, predict, ui

df = ui.safe(ui.get_data)
meta = ui.safe(ui.get_metadata)
scored = ui.safe(ui.get_scored).copy()
scored["risk"] = scored["probability"].apply(predict.risk_category)
ui.header("Decision support", "Business Insights & Reports",
          "Turn observed patterns into retention experiments.")

name = meta["selected_model"]
test = meta["models"][name]["test"]
churned = int((df["Churn"] == "Yes").sum())
left, right = st.columns(2)
with left:
    ui.dark(f'<div class="big">{churned / len(df):.1%}</div><b>Observed churn rate</b>'
            f"<div>{churned:,} churned customers across {len(df):,} records.</div>")
with right, ui.card("signal", "Model signal", f"Selected model: {name}"):
    st.write(f"Recall {test['recall']:.1%} · Precision {test['precision']:.1%} · "
             f"F1 {test['f1']:.3f} · ROC-AUC {test['roc_auc']:.3f} (test data)")
    top = pd.Series(meta["models"][name]["importance"]).nlargest(5)
    st.caption("Most relied-on features: " + ", ".join(top.index))

left, right = st.columns(2)
with left, ui.card("patterns", "Observed patterns", "What deserves investigation"):
    for column, label in [("Contract", "contract"), ("PaymentMethod", "payment method"),
                          ("InternetService", "internet service"),
                          ("TechSupport", "technical support")]:
        st.markdown("- " + insights.describe(df, column, label))
with right, ui.card("actions", "Retention playbook", "Possible next actions"):
    st.markdown("""
- **Month-to-month accounts:** test offers for longer contracts.
- **Early-tenure customers:** try onboarding check-ins in the first 12 months.
- **No tech support or security:** trial a bundle.
- **Electronic check users:** ask about payment friction and offer auto-pay.

Compare each with a control group before calling it effective.
""")

segments = (df.groupby(["Contract", "InternetService"])["Churn"]
            .agg(customers="size", churn_rate=lambda s: round((s == "Yes").mean() * 100, 1))
            .reset_index().query("customers >= 100")
            .sort_values("churn_rate", ascending=False))
with ui.card("segments", "Segments", "Customer segments requiring attention"):
    st.dataframe(segments, hide_index=True, width="stretch")
    st.caption("Churn rate in %. Segments under 100 customers are left out.")

active_high = scored[(scored["Churn"] == "No") & (scored["risk"] == "High")]
a, b, c = st.columns(3)
with a:
    ui.csv_button(segments, "Segment report", "segment_report.csv")
with b:
    ui.csv_button(active_high.sort_values("probability", ascending=False),
                  "High-risk current customers", "high_risk_customers.csv")
with c:
    ui.csv_button(pd.DataFrame([{"model": m, **{k: v for k, v in r["test"].items()
                                                if isinstance(v, float)}}
                                for m, r in meta["models"].items()]),
                  "Model metrics", "model_metrics.csv")
st.info("Observed relationships can guide questions and experiments. They are not proven causes.")
