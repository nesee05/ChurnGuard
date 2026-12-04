import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config, ui

meta = ui.safe(ui.get_metadata)
models, selected = meta["models"], meta["selected_model"]
ui.header("Model evaluation", "Model Performance",
          f"Trained on {meta['train_rows']:,} customers, tested on {meta['test_rows']:,}. "
          "Recall matters when missing a churner is costly.")
st.success(f"Selected: {selected} (higher cross-validated ROC-AUC on training data)")

def model_card(column, name, key):
    """Scores and confusion matrix for one model."""
    result = models[name]
    test = result["test"]
    badge = "In use" if name == selected else "Compared"
    with column, ui.card(key, f"Classifier · {badge}", name):
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Accuracy", f"{test['accuracy']:.3f}")
        col2.metric("Precision", f"{test['precision']:.3f}")
        col3.metric("Recall", f"{test['recall']:.3f}")
        col4.metric("F1", f"{test['f1']:.3f}")
        col5.metric("ROC-AUC", f"{test['roc_auc']:.3f}")
        ui.confusion_boxes(test["confusion_matrix"])
        st.caption(f"Test data. Churn cut-off: {result['threshold']:.0%}.")


def curve_card(column, key, x, y, title, x_title, y_title):
    """One chart with a line for each model."""
    with column, ui.card(key, "Holdout evaluation", title):
        fig = go.Figure()
        for name, result in models.items():
            points = result["test"][key]
            fig.add_trace(go.Scatter(x=points[x], y=points[y], name=name))
        fig.update_layout(xaxis_title=x_title, yaxis_title=y_title)
        ui.show(fig, height=360)


left, right = st.columns(2)
model_card(left, "Logistic Regression", "logistic")
model_card(right, "Random Forest", "forest")

left, right = st.columns(2)
curve_card(left, "roc_curve", "fpr", "tpr", "ROC curve",
           "False positive rate", "True positive rate")
curve_card(right, "pr_curve", "recall", "precision", "Precision-recall curve",
           "Recall", "Precision")

with ui.card("importance", "Model explanation", "Feature importance"):
    name = st.selectbox("Model", list(models), index=list(models).index(selected))
    imp = pd.Series(models[name]["importance"]).sort_values().tail(12)
    ui.show(px.bar(x=imp.values, y=imp.index, orientation="h",
                   color_discrete_sequence=[ui.BLUE],
                   labels={"x": "Drop in ROC-AUC when shuffled", "y": ""}), height=400)
    st.caption("Importance shows what the model relies on, not what causes churn.")

with ui.card("cv", "Used for model selection", "Cross-validation on training data"):
    table = pd.DataFrame({n: r["cv"] for n, r in models.items()}).T
    st.dataframe(table.style.format("{:.3f}"), width="stretch")

ui.dark(f"<b>How to read this evaluation</b><ol>"
        f"<li>{1 - config.TEST_SIZE:.0%}/{config.TEST_SIZE:.0%} stratified split, "
        f"random_state={config.RANDOM_STATE}.</li>"
        "<li>Preprocessing is fitted on training data only, inside each pipeline.</li>"
        "<li>Logistic Regression is simpler to explain; Random Forest can capture "
        "interactions. Their scores here are very close.</li></ol>")
