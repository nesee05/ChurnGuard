"""Look and feel, cached loaders and small reusable page parts."""
from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from src import config, predict, preprocessing

NAVY, BLUE, TEAL, RED, AMBER = "#111c33", "#2f80ed", "#1bb5a5", "#ee6b73", "#f4b740"
STATUS_COLORS = {"Churned": RED, "Retained": TEAL}
RISK_COLORS = {"High": RED, "Medium": AMBER, "Low": TEAL}


def load_css():
    """Apply the styles kept in assets/style.css."""
    css = (config.ROOT / "assets" / "style.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_data
def get_data() -> pd.DataFrame:
    return preprocessing.load_data()


@st.cache_data
def get_metadata() -> dict:
    return predict.load_metadata()


@st.cache_resource
def get_model(name: str):
    return predict.load_model(name)


@st.cache_data
def get_scored() -> pd.DataFrame:
    if not config.SCORES_PATH.exists():
        raise FileNotFoundError("Scores not found. Run: python -m src.train")
    return get_data().merge(pd.read_csv(config.SCORES_PATH), on=config.ID_COL,
                            validate="one_to_one")


def safe(loader, *args):
    """Run a loader and show a readable message if it fails."""
    try:
        return loader(*args)
    except (FileNotFoundError, ValueError) as err:
        st.error(str(err))
        st.stop()


def header(eyebrow: str, title: str, subtitle: str):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div><div class="hero">{title}</div>'
                f'<div class="sub">{subtitle}</div>', unsafe_allow_html=True)


def kpi(column, icon: str, color: str, label: str, value: str, note: str):
    column.markdown(
        f'<div class="kpi"><span class="icon" style="background:{color}22;color:{color}">'
        f'{icon}</span><div class="label">{label}</div><div class="value">{value}</div>'
        f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


def dark(html: str):
    st.markdown(f'<div class="dark">{html}</div>', unsafe_allow_html=True)


def card(key: str, eyebrow: str, title: str):
    """A white rounded box. Use as: with ui.card(...):"""
    box = st.container(border=True, key=f"card_{key}")
    box.markdown(f'<div class="eyebrow">{eyebrow}</div><b>{escape(title)}</b>',
                 unsafe_allow_html=True)
    return box


def show(fig, height: int = 300):
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=15, b=5),
                      paper_bgcolor="white", plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.2, title=None))
    fig.update_yaxes(gridcolor="#e6ebf2")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def rate_chart(table: pd.DataFrame, x: str, color: str = TEAL):
    fig = px.bar(table, x=x, y="churn_rate", text_auto=".1f", hover_data=["customers"],
                 color_discrete_sequence=[color],
                 labels={"churn_rate": "Churn rate (%)", x: ""})
    show(fig)


def confusion_boxes(matrix: list):
    """Four coloured boxes: correct results in green, mistakes in orange."""
    (stayed_right, false_alarm), (missed, caught) = matrix
    st.markdown(
        '<div class="matrix">'
        f'<div class="cell good">{stayed_right}<small>True stay</small></div>'
        f'<div class="cell bad">{false_alarm}<small>False alarm</small></div>'
        f'<div class="cell bad">{missed}<small>Missed churner</small></div>'
        f'<div class="cell good">{caught}<small>Caught churner</small></div>'
        "</div>", unsafe_allow_html=True)


def donut(names: list, values: list, colors: dict):
    fig = px.pie(names=names, values=values, hole=0.68, color=names,
                 color_discrete_map=colors)
    show(fig)


def csv_button(df: pd.DataFrame, label: str, filename: str):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), filename,
                       "text/csv", icon=":material/download:")
