"""Design layer: CSS, charts and small HTML components."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ACCENT, DANGER, OK, MUTED = "#8B7CFF", "#FF6B6B", "#3DDBB0", "#8A93AD"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Plus Jakarta Sans', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 500px at 85% -10%, #1b1f3a 0%, transparent 60%), #0A0D16; }}
.block-container {{ padding-top: 2rem; max-width: 1150px; }}
#MainMenu, footer {{ visibility: hidden; }}
h1, h2, h3 {{ letter-spacing: -0.02em; }}

section[data-testid="stSidebar"] {{ background: #0D111D; border-right: 1px solid #1c2236; }}

/* KPI cards */
div[data-testid="stMetric"] {{
  background: #121726; border: 1px solid #1f2640; border-radius: 14px;
  padding: 18px 20px; }}
div[data-testid="stMetric"] label {{ color: {MUTED}; }}
div[data-testid="stMetricValue"] {{ font-weight: 700; }}

/* bordered containers = cards */
div[data-testid="stVerticalBlockBorderWrapper"] {{
  background: #0F1422; border-color: #1f2640 !important; border-radius: 14px; }}

/* tabs */
button[data-baseweb="tab"] {{ font-weight: 600; }}

/* primary button */
.stButton > button {{
  background: linear-gradient(135deg, {ACCENT}, #5B6CFF); color: white; border: 0;
  border-radius: 12px; padding: .7rem 1.2rem; font-weight: 700; }}
.stButton > button:hover {{ filter: brightness(1.12); color: white; }}

/* custom components */
.hero h1 {{ font-size: 2.3rem; margin: 0; font-weight: 800; }}
.hero p {{ color: {MUTED}; margin: .3rem 0 1.4rem; max-width: 60ch; }}
.insight {{ border-left: 3px solid {ACCENT}; background: #121726; border-radius: 0 12px 12px 0;
  padding: 12px 16px; color: #c9cfe3; margin-top: .5rem; }}
.result {{ border-radius: 16px; padding: 22px 26px; border: 1px solid; }}
.result h2 {{ margin: 0 0 4px; }}
.result p {{ margin: 0; color: #c9cfe3; }}
.pill {{ display:inline-block; padding: 3px 12px; border-radius: 99px; font-size:.8rem;
  font-weight:600; background:#1a2036; color:{MUTED}; margin-right:6px; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def insight(text):
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


def pills(items):
    st.markdown("".join(f'<span class="pill">{i}</span>' for i in items),
                unsafe_allow_html=True)


def churn_chart(df, category_column, category_order=None):
    """Horizontal churn-rate bars; the highest segment is highlighted."""
    df = df.copy()
    top = df["churn_rate_pct"].idxmax()
    df["_c"] = [DANGER if i == top else ACCENT for i in df.index]
    fig = px.bar(df, x="churn_rate_pct", y=category_column, orientation="h",
                 custom_data=["total_customers", "churned_customers"])
    fig.update_traces(
        marker_color=df["_c"], marker_cornerradius=6,
        text=df["churn_rate_pct"], texttemplate="%{x:.2f}%",
        textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Churn rate: %{x:.2f}%<br>"
                      "Customers: %{customdata[0]:,}<br>"
                      "Churned: %{customdata[1]:,}<extra></extra>")
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", color="#c9cfe3"),
        height=max(300, len(df) * 70 + 90), margin=dict(l=10, r=70, t=10, b=30),
        xaxis=dict(title="Churn rate", ticksuffix="%", gridcolor="#1c2236",
                   range=[0, float(df["churn_rate_pct"].max()) * 1.25]),
        yaxis=dict(title="", autorange="reversed",
                   categoryorder="array" if category_order else "trace",
                   categoryarray=category_order),
        showlegend=False)
    return fig


def gauge(probability, threshold):
    color = DANGER if probability >= threshold else OK
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        number=dict(suffix="%", valueformat=".1f", font=dict(size=44, color="#E8EBF5")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=MUTED),
            bar=dict(color=color, thickness=0.28), bgcolor="#121726", borderwidth=0,
            threshold=dict(line=dict(color="white", width=3), thickness=0.8,
                           value=threshold * 100))))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Plus Jakarta Sans"))
    return fig


def shap_chart(contributions, top_n=10):
    """Horizontal bars of the largest SHAP contributions (log-odds)."""
    df = contributions.head(top_n).iloc[::-1]
    colors = [DANGER if c >= 0 else OK for c in df["contribution"]]
    fig = go.Figure(go.Bar(
        x=df["contribution"], y=df["label"] + " = " + df["value"], orientation="h",
        marker_color=colors, marker_cornerradius=6, customdata=df["direction"],
        hovertemplate="<b>%{y}</b><br>%{customdata}<br>Impact: %{x:+.3f} log-odds<extra></extra>"))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", color="#c9cfe3"),
        height=max(300, len(df) * 38 + 80), margin=dict(l=10, r=20, t=10, b=40),
        xaxis=dict(title="← lowers churn risk   ·   raises churn risk →",
                   gridcolor="#1c2236", zerolinecolor=MUTED),
        yaxis=dict(title=""), showlegend=False)
    return fig


def result_card(will_churn):
    color, bg = (DANGER, "rgba(255,107,107,.08)") if will_churn else (OK, "rgba(61,219,176,.08)")
    title = "Likely to churn" if will_churn else "Likely to stay"
    body = ("Churn probability is at or above the decision threshold."
            if will_churn else "Churn probability is below the decision threshold.")
    st.markdown(f'<div class="result" style="border-color:{color};background:{bg}">'
                f'<h2 style="color:{color}">{title}</h2><p>{body}</p></div>',
                unsafe_allow_html=True)