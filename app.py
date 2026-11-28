import pandas as pd
import streamlit as st

from src.dashboard_data import get_dashboard_data
from src.explainability import ChurnExplainer
from src.model_artifact import MODEL_PATH, load_artifact, predict_churn
from src.validation import (
    MONTHLY_CHARGES_RANGE, TENURE_RANGE, TOTAL_CHARGES_RANGE, validate_customer_input)
from src import ui

st.set_page_config(page_title="Customer Churn Analytics", page_icon="📊", layout="wide")
ui.inject_css()


@st.cache_data(ttl=300)
def load_analytics():
    return get_dashboard_data()


@st.cache_resource
def load_model(mtime):
    # mtime is part of the cache key, so retraining reloads the model automatically.
    return load_artifact()


@st.cache_resource
def load_explainer(mtime):
    # Built from the same artifact as the model, keyed on the same file timestamp.
    return ChurnExplainer(load_model(mtime)[0])


def _model_mtime():
    return MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else None


def get_model():
    return load_model(_model_mtime())


# ---------------- Sidebar ----------------
st.sidebar.markdown("## 📊 Churn System")
st.sidebar.caption("Telecom customer analytics and prediction")
page = st.sidebar.radio("Navigation", ["Customer Analytics", "Churn Prediction"],
                        label_visibility="collapsed")
st.sidebar.divider()
try:
    _sidebar_artifact, _ = get_model()
    st.sidebar.caption(
        f"**Data** · SQL Server\n\n**Model** · {_sidebar_artifact['model_name']}\n\n"
        f"**Threshold** · {_sidebar_artifact['threshold']:.0%}\n\n"
        f"**Trained** · {_sidebar_artifact['trained_at'][:10]}")
except Exception:
    st.sidebar.caption("**Data** · SQL Server\n\n**Model** · not available")


# ---------------- Page 1: Analytics ----------------
if page == "Customer Analytics":
    ui.hero("Customer Analytics",
            "See which customer segments leave the most, based on live SQL Server queries.")
    try:
        data = load_analytics()
    except Exception as e:
        st.error(f"Could not load analytics from SQL Server: {e}")
        st.stop()

    o = data["overview"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total customers", f"{int(o['total_customers']):,}")
    c2.metric("Churned customers", f"{int(o['churned_customers']):,}")
    c3.metric("Churn rate", f"{float(o['churn_rate_pct']):.2f}%")
    c4.metric("Avg. monthly charges", f"${float(o['avg_monthly_charges']):.2f}")

    st.write("")
    st.subheader("Where customers churn")
    st.caption("The highest-risk segment in each chart is highlighted in red.")

    sections = [
        ("Contract", data["contract"], "Contract", "Contract type",
         ["Month-to-month", "One year", "Two year"],
         "Month-to-month customers churn far more than customers on longer contracts."),
        ("Tenure", data["tenure"], "tenure_group", "Tenure group",
         ["0-6 months", "7-12 months", "13-24 months", "25-48 months", "49-72 months"],
         "Churn is highest in the first six months, so early onboarding matters most."),
        ("Payment", data["payment"], "PaymentMethod", "Payment method",
         ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
         "Electronic check users churn the most. Check whether other traits explain this."),
    ]
    tabs = st.tabs([s[0] for s in sections])
    for tab, (_, df, col, label, order, note) in zip(tabs, sections):
        with tab:
            with st.container(border=True):
                st.plotly_chart(ui.churn_chart(df, col, order), width="stretch")
            ui.insight(note)
            with st.expander("View data table"):
                st.dataframe(df.rename(columns={
                    col: label, "total_customers": "Total customers",
                    "churned_customers": "Churned customers",
                    "churn_rate_pct": "Churn rate (%)"}),
                    hide_index=True, width="stretch")
    st.caption("Source: SQL Server. All figures are calculated with SQL queries.")


# ---------------- Page 2: Prediction ----------------
else:
    ui.hero("Churn Prediction",
            "Enter a customer profile to estimate how likely they are to leave.")
    try:
        artifact, artifact_warnings = get_model()
        threshold = artifact["threshold"]
        feature_columns = artifact["feature_columns"]
    except Exception as e:
        st.error(f"Could not load the trained model: {e}")
        st.stop()
    for w in artifact_warnings:
        st.warning(w)
    ui.pills([artifact["model_name"], f"Threshold {threshold:.0%}"])
    st.write("")

    YN = ["Yes", "No"]
    left, right = st.columns(2, gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Customer profile")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Has partner", YN)
            dependents = st.selectbox("Has dependents", YN)
            tenure = st.number_input("Tenure (months)", *TENURE_RANGE, 12)
        with st.container(border=True):
            st.markdown("#### Account and billing")
            contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless billing", YN)
            payment = st.selectbox("Payment method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly = st.number_input("Monthly charges ($)", *MONTHLY_CHARGES_RANGE, 70.0, 1.0)
            total = st.number_input("Total charges ($)", *TOTAL_CHARGES_RANGE, 840.0, 10.0,
                                    help="Usually about tenure × monthly charges.")

    with right:
        with st.container(border=True):
            st.markdown("#### Services")
            phone = st.selectbox("Phone service", YN)
            if phone == "Yes":
                lines = st.selectbox("Multiple lines", ["No", "Yes"])
            else:
                lines = "No phone service"
                st.caption("Multiple lines: no phone service")

            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                      "TechSupport", "StreamingTV", "StreamingMovies"]
            labels = ["Online security", "Online backup", "Device protection",
                      "Tech support", "Streaming TV", "Streaming movies"]
            if internet == "No":
                extras = {k: "No internet service" for k in addons}
                st.caption("Internet add-ons: no internet service")
            else:
                extras = {k: st.selectbox(l, YN) for k, l in zip(addons, labels)}

    predict = st.button("Predict churn", width="stretch")

    if predict:
        customer = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": lines, "InternetService": internet, **extras,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
        }
        input_df = pd.DataFrame([customer], columns=feature_columns)
        errors, warnings = validate_customer_input(input_df, feature_columns)

        for w in warnings:
            st.warning(w)
        if errors:
            for err in errors:
                st.error(err)
            st.stop()          # no prediction when the input is invalid

        prob, will_churn = predict_churn(artifact, input_df)

        st.divider()
        st.subheader("Prediction result")
        g, r = st.columns([1, 1], gap="large")
        with g:
            st.plotly_chart(ui.gauge(prob, threshold), width="stretch")
            st.caption("The white line marks the decision threshold.")
        with r:
            ui.result_card(will_churn)
            st.write("")
            m1, m2 = st.columns(2)
            m1.metric("Churn probability", f"{prob:.1%}")
            m2.metric("Decision threshold", f"{threshold:.0%}")
        st.caption("This is a model-based estimate, not a guarantee of future behavior.")

        st.divider()
        st.subheader("Why this prediction?")
        try:
            explanation = load_explainer(_model_mtime()).explain(input_df)
        except Exception as e:
            st.warning(f"The prediction is valid, but its explanation could not be generated: {e}")
            st.stop()

        contributions = explanation["contributions"]
        up = contributions[contributions["contribution"] > 0].head(3)
        down = contributions[contributions["contribution"] < 0].head(3)
        a, b = st.columns(2, gap="large")
        with a:
            st.markdown("**Raising churn risk**")
            for _, f in up.iterrows():
                st.markdown(f"- {f['label']}: **{f['value']}**")
        with b:
            st.markdown("**Lowering churn risk**")
            for _, f in down.iterrows():
                st.markdown(f"- {f['label']}: **{f['value']}**")

        with st.container(border=True):
            st.plotly_chart(ui.shap_chart(contributions), width="stretch")
        st.caption(
            f"SHAP values compare this customer with an average customer profile "
            f"(baseline churn probability {explanation['base_probability']:.1%}). "
            "Bars are contributions in log-odds; together with the baseline they add up "
            "exactly to the predicted probability. They describe the model's reasoning, "
            "not causes of churn.")
        with st.expander("All feature contributions"):
            st.dataframe(
                contributions[["label", "value", "contribution", "direction"]].rename(columns={
                    "label": "Feature", "value": "Customer value",
                    "contribution": "Impact (log-odds)", "direction": "Effect"}),
                hide_index=True, width="stretch")