import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Customer retention desk", layout="wide")
st.title("Customer retention desk")
st.caption("Find customers likely to leave, and see why.")


def call(path, payload):
    try:
        r = requests.post(API + path, json=payload, timeout=60)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"Could not get a prediction. Check that the API is running and the data is valid. ({e})")
        st.stop()


single, batch = st.tabs(["One customer", "Upload CSV and dashboard"])

with single:
    with st.form("customer"):
        a, b, c = st.columns(3)
        yn = ["No", "Yes"]
        d = {
            "gender": a.selectbox("Gender", ["Female", "Male"]),
            "SeniorCitizen": int(a.selectbox("Senior citizen", yn) == "Yes"),
            "Partner": a.selectbox("Partner", yn),
            "Dependents": a.selectbox("Dependents", yn),
            "tenure": a.slider("Months with us", 0, 72, 5),
            "Contract": a.selectbox("Contract", ["Month-to-month", "One year", "Two year"]),
            "PaymentMethod": a.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]),
            "PaperlessBilling": a.selectbox("Paperless billing", yn),
            "PhoneService": b.selectbox("Phone service", ["Yes", "No"]),
            "MultipleLines": b.selectbox("Multiple lines", ["No", "Yes", "No phone service"]),
            "InternetService": b.selectbox("Internet", ["Fiber optic", "DSL", "No"]),
            "MonthlyCharges": b.number_input("Monthly charges", 0.0, 200.0, 80.0),
            "TotalCharges": b.number_input("Total charges", 0.0, 10000.0, 400.0),
        }
        for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
            d[col] = c.selectbox(col, ["No", "Yes", "No internet service"])
        go = st.form_submit_button("Check churn risk", type="primary")
    if go:
        res = call("/predict", d)
        x, y = st.columns(2)
        x.metric("Chance of leaving (model score)", f"{res['probability']:.0%}")
        y.metric("Risk level", res["risk"])
        st.subheader("Why this score")
        reasons = pd.DataFrame(res["reasons"]).set_index("feature")
        st.bar_chart(reasons, horizontal=True)
        st.caption("Positive values push towards leaving, negative towards staying.")
        st.session_state["last_customer"] = d

    if "last_customer" in st.session_state:
        st.subheader("Retention advice")
        question = st.text_input("Ask about this customer (optional)", placeholder="What offer should we make?")
        if st.button("Get advice"):
            adv = call("/advice", {"customer": st.session_state["last_customer"], "question": question})
            if adv["llm_answer"]:
                st.markdown(adv["llm_answer"])
            else:
                st.info("No LLM key set, so these are the matching playbook tips.")
            if not adv["tips"]:
                st.write("No playbook tips matched this customer.")
            for tip in adv["tips"]:
                with st.expander(tip["title"]):
                    st.write(tip["text"])

with batch:
    file = st.file_uploader("Customer CSV (same columns as the Telco dataset)", type="csv")
    if file:
        df = pd.read_csv(file)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
        out = df.join(pd.DataFrame(call("/predict-batch", df.to_dict("records")))).sort_values("probability", ascending=False)
        a, b, c = st.columns(3)
        a.metric("Customers", len(out))
        b.metric("Flagged to contact", int(out["will_churn"].sum()))
        c.metric("Monthly revenue at risk", f"{out.loc[out['will_churn'], 'MonthlyCharges'].sum():,.0f}")
        st.subheader("Risk by contract type (average score)")
        st.bar_chart(out.groupby("Contract")["probability"].mean())
        st.dataframe(out, use_container_width=True)
        st.download_button("Download scored CSV", out.to_csv(index=False), "scored.csv")
