import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="AI Risk Manager", page_icon="🛡️", layout="wide")

@st.cache_resource
def build_model():
    rng = np.random.default_rng(42)
    n = 5000
    amount = rng.lognormal(mean=7.0, sigma=1.0, size=n)
    velocity = rng.poisson(2.2, n)
    failed_attempts = rng.poisson(0.8, n)
    account_age_days = rng.integers(1, 1800, n)
    device_changes = rng.poisson(0.35, n)
    international = rng.binomial(1, 0.18, n)
    new_device = rng.binomial(1, 0.22, n)

    risk_signal = (
        0.55 * (amount > np.percentile(amount, 90))
        + 0.75 * (velocity >= 6)
        + 0.65 * (failed_attempts >= 3)
        + 0.55 * (account_age_days < 30)
        + 0.70 * (device_changes >= 2)
        + 0.45 * international
        + 0.55 * new_device
        + rng.normal(0, 0.35, n)
    )
    y = (risk_signal > 1.45).astype(int)

    X = pd.DataFrame({
        "amount": amount,
        "velocity": velocity,
        "failed_attempts": failed_attempts,
        "account_age_days": account_age_days,
        "device_changes": device_changes,
        "international": international,
        "new_device": new_device,
    })

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=180, max_depth=9, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)

    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.50).astype(int)

    metrics = {
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "matrix": confusion_matrix(y_test, pred).tolist(),
    }
    return model, metrics

model, metrics = build_model()

st.title("🛡️ AI Risk Manager")
st.caption("Defensive payment-risk detection prototype for suspicious transaction screening")

with st.sidebar:
    st.header("Transaction")
    amount = st.number_input("Amount (₹)", min_value=1.0, value=2500.0, step=100.0)
    velocity = st.number_input("Transactions in last 10 min", min_value=0, value=2, step=1)
    failed_attempts = st.number_input("Failed payment attempts", min_value=0, value=0, step=1)
    account_age_days = st.number_input("Account age (days)", min_value=1, value=180, step=1)
    device_changes = st.number_input("Device changes in 24h", min_value=0, value=0, step=1)
    international = st.selectbox("International transaction?", ["No", "Yes"])
    new_device = st.selectbox("New device?", ["No", "Yes"])
    check = st.button("🔎 Assess Risk", use_container_width=True)

if check:
    x = pd.DataFrame([{
        "amount": amount,
        "velocity": velocity,
        "failed_attempts": failed_attempts,
        "account_age_days": account_age_days,
        "device_changes": device_changes,
        "international": int(international == "Yes"),
        "new_device": int(new_device == "Yes"),
    }])

    risk_probability = float(model.predict_proba(x)[0, 1])
    risk_score = round(risk_probability * 100, 1)

    if risk_score >= 70:
        level = "HIGH RISK"
        action = "Hold for manual review"
    elif risk_score >= 40:
        level = "MEDIUM RISK"
        action = "Step-up verification"
    else:
        level = "LOW RISK"
        action = "Allow and monitor"

    reasons = []
    if amount > 10000:
        reasons.append("Unusually high transaction amount")
    if velocity >= 6:
        reasons.append("High transaction velocity")
    if failed_attempts >= 3:
        reasons.append("Multiple failed payment attempts")
    if account_age_days < 30:
        reasons.append("New account")
    if device_changes >= 2:
        reasons.append("Multiple device changes")
    if international == "Yes":
        reasons.append("International transaction")
    if new_device == "Yes":
        reasons.append("New device")

    st.subheader("Risk Assessment")
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk Score", f"{risk_score}/100")
    c2.metric("Risk Level", level)
    c3.metric("Recommended Action", action)

    st.progress(min(risk_probability, 1.0))

    st.subheader("Why was this flagged?")
    if reasons:
        for r in reasons:
            st.write("•", r)
    else:
        st.success("No major rule-based risk signals detected.")

    st.info(
        "Decision design: ML estimates risk probability, while transparent rules explain "
        "the main contributing signals. This prototype is defensive only and does not "
        "perform any payment, blocking, or offensive action."
    )

st.divider()
st.subheader("Model evaluation")
m1, m2, m3 = st.columns(3)
m1.metric("Precision", f"{metrics['precision']:.2%}")
m2.metric("Recall", f"{metrics['recall']:.2%}")
m3.metric("F1 Score", f"{metrics['f1']:.2%}")

st.caption("Metrics are measured on a held-out synthetic test set generated with a fixed random seed.")
