import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="AI Risk Manager | Command Center", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

FEATURES = ["amount", "velocity", "failed_attempts", "account_age_days", "device_changes", "international", "new_device"]
DISPLAY = {"amount":"Transaction amount", "velocity":"Transactions / 10 min", "failed_attempts":"Failed attempts", "account_age_days":"Account age (days)", "device_changes":"Device changes", "international":"International", "new_device":"New device"}

@st.cache_resource
def build_model():
    rng = np.random.default_rng(42)
    n = 5000
    amount = rng.lognormal(mean=7.0, sigma=1.0, size=n)
    velocity = rng.poisson(2.2, n)
    failed = rng.poisson(0.8, n)
    age = rng.integers(1, 1800, n)
    devices = rng.poisson(0.35, n)
    intl = rng.binomial(1, 0.18, n)
    new = rng.binomial(1, 0.22, n)
    amount_limit = float(np.percentile(amount, 90))
    signal = (0.55*(amount > amount_limit) + 0.75*(velocity >= 6) + 0.65*(failed >= 3)
              + 0.55*(age < 30) + 0.70*(devices >= 2) + 0.45*intl + 0.55*new
              + rng.normal(0, 0.35, n))
    y = (signal > 1.45).astype(int)
    X = pd.DataFrame({"amount":amount, "velocity":velocity, "failed_attempts":failed,
                      "account_age_days":age, "device_changes":devices, "international":intl, "new_device":new})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=180, max_depth=9, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = (model.predict_proba(X_test)[:,1] >= 0.5).astype(int)
    metrics = {"precision":precision_score(y_test,pred,zero_division=0),
               "recall":recall_score(y_test,pred,zero_division=0),
               "f1":f1_score(y_test,pred,zero_division=0),
               "matrix":confusion_matrix(y_test,pred).tolist(),
               "test_size":len(y_test)}
    return model, metrics, amount_limit

model, metrics, AMOUNT_LIMIT = build_model()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#070b13;--surface:#101827;--line:rgba(135,164,196,.16);--muted:#8293aa;--cyan:#4de1d2;--blue:#6b8cff;}
.stApp{background:radial-gradient(ellipse at 82% -8%,rgba(48,91,180,.24),transparent 35%),radial-gradient(ellipse at 0% 15%,rgba(22,170,157,.12),transparent 32%),#070b13;color:#edf4ff;font-family:'Manrope',sans-serif}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1523,#080e18);border-right:1px solid var(--line)}
.block-container{padding:2rem 2.3rem 3rem;max-width:1600px}
header[data-testid="stHeader"]{background:transparent}
.hero{position:relative;overflow:hidden;padding:34px 36px;border:1px solid rgba(107,140,255,.28);border-radius:24px;background:linear-gradient(115deg,rgba(20,36,62,.98),rgba(11,23,37,.94) 58%,rgba(11,44,49,.92));margin-bottom:22px;box-shadow:0 22px 70px rgba(0,0,0,.22)}
.hero:after{content:"";position:absolute;width:340px;height:340px;right:-85px;top:-180px;border:1px solid rgba(77,225,210,.25);border-radius:50%;box-shadow:0 0 0 35px rgba(77,225,210,.025),0 0 0 75px rgba(77,225,210,.02)}
.hero h1{font-size:2.45rem;letter-spacing:-.07em;font-weight:800;margin:5px 0 0;color:#f5f8ff}
.hero p{color:#a7b9d2;margin:.55rem 0 0;font-size:.95rem}
.hero-kicker{font:500 .72rem 'DM Mono',monospace;letter-spacing:.18em;color:var(--cyan);text-transform:uppercase}
.kpi{position:relative;background:linear-gradient(145deg,rgba(22,34,54,.96),rgba(12,21,35,.96));border:1px solid var(--line);padding:19px 20px;border-radius:18px;min-height:112px;box-shadow:inset 0 1px rgba(255,255,255,.035);transition:transform .2s,border-color .2s}
.kpi:hover{transform:translateY(-3px);border-color:rgba(77,225,210,.42)}
.kpi-label{color:#8fa2bd;font:500 .7rem 'DM Mono',monospace;text-transform:uppercase;letter-spacing:.13em}
.kpi-value{font-size:1.55rem;font-weight:800;letter-spacing:-.04em;color:#f3f7ff;margin-top:12px}
.panel{background:linear-gradient(145deg,rgba(19,31,49,.94),rgba(12,21,34,.96));border:1px solid var(--line);border-radius:19px;padding:20px 22px;margin:10px 0;box-shadow:0 12px 35px rgba(0,0,0,.12)}
.small-muted{color:var(--muted);font-size:.88rem}
div.stButton>button,div.stDownloadButton>button{border-radius:12px;border:1px solid rgba(77,225,210,.48);background:linear-gradient(110deg,#126c70,#245b91);color:white;font-weight:800;min-height:2.8rem;transition:all .2s}
div.stButton>button:hover,div.stDownloadButton>button:hover{background:linear-gradient(110deg,#168d89,#376fbd);border-color:#70f4df;color:white;transform:translateY(-1px)}
[data-testid="stMetric"]{background:rgba(19,31,49,.9);border:1px solid var(--line);padding:15px;border-radius:15px}
[data-testid="stTabs"] button{font-weight:700;color:#9fb0c7}
[data-testid="stTabs"] button[aria-selected="true"]{color:#58e5d5;border-bottom:2px solid #58e5d5}
[data-testid="stDataFrame"],[data-testid="stFileUploader"]{border:1px solid var(--line);border-radius:15px;overflow:hidden}
input,textarea,[data-baseweb="select"]{border-radius:10px!important}
h1,h2,h3{color:#edf4ff;letter-spacing:-.035em}
hr{border-color:var(--line)}
@media(max-width:800px){.block-container{padding:1rem}.hero{padding:24px}.hero h1{font-size:1.8rem}.kpi-value{font-size:1.2rem}}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="hero-kicker">◈ PAYMENT INTELLIGENCE / LIVE WORKSPACE</div><h1>AI RISK MANAGER</h1><p>Intelligent transaction screening · Explainable risk signals · Human-in-the-loop decisions</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ◈ Control panel")
    st.caption("Configure a transaction and run the risk engine.")
    with st.form("risk_form"):
        amount = st.number_input("Transaction amount (₹)", min_value=1.0, max_value=10000000.0, value=2500.0, step=500.0)
        velocity = st.number_input("Transactions in last 10 min", min_value=0, max_value=500, value=2)
        failed = st.number_input("Failed payment attempts", min_value=0, max_value=100, value=0)
        age = st.number_input("Account age (days)", min_value=1, max_value=20000, value=180)
        devices = st.number_input("Device changes in 24h", min_value=0, max_value=100, value=0)
        intl = st.selectbox("International transaction", ["No","Yes"])
        new_device = st.selectbox("New device", ["No","Yes"])
        submitted = st.form_submit_button("⚡ ASSESS TRANSACTION", use_container_width=True)

def assess(frame):
    clean = frame[FEATURES].copy()
    for col in FEATURES:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean = clean.replace([np.inf,-np.inf], np.nan)
    if clean.isna().any().any():
        raise ValueError("Some transaction fields are missing or not numeric.")
    if (clean[["amount","account_age_days"]] <= 0).any().any() or (clean[["velocity","failed_attempts","device_changes"]] < 0).any().any():
        raise ValueError("Amount and account age must be positive; activity counts cannot be negative.")
    clean["international"] = clean["international"].astype(int)
    clean["new_device"] = clean["new_device"].astype(int)
    probs = model.predict_proba(clean[FEATURES])[:,1]
    rows=[]
    for (_, row), prob in zip(clean.iterrows(), probs):
        score = round(float(prob)*100,1)
        level = "HIGH" if score >= 70 else ("MEDIUM" if score >= 40 else "LOW")
        action = {"HIGH":"Hold for manual review","MEDIUM":"Step-up verification","LOW":"Allow and monitor"}[level]
        reasons=[]
        if row.amount > AMOUNT_LIMIT: reasons.append(f"Amount above synthetic training threshold (₹{AMOUNT_LIMIT:,.0f})")
        if row.velocity >= 6: reasons.append("High transaction velocity (6+ in 10 minutes)")
        if row.failed_attempts >= 3: reasons.append("Repeated failed payment attempts")
        if row.account_age_days < 30: reasons.append("Recently created account (under 30 days)")
        if row.device_changes >= 2: reasons.append("Multiple device changes in 24 hours")
        if row.international == 1: reasons.append("International transaction")
        if row.new_device == 1: reasons.append("New device detected")
        rows.append({"risk_score":score,"risk_level":level,"recommended_action":action,
                     "risk_signals":"; ".join(reasons) if reasons else "No configured rule-based signals"})
    result = clean.reset_index(drop=True).copy()
    return pd.concat([result,pd.DataFrame(rows)],axis=1)

if "history" not in st.session_state: st.session_state.history = []
if submitted:
    single = pd.DataFrame([{"amount":amount,"velocity":velocity,"failed_attempts":failed,"account_age_days":age,
                            "device_changes":devices,"international":int(intl=="Yes"),"new_device":int(new_device=="Yes")}])
    try:
        result = assess(single).iloc[0].to_dict()
        st.session_state.latest = result
        st.session_state.history.insert(0, result)
        st.session_state.history = st.session_state.history[:100]
    except ValueError as e:
        st.error(str(e))

latest = st.session_state.get("latest")
history = pd.DataFrame(st.session_state.history)

k1,k2,k3,k4 = st.columns(4)
for col,label,value in [(k1,"MODEL","Random Forest"),(k2,"TRAINING SAMPLES","5,000 synthetic"),(k3,"TEST PRECISION",f"{metrics['precision']:.1%}"),(k4,"SCREENED THIS SESSION",str(len(history)))]:
    col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>',unsafe_allow_html=True)

tabs = st.tabs(["◈ Risk overview","◎ 3D system map","▤ Batch screening","◫ Analytics & model"])

with tabs[0]:
    left,right = st.columns([1.05,1.3])
    with left:
        st.subheader("Latest risk assessment")
        if latest:
            color = {"LOW":"#25c99a","MEDIUM":"#f4b942","HIGH":"#ff6378"}[latest["risk_level"]]
            gauge=go.Figure(go.Indicator(mode="gauge+number",value=latest["risk_score"],number={"suffix":"/100","font":{"color":"#f4fbff","size":36}},
                title={"text":"AI RISK SCORE","font":{"color":"#a9c2d2","size":15}},
                gauge={"axis":{"range":[0,100],"tickcolor":"#9bb2c1"},"bar":{"color":color},"bgcolor":"#14283a",
                       "steps":[{"range":[0,40],"color":"#123d3a"},{"range":[40,70],"color":"#594a26"},{"range":[70,100],"color":"#572d3a"}],
                       "threshold":{"line":{"color":color,"width":4},"thickness":.8,"value":latest["risk_score"]}}))
            gauge.update_layout(height=290,margin=dict(l=20,r=20,t=55,b=10),paper_bgcolor="rgba(0,0,0,0)",font_color="#eaf5fb")
            st.plotly_chart(gauge,use_container_width=True)
            st.markdown(f'<div class="panel"><div class="small-muted">RISK CLASSIFICATION</div><h2 style="color:{color};margin:.25rem 0">{latest["risk_level"]} RISK</h2><b>{latest["recommended_action"]}</b></div>',unsafe_allow_html=True)
        else:
            st.info("Enter transaction details in the left control panel and select Assess Transaction to generate a risk score.")
    with right:
        st.subheader("Signal intelligence")
        if latest:
            signals=[s for s in latest["risk_signals"].split("; ") if s and s!="No configured rule-based signals"]
            if signals:
                for s in signals: st.markdown(f'<div class="panel">⚠️ {s}</div>',unsafe_allow_html=True)
            else: st.success("No configured rule-based risk signals were triggered.")
            st.caption("These are transparent screening rules, not SHAP values or causal explanations.")
        else:
            st.markdown('<div class="panel"><h3>How the engine works</h3><p class="small-muted">Seven transaction and account signals enter a Random Forest model. The predicted probability becomes a 0–100 score, then a risk band and a bounded recommendation.</p></div>',unsafe_allow_html=True)
    st.subheader("Recent screening activity")
    if not history.empty:
        st.dataframe(history[["risk_score","risk_level","recommended_action","amount","velocity","failed_attempts"]],use_container_width=True,hide_index=True)
    else: st.caption("Your screened transactions will appear here during this session.")

with tabs[1]:
    st.subheader("Interactive 3D architecture")
    st.caption("Drag to rotate · scroll to zoom · hover over a node for its component name.")
    nodes=[
        ("Transaction input",0,0,0),("Feature layer",1,0,0),("Random Forest",2,1,0),
        ("Risk rules",2,-1,0),("Probability",3,1,0),("Risk signals",3,-1,0),
        ("Risk score",4,1,0),("Explanation",4,-1,0),("Decision band",5,1,0),
        ("Recommendation",6,0,0),("Dashboard",7,0,0)]
    edges=[(0,1),(1,2),(1,3),(2,4),(3,5),(4,6),(5,7),(6,8),(8,9),(7,9),(9,10)]
    fig=go.Figure()
    for a,b in edges:
        fig.add_trace(go.Scatter3d(x=[nodes[a][1],nodes[b][1]],y=[nodes[a][2],nodes[b][2]],z=[nodes[a][3],nodes[b][3]],
            mode="lines",line=dict(color="#28c7a0",width=5),hoverinfo="skip",showlegend=False))
    fig.add_trace(go.Scatter3d(x=[n[1] for n in nodes],y=[n[2] for n in nodes],z=[n[3] for n in nodes],
        mode="markers+text",text=[n[0] for n in nodes],textposition="top center",
        marker=dict(size=10,color=list(range(len(nodes))),colorscale="Teal",line=dict(color="#d8fff5",width=1)),
        hovertext=[n[0] for n in nodes],hovertemplate="<b>%{hovertext}</b><extra></extra>",showlegend=False))
    fig.update_layout(height=570,margin=dict(l=0,r=0,t=10,b=0),paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(bgcolor="rgba(0,0,0,0)",xaxis=dict(visible=False),yaxis=dict(visible=False),zaxis=dict(visible=False),
                   camera=dict(eye=dict(x=1.7,y=1.6,z=1.2))))
    st.plotly_chart(fig,use_container_width=True)
    st.info("Prototype boundary: the dashboard recommends review actions only. It does not connect to Razorpay, execute payments, or block transactions.")

with tabs[2]:
    st.subheader("Bulk transaction screening")
    st.write("Upload a CSV with these columns: " + ", ".join(FEATURES))
    template=pd.DataFrame([{"amount":1500,"velocity":1,"failed_attempts":0,"account_age_days":365,"device_changes":0,"international":0,"new_device":0},
                           {"amount":25000,"velocity":8,"failed_attempts":4,"account_age_days":7,"device_changes":3,"international":1,"new_device":1}])
    st.download_button("⬇ Download sample CSV template",template.to_csv(index=False),file_name="risk_manager_template.csv",mime="text/csv")
    uploaded=st.file_uploader("Choose transaction CSV",type=["csv"])
    if uploaded:
        try:
            batch=pd.read_csv(uploaded)
            missing=[c for c in FEATURES if c not in batch.columns]
            if missing: st.error("Missing required columns: "+", ".join(missing))
            elif len(batch)>10000: st.error("For this prototype, upload at most 10,000 rows at a time.")
            else:
                batch_result=assess(batch)
                st.success(f"Screened {len(batch_result):,} transactions.")
                st.dataframe(batch_result,use_container_width=True,hide_index=True)
                st.download_button("⬇ Download risk results",batch_result.to_csv(index=False),file_name="risk_screening_results.csv",mime="text/csv")
                counts=batch_result["risk_level"].value_counts().reindex(["LOW","MEDIUM","HIGH"],fill_value=0)
                fig=px.bar(x=counts.index,y=counts.values,color=counts.index,color_discrete_map={"LOW":"#25c99a","MEDIUM":"#f4b942","HIGH":"#ff6378"},labels={"x":"Risk band","y":"Transactions"},title="Batch risk distribution")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#eaf5fb",showlegend=False)
                st.plotly_chart(fig,use_container_width=True)
        except Exception as e: st.error(f"Could not process this CSV: {e}")

with tabs[3]:
    st.subheader("Model performance")
    a,b,c=st.columns(3)
    a.metric("Precision",f"{metrics['precision']:.2%}")
    b.metric("Recall",f"{metrics['recall']:.2%}")
    c.metric("F1 score",f"{metrics['f1']:.2%}")
    cm=np.array(metrics["matrix"])
    cm_fig=px.imshow(cm,text_auto=True,labels=dict(x="Predicted",y="Actual",color="Count"),
                     x=["Low-risk label","High-risk label"],y=["Low-risk label","High-risk label"],title="Confusion matrix")
    cm_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font_color="#eaf5fb")
    st.plotly_chart(cm_fig,use_container_width=True)
    imp=pd.DataFrame({"Feature":[DISPLAY[x] for x in FEATURES],"Importance":model.feature_importances_}).sort_values("Importance",ascending=True)
    imp_fig=px.bar(imp,x="Importance",y="Feature",orientation="h",title="Random Forest feature importance")
    imp_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#eaf5fb")
    st.plotly_chart(imp_fig,use_container_width=True)
    st.caption(f"Evaluation uses {metrics['test_size']:,} held-out records from a generated synthetic dataset. These metrics do not establish real-world fraud-detection performance.")

st.divider()
st.caption("AI Risk Manager · Defensive prototype · Synthetic training data · Human review remains essential")
