import streamlit as st
import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from sentinel_intelligence import (init_db, save_assessment, recent_assessments, save_note, recent_notes, generate_assistant_response, simulate_iot_telemetry)

st.set_page_config(page_title="Sentinel AI | Fraud Intelligence",page_icon="◈",layout="wide",initial_sidebar_state="expanded")
FEATURES=["amount","velocity","failed_attempts","account_age_days","device_changes","international","new_device"]
LABELS={"amount":"Transaction amount","velocity":"Transactions / 10 min","failed_attempts":"Failed attempts","account_age_days":"Account age","device_changes":"Device changes","international":"International","new_device":"New device"}

@st.cache_resource
def train():
    r=np.random.default_rng(42); n=5000
    a=r.lognormal(7,1,n); v=r.poisson(2.2,n); f=r.poisson(.8,n); age=r.integers(1,1800,n); d=r.poisson(.35,n); i=r.binomial(1,.18,n); nd=r.binomial(1,.22,n)
    limit=float(np.percentile(a,90))
    signal=.55*(a>limit)+.75*(v>=6)+.65*(f>=3)+.55*(age<30)+.7*(d>=2)+.45*i+.55*nd+r.normal(0,.35,n)
    y=(signal>1.45).astype(int)
    X=pd.DataFrame(dict(amount=a,velocity=v,failed_attempts=f,account_age_days=age,device_changes=d,international=i,new_device=nd))
    xt,xv,yt,yv=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    m=RandomForestClassifier(n_estimators=180,max_depth=9,class_weight="balanced",random_state=42,n_jobs=-1).fit(xt,yt)
    p=(m.predict_proba(xv)[:,1]>=.5).astype(int)
    return m,{"precision":precision_score(yv,p,zero_division=0),"recall":recall_score(yv,p,zero_division=0),"f1":f1_score(yv,p,zero_division=0),"matrix":confusion_matrix(yv,p),"test_size":len(yv)},limit
model,metrics,LIMIT=train()

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800;900&display=swap');
:root{--bg:#080d18;--panel:#101a2b;--panel2:#142238;--line:rgba(150,180,220,.15);--muted:#91a2ba;--text:#edf4ff;--cyan:#56ead8;--blue:#7195ff}
.stApp{background:radial-gradient(ellipse at 78% -8%,rgba(72,105,220,.22),transparent 32%),radial-gradient(ellipse at 0% 32%,rgba(20,174,157,.11),transparent 26%),linear-gradient(145deg,#080d18,#0a1220 55%,#080e18);color:var(--text);font-family:'Manrope',sans-serif}
.block-container{max-width:1480px;padding:1.4rem 2.1rem 3.2rem}
header[data-testid="stHeader"]{background:rgba(8,13,24,.72);backdrop-filter:blur(16px)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101c30 0%,#0a1220 100%);border-right:1px solid var(--line)}
[data-testid="stSidebar"]>div{padding-top:1.4rem}
[data-testid="stSidebar"] [data-testid="stRadio"]>label{font:500 .62rem 'DM Mono';letter-spacing:.16em;color:#8ea2be}
[data-testid="stSidebar"] [role="radiogroup"]{gap:5px}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:9px 12px;border:1px solid transparent;border-radius:11px;transition:.18s}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#182a42;border-color:#56ead833}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:linear-gradient(100deg,#153c49,#192d4b);border-color:#56ead855;color:#fff}
.brand{font:500 .64rem 'DM Mono';letter-spacing:.24em;color:var(--cyan);text-transform:uppercase}
.brandname{font-size:1.55rem;font-weight:900;letter-spacing:-.07em;color:#f6f9ff}
.hero{padding:29px 34px;border:1px solid rgba(111,145,255,.24);border-radius:23px;background:radial-gradient(circle at 88% 12%,rgba(86,234,216,.16),transparent 25%),linear-gradient(112deg,#172b49 0%,#102039 54%,#0c2b32 100%);margin:0 0 26px;position:relative;overflow:hidden;box-shadow:0 24px 65px #0005}
.hero:after{content:"";position:absolute;width:290px;height:290px;right:-100px;top:-180px;border:1px solid #56ead855;border-radius:50%;box-shadow:0 0 0 38px #56ead70b,0 0 0 78px #56ead708,0 0 0 118px #56ead705;pointer-events:none}
.hero-top{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.hero-tag{font:500 .64rem 'DM Mono';letter-spacing:.18em;color:#70f1e0;text-transform:uppercase}
.hero h1{font-size:clamp(1.8rem,3vw,2.55rem);font-weight:900;letter-spacing:-.075em;margin:.65rem 0 .4rem;color:#f7faff;line-height:1.08}
.hero p{color:#afc0d6;margin:0;max-width:760px;font-size:.94rem;line-height:1.65}
.hero-pill{display:inline-flex;border:1px solid #70e7d64a;border-radius:30px;padding:6px 10px;color:#a5f3e8;background:#56ead810;font:500 .62rem 'DM Mono';letter-spacing:.08em}
.kicker,.panel-label{font:500 .65rem 'DM Mono';letter-spacing:.16em;color:var(--cyan);text-transform:uppercase}
.page-title{font-size:1.9rem;font-weight:900;letter-spacing:-.065em;margin:.15rem 0;color:#f5f8ff}
.page-sub{color:#98abc4;font-size:.9rem;margin-bottom:1.4rem;line-height:1.6}
.kpi{background:linear-gradient(145deg,rgba(25,42,66,.96),rgba(12,22,37,.98));border:1px solid var(--line);padding:19px 20px;border-radius:17px;min-height:116px;transition:transform .2s,border-color .2s,box-shadow .2s;box-shadow:0 12px 28px #0002}
.kpi:hover{transform:translateY(-3px);border-color:#56ead866;box-shadow:0 18px 34px #0004}
.kpi-label{color:#94a8c2;font:500 .63rem 'DM Mono';text-transform:uppercase;letter-spacing:.14em}
.kpi-value{font-size:1.7rem;font-weight:900;letter-spacing:-.06em;color:#f4f8ff;margin-top:13px}
.small-muted{color:var(--muted);font-size:.82rem;line-height:1.55}
.panel{background:linear-gradient(145deg,rgba(20,34,54,.96),rgba(11,20,34,.98));border:1px solid var(--line);border-radius:18px;padding:20px 22px;margin:10px 0;box-shadow:0 12px 35px #0002}
.big-number{font-size:2.05rem;font-weight:900;letter-spacing:-.065em;color:#f4f8ff}
.status{display:inline-block;border:1px solid #56ead755;border-radius:30px;padding:5px 10px;color:#75efdf;background:#56ead80d;font:500 .63rem 'DM Mono';letter-spacing:.08em}
div.stButton>button,div.stDownloadButton>button{border-radius:11px;border:1px solid #56ead777;background:linear-gradient(110deg,#116d70,#285a98);color:white;font-weight:800;min-height:2.75rem;letter-spacing:.015em;transition:.18s}
div.stButton>button:hover,div.stDownloadButton>button:hover{background:linear-gradient(110deg,#168d89,#3c70bd);border-color:#8df7e8;color:white;transform:translateY(-1px)}
div[data-testid="stForm"]{background:linear-gradient(145deg,#111f33,#0c1727);border:1px solid var(--line);padding:20px;border-radius:18px}
[data-testid="stMetric"]{background:linear-gradient(145deg,#172740,#101b2d);border:1px solid var(--line);padding:14px 16px;border-radius:14px}
[data-testid="stMetricLabel"]{color:#9cb0c9}
[data-testid="stDataFrame"],[data-testid="stFileUploader"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,[data-testid="stTextArea"] textarea{background:#0b1727;color:#f1f6ff;border:1px solid #344963;border-radius:10px}
[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stMultiSelect"] [data-baseweb="select"]>div{background:#0b1727;border-color:#344963;border-radius:10px}
[data-testid="stFileUploader"] section{background:#0d1a2b;border-radius:12px}
[data-testid="stExpander"]{background:#101d30;border:1px solid var(--line);border-radius:12px}
.stAlert{border-radius:13px}
h1,h2,h3{color:#edf4ff;letter-spacing:-.045em}
hr{border-color:var(--line)}
footer{visibility:hidden}
@media(max-width:900px){.block-container{padding:1rem 1rem 2.5rem}.hero{padding:23px 22px}.hero h1{font-size:1.8rem}.kpi{min-height:100px;padding:15px}}
@media(max-width:560px){.block-container{padding:.8rem .7rem 2rem}.hero{border-radius:17px;padding:19px}.page-title{font-size:1.55rem}.panel{padding:15px}.kpi-value{font-size:1.4rem}}
</style>
""",unsafe_allow_html=True)

if "history" not in st.session_state: st.session_state.history=[]
if "latest" not in st.session_state: st.session_state.latest=None
if "notes" not in st.session_state: st.session_state.notes=[]
init_db()
if not st.session_state.history:
    st.session_state.history = recent_assessments(500)

def assess(df):
    x=df[FEATURES].copy()
    for c in FEATURES: x[c]=pd.to_numeric(x[c],errors="coerce")
    x=x.replace([np.inf,-np.inf],np.nan)
    if x.empty: raise ValueError("The uploaded dataset contains no transaction rows.")
    if x.isna().any().any(): raise ValueError("Missing or non-numeric transaction values.")
    if (x[["amount","account_age_days"]]<=0).any().any() or (x[["velocity","failed_attempts","device_changes"]]<0).any().any(): raise ValueError("Amount and account age must be positive; counts cannot be negative.")
    bounds = {"amount": 10_000_000, "velocity": 500, "failed_attempts": 100,
              "account_age_days": 20_000, "device_changes": 100}
    for feature, upper in bounds.items():
        if (x[feature] > upper).any():
            raise ValueError(f"{feature} exceeds the supported demo limit of {upper:,}.")
    for flag in ["international", "new_device"]:
        if not x[flag].isin([0, 1]).all():
            raise ValueError(f"{flag} must contain only 0 or 1.")
    x["international"]=x["international"].astype(int); x["new_device"]=x["new_device"].astype(int)
    probs=model.predict_proba(x)[:,1]; out=[]
    for (_,row),prob in zip(x.iterrows(),probs):
        score=round(float(prob)*100,1); level="HIGH" if score>=70 else "MEDIUM" if score>=40 else "LOW"
        reasons=[]
        if row.amount>LIMIT: reasons.append("Amount above synthetic training threshold")
        if row.velocity>=6: reasons.append("High transaction velocity")
        if row.failed_attempts>=3: reasons.append("Repeated failed payment attempts")
        if row.account_age_days<30: reasons.append("Recently created account")
        if row.device_changes>=2: reasons.append("Multiple device changes")
        if row.international: reasons.append("International transaction")
        if row.new_device: reasons.append("New device detected")
        out.append({"risk_score":score,"risk_level":level,"recommended_action":{"HIGH":"Hold for manual review","MEDIUM":"Step-up verification","LOW":"Allow and monitor"}[level],"risk_signals":"; ".join(reasons) or "No configured rule-based signals"})
    return pd.concat([x.reset_index(drop=True),pd.DataFrame(out)],axis=1)

def header(title,sub,n):
    st.markdown(f'<div class="kicker">{n} / SENTINEL WORKSPACE</div><div class="page-title">{title}</div><div class="page-sub">{sub}</div>',unsafe_allow_html=True)
def tile(col,label,value,sub=""):
    col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="small-muted">{sub}</div></div>',unsafe_allow_html=True)
def theme(fig,h=330):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font_color="#dce8f7",height=h,margin=dict(l=12,r=12,t=45,b=12))
    return fig

with st.sidebar:
    st.markdown('<div class="brand">◈ SENTINEL SYSTEMS</div><div class="brandname">SENTINEL <span style="color:#55ead7">AI</span></div><div class="small-muted">Fraud intelligence platform</div>',unsafe_allow_html=True)
    st.markdown("---")
    page=st.radio("WORKSPACE",["Overview","Fraud Analysis","Transaction Explorer","Case Review","Batch Screening","Model Lab","AI Investigation Assistant","IoT Signal Lab","Audit & History","System Architecture"])
    st.caption("Start with Overview. Use Fraud Analysis to score one transaction, or Batch Screening for a CSV.")
    st.markdown("---")
    st.markdown('<span class="status">● MODEL ONLINE</span>',unsafe_allow_html=True)
    st.caption("Random Forest · Synthetic training data")
    with st.expander("Quick transaction screen"):
        with st.form("quick"):
            a=st.number_input("Amount (₹)",1.0,10000000.0,2500.0,500.0); v=st.number_input("Transactions / 10 min",0,500,2)
            f=st.number_input("Failed attempts",0,100,0); age=st.number_input("Account age (days)",1,20000,180)
            d=st.number_input("Device changes",0,100,0); intl=st.selectbox("International",["No","Yes"]); nd=st.selectbox("New device",["No","Yes"])
            quick_submit=st.form_submit_button("ASSESS TRANSACTION",use_container_width=True)
        if quick_submit:
            try:
                z=assess(pd.DataFrame([dict(amount=a,velocity=v,failed_attempts=f,account_age_days=age,device_changes=d,international=int(intl=="Yes"),new_device=int(nd=="Yes"))])).iloc[0].to_dict()
                z=save_assessment(z); st.session_state.latest=z; st.session_state.history.insert(0,z); st.session_state.history=st.session_state.history[:500]
                st.success(f"{z['risk_level']} RISK · {z['risk_score']}/100")
            except ValueError as e: st.error(str(e))

hist=pd.DataFrame(st.session_state.history)
if not hist.empty and "case_id" not in hist.columns: hist["case_id"]=[f"TXN-{10001+i}" for i in range(len(hist))]
st.markdown('<div class="hero"><div class="hero-top"><span class="hero-tag">◈ SENTINEL INTELLIGENCE / SECURITY OPERATIONS</span><span class="hero-pill">SYNTHETIC DEMO ENVIRONMENT</span><span class="hero-pill">HUMAN-LED REVIEW</span></div><h1>See the signal. Understand the risk.</h1><p>One workspace for transaction intelligence, retrieval-grounded investigation, device anomaly research and accountable case review.</p></div>',unsafe_allow_html=True)

if page=="Overview":
    header("Overview","Your fraud operations command view: monitor saved assessments, inspect model signals and launch an investigation.","01")
    total=len(hist); high=int((hist.risk_level=="HIGH").sum()) if total else 0; med=int((hist.risk_level=="MEDIUM").sum()) if total else 0
    cs=st.columns(4); tile(cs[0],"SCREENED",f"{total:,}","Saved assessments"); tile(cs[1],"HIGH-RISK FLAGS",high,"Manual review"); tile(cs[2],"MEDIUM-RISK FLAGS",med,"Step-up verification"); tile(cs[3],"AVG RISK SCORE",f"{hist.risk_score.mean():.1f}" if total else "—","Saved assessment history")
    l,r=st.columns([1.3,1])
    with l:
        st.markdown('<div class="panel-label">RISK DISTRIBUTION</div>',unsafe_allow_html=True)
        if total:
            counts=hist.risk_level.value_counts().reindex(["LOW","MEDIUM","HIGH"],fill_value=0)
            fig=px.pie(names=counts.index,values=counts.values,hole=.72,color=counts.index,color_discrete_map={"LOW":"#35c99b","MEDIUM":"#f3bd55","HIGH":"#ff647c"})
            fig.update_layout(annotations=[dict(text=f"{total}<br>SCREENED",x=.5,y=.5,showarrow=False,font=dict(size=22,color="white"))],legend=dict(orientation="h",y=-.1))
            st.plotly_chart(theme(fig),use_container_width=True)
        else: st.info("👋 Welcome! Start with **Fraud Analysis** in the left menu. Enter a transaction and press **Run Fraud Analysis** to see its score, risk category and triggered signals. Have multiple transactions? Open **Batch Screening** and upload a CSV.")
    with r:
        st.markdown('<div class="panel-label">MODEL HEALTH</div><div class="panel"><span class="status">● READY</span><div class="big-number">Random Forest</div><div class="small-muted">180 estimators · 7 input signals</div></div>',unsafe_allow_html=True)
        st.metric("Held-out precision",f"{metrics['precision']:.1%}"); st.metric("Held-out recall",f"{metrics['recall']:.1%}")
    st.subheader("Recent saved screening activity")
    if total: st.dataframe(hist[["case_id","risk_score","risk_level","recommended_action","amount","velocity"]].head(10),use_container_width=True,hide_index=True)
    else: st.caption("New assessments appear here after you screen and save a transaction.")

elif page=="Fraud Analysis":
    header("Fraud Analysis","Investigate a transaction and understand why the model considers it risky.","02")
    st.markdown('<div class="panel-label">TRANSACTION INTELLIGENCE / NEW ASSESSMENT</div>',unsafe_allow_html=True)
    with st.form("fraud"):
        x,y,z=st.columns(3)
        amount=x.number_input("Transaction amount (₹)",1.0,10000000.0,18500.0,500.0); velocity=y.number_input("Transactions in last 10 min",0,500,7); failed=z.number_input("Failed payment attempts",0,100,2)
        x,y,z=st.columns(3)
        age=x.number_input("Account age (days)",1,20000,14); devices=y.number_input("Device changes in 24h",0,100,2); intl=z.selectbox("International transaction",["No","Yes"])
        newdev=x.selectbox("New device detected",["No","Yes"])
        submit=st.form_submit_button("◈ RUN FRAUD ANALYSIS",use_container_width=True)
    if submit:
        try:
            result=assess(pd.DataFrame([dict(amount=amount,velocity=velocity,failed_attempts=failed,account_age_days=age,device_changes=devices,international=int(intl=="Yes"),new_device=int(newdev=="Yes"))])).iloc[0].to_dict()
            result=save_assessment(result); st.session_state.latest=result; st.session_state.history.insert(0,result); st.session_state.history=st.session_state.history[:500]
        except ValueError as e: st.error(str(e))
    latest=st.session_state.latest
    if latest:
        st.markdown("---"); l,r=st.columns([1,1.25])
        with l:
            color={"LOW":"#35c99b","MEDIUM":"#f3bd55","HIGH":"#ff647c"}[latest["risk_level"]]
            fig=go.Figure(go.Indicator(mode="gauge+number",value=latest["risk_score"],number={"suffix":"/100","font":{"size":38,"color":"white"}},title={"text":"MODEL RISK PROBABILITY","font":{"color":"#9db1ca"}},gauge={"axis":{"range":[0,100]},"bar":{"color":color},"bgcolor":"#142438","steps":[{"range":[0,40],"color":"#153d39"},{"range":[40,70],"color":"#574927"},{"range":[70,100],"color":"#572d3a"}]}))
            st.plotly_chart(theme(fig,280),use_container_width=True)
            st.markdown(f'<div class="panel"><div class="panel-label">RISK CLASSIFICATION</div><div class="big-number" style="color:{color}">{latest["risk_level"]} RISK</div><b>{latest["recommended_action"]}</b></div>',unsafe_allow_html=True)
        with r:
            st.markdown('<div class="panel-label">EXPLAINABLE RISK SIGNALS</div>',unsafe_allow_html=True)
            signals=[s for s in latest["risk_signals"].split("; ") if s and s!="No configured rule-based signals"]
            if signals:
                for i,s in enumerate(signals,1): st.markdown(f'<div class="panel"><span class="kicker">SIGNAL {i:02d}</span><br><b>⚠ {s}</b><div class="small-muted">Configured screening rule triggered</div></div>',unsafe_allow_html=True)
            else: st.success("No configured rule-based signals were triggered.")
            st.caption("These are transparent rule checks, not SHAP values or causal explanations.")
        st.subheader("Assessment details"); st.dataframe(pd.DataFrame([latest]),use_container_width=True,hide_index=True)
    else: st.info("Fill the assessment form and run the analysis to see risk probability, classification, triggered signals and recommended action.")

elif page=="Transaction Explorer":
    header("Transaction Explorer","Search, filter and inspect saved transaction assessments across app sessions.","03")
    if hist.empty: st.info("No records yet. Run an assessment first.")
    else:
        q=st.text_input("Search transaction details",placeholder="Search HIGH, manual review, etc.")
        bands=st.multiselect("Risk level",["LOW","MEDIUM","HIGH"],default=["LOW","MEDIUM","HIGH"])
        view=hist[hist.risk_level.isin(bands)]
        if q: view=view[view.astype(str).apply(lambda c:c.str.contains(q,case=False,na=False)).any(axis=1)]
        st.markdown(f'<div class="panel-label">{len(view)} MATCHING RECORDS</div>',unsafe_allow_html=True)
        st.dataframe(view[["case_id","risk_score","risk_level","recommended_action","amount","velocity","failed_attempts","account_age_days","risk_signals"]],use_container_width=True,hide_index=True)
        st.download_button("EXPORT FILTERED DATA",view.to_csv(index=False),file_name="sentinel_transactions.csv",mime="text/csv")
        if not view.empty:
            selected=st.selectbox("Inspect transaction",view.case_id.tolist()); row=view[view.case_id==selected].iloc[0]
            a,b=st.columns(2); a.metric("Risk score",f"{row.risk_score}/100"); b.metric("Risk level",row.risk_level)
            st.write("**Recommended action:**",row.recommended_action); st.write("**Signals:**",row.risk_signals)

elif page=="Case Review":
    header("Case Review","A human-in-the-loop queue for saved medium- and high-risk candidates.","04")
    if hist.empty: st.info("Screen transactions to populate the review queue.")
    else:
        queue=hist[hist.risk_level.isin(["HIGH","MEDIUM"])]
        st.metric("Review candidates",len(queue))
        if queue.empty: st.success("No medium- or high-risk saved cases are waiting for review.")
        else:
            st.dataframe(queue[["case_id","risk_score","risk_level","recommended_action","amount","risk_signals"]],use_container_width=True,hide_index=True)
            chosen=st.selectbox("Open case",queue.case_id.tolist()); row=queue[queue.case_id==chosen].iloc[0]
            st.markdown(f'<div class="panel"><div class="kicker">{chosen}</div><div class="big-number">{row.risk_score}/100</div><b>{row.risk_level} RISK</b><p class="small-muted">{row.risk_signals}</p></div>',unsafe_allow_html=True)
            with st.form("review_note"):
                decision=st.selectbox("Analyst outcome",["Needs further verification","Escalate for investigation","False positive / close review","Monitor"])
                note=st.text_area("Analyst note",placeholder="Document the reason for this review...",max_chars=4000)
                save=st.form_submit_button("SAVE REVIEW NOTE")
            if save: st.session_state.notes.append({"case_id":chosen,"decision":decision,"note":note}); save_note(chosen,decision,note); st.success("Review note saved to the local audit database.")
        persisted_notes=recent_notes(500)
        if not persisted_notes.empty: st.subheader("Saved analyst notes"); st.dataframe(persisted_notes,use_container_width=True,hide_index=True)

elif page=="Batch Screening":
    header("Batch Screening","Upload a CSV, score transactions in bulk and export enriched results.","05")
    st.write("Required columns: "+", ".join(FEATURES))
    sample=pd.DataFrame([dict(amount=1500,velocity=1,failed_attempts=0,account_age_days=365,device_changes=0,international=0,new_device=0),dict(amount=25000,velocity=8,failed_attempts=4,account_age_days=7,device_changes=3,international=1,new_device=1)])
    st.download_button("DOWNLOAD SAMPLE CSV",sample.to_csv(index=False),file_name="sentinel_template.csv",mime="text/csv")
    file=st.file_uploader("Upload transactions",type=["csv"])
    if file:
        try:
            df=pd.read_csv(file); missing=[c for c in FEATURES if c not in df.columns]
            if missing: st.error("Missing columns: "+", ".join(missing))
            elif len(df)>10000: st.error("Maximum 10,000 rows per upload.")
            else:
                out=assess(df)
                if st.button("SAVE BATCH TO AUDIT HISTORY",use_container_width=True):
                    saved_records=[]
                    for record in out.to_dict(orient="records"):
                        saved_records.append(save_assessment(record))
                    st.session_state.history = saved_records + st.session_state.history
                    st.session_state.history = st.session_state.history[:500]
                    st.success(f"Saved {len(saved_records):,} assessments to audit history.")
                counts=out.risk_level.value_counts().reindex(["LOW","MEDIUM","HIGH"],fill_value=0)
                c=st.columns(4); tile(c[0],"TOTAL",len(out)); tile(c[1],"LOW",counts["LOW"]); tile(c[2],"MEDIUM",counts["MEDIUM"]); tile(c[3],"HIGH",counts["HIGH"])
                st.dataframe(out,use_container_width=True,hide_index=True)
                st.download_button("DOWNLOAD SCORED RESULTS",out.to_csv(index=False),file_name="sentinel_scored.csv",mime="text/csv")
                fig=px.bar(x=counts.index,y=counts.values,color=counts.index,color_discrete_map={"LOW":"#35c99b","MEDIUM":"#f3bd55","HIGH":"#ff647c"},labels={"x":"Risk band","y":"Transactions"},title="Batch risk distribution")
                st.plotly_chart(theme(fig),use_container_width=True)
        except Exception as e: st.error(f"CSV processing failed: {e}")

elif page=="Model Lab":
    header("Model Lab","Inspect model quality, classification errors and feature importance.","06")
    a,b,c=st.columns(3); a.metric("Precision",f"{metrics['precision']:.2%}"); b.metric("Recall",f"{metrics['recall']:.2%}"); c.metric("F1 score",f"{metrics['f1']:.2%}")
    l,r=st.columns(2)
    with l:
        fig=px.imshow(metrics["matrix"],text_auto=True,labels=dict(x="Predicted",y="Actual",color="Count"),x=["Not flagged","Flagged"],y=["Not flagged","Flagged"],title="Confusion matrix",color_continuous_scale="Teal")
        st.plotly_chart(theme(fig),use_container_width=True)
    with r:
        imp=pd.DataFrame({"Feature":[LABELS[x] for x in FEATURES],"Importance":model.feature_importances_}).sort_values("Importance")
        fig=px.bar(imp,x="Importance",y="Feature",orientation="h",title="Feature importance",color="Importance",color_continuous_scale="Teal")
        st.plotly_chart(theme(fig),use_container_width=True)
    st.markdown('<div class="panel"><div class="panel-label">MODEL CARD</div><h3>Random Forest Classifier</h3><p class="small-muted">180 estimators · max depth 9 · balanced class weights · 7 features · 5,000 synthetic training records.</p></div>',unsafe_allow_html=True)
    st.warning(f"Metrics use {metrics['test_size']:,} held-out synthetic records and do not establish real-world fraud-detection performance.")

elif page=="AI Investigation Assistant":
    header("AI Investigation Assistant","Ask questions about fraud patterns. Retrieve approved knowledge first, then optionally synthesize it with an LLM.","07")
    st.info("RAG retrieves relevant local knowledge snippets. Add your own OpenAI API key to enable LLM synthesis. Your key is used only for this request and is not saved by this app.")
    question=st.text_area("Ask the investigation copilot",placeholder="Why might repeated failed attempts and a new device deserve review?",height=100,max_chars=1200)
    api_key=st.text_input("Optional OpenAI API key",type="password",value=os.getenv("OPENAI_API_KEY",""),help="Optional. Without a key, the local TF-IDF RAG retriever still works.")
    if st.button("RETRIEVE KNOWLEDGE & ANALYSE",use_container_width=True,disabled=not question.strip()):
        with st.spinner("Retrieving relevant knowledge and preparing the response..."):
            answer, sources, mode=generate_assistant_response(question,api_key)
        st.markdown('<div class="panel-label">ASSISTANT RESPONSE · '+mode.upper()+'</div>',unsafe_allow_html=True)
        st.markdown(answer)
        if sources:
            st.subheader("Retrieved knowledge sources")
            for i,source in enumerate(sources,1):
                with st.expander(f"[{i}] {source['title']} · relevance {source['relevance']:.2f}"):
                    st.write(source["text"])
    st.caption("The assistant is an analyst aid, not a payment decision engine. LLM output can be wrong; verify source snippets.")

elif page=="IoT Signal Lab":
    header("IoT Signal Lab","Explore synthetic device telemetry and unsupervised anomaly detection.","08")
    st.warning("Simulation only: no physical IoT devices, live sensors, customer devices or external telemetry are connected.")
    n=st.slider("Number of simulated device events",50,1000,240,50)
    if st.button("GENERATE SIMULATED TELEMETRY",use_container_width=True):
        st.session_state.iot_data=simulate_iot_telemetry(n)
    if "iot_data" in st.session_state:
        iot=st.session_state.iot_data
        a,b,c=st.columns(3)
        tile(a,"EVENTS ANALYSED",f"{len(iot):,}","Synthetic telemetry")
        tile(b,"ANOMALIES",f"{int(iot.anomaly.sum()):,}","Isolation Forest flags")
        tile(c,"NORMAL EVENTS",f"{int((~iot.anomaly).sum()):,}","No anomaly flag")
        fig=px.scatter(iot,x="request_rate_per_min",y="auth_failures",color="status",hover_data=["device_id","temperature_c","battery_pct","signal_dbm"],color_discrete_map={"NORMAL":"#35c99b","ANOMALY":"#ff647c"},title="Device behaviour anomaly map")
        st.plotly_chart(theme(fig,390),use_container_width=True)
        st.dataframe(iot.sort_values("anomaly",ascending=False),use_container_width=True,hide_index=True)
        st.download_button("EXPORT TELEMETRY CSV",iot.to_csv(index=False),file_name="sentinel_simulated_iot.csv",mime="text/csv")
    else:
        st.info("Generate a synthetic telemetry batch to see Isolation Forest identify unusual request rates, authentication failures, temperature, battery and signal patterns.")

elif page=="Audit & History":
    header("Audit & History","Review persisted screening records and analyst notes from the local SQLite database.","09")
    audit=pd.DataFrame(recent_assessments(1000))
    notes=recent_notes(500)
    a,b=st.columns(2)
    tile(a,"PERSISTED ASSESSMENTS",f"{len(audit):,}","Local SQLite database")
    tile(b,"ANALYST NOTES",f"{len(notes):,}","Local audit trail")
    st.subheader("Assessment history")
    if audit.empty: st.info("No saved assessments yet. Run Fraud Analysis or Quick Transaction Screen.")
    else: st.dataframe(audit,use_container_width=True,hide_index=True)
    st.subheader("Analyst review notes")
    if notes.empty: st.caption("No analyst notes saved yet.")
    else: st.dataframe(notes,use_container_width=True,hide_index=True)
    st.download_button("EXPORT AUDIT ASSESSMENTS",audit.to_csv(index=False) if not audit.empty else "case_id,risk_score,risk_level\\n",file_name="sentinel_audit_history.csv",mime="text/csv",use_container_width=True)
    st.download_button("EXPORT ANALYST NOTES",notes.to_csv(index=False) if not notes.empty else "case_id,decision,note\\n",file_name="sentinel_analyst_notes.csv",mime="text/csv",use_container_width=True)
    st.caption("SQLite persistence is local to this app instance. A cloud deployment needs a persistent disk or managed database to retain records across restarts.")

elif page=="System Architecture":
    header("System Architecture","Explore the screening pipeline from transaction input to analyst decision.","10")
    nodes=[
        ("Transaction / CSV",0,0,0),("Validation",1,0,0),("Feature set",2,0,0),
        ("Random Forest",3,1,0),("Rule checks",3,-1,0),("Risk probability",4,1,0),
        ("Readable signals",4,-1,0),("Risk band",5,0,0),("Human case review",6,0,0),
        ("SQLite audit",7,0,0),("TF-IDF retriever",2,3,0),("Fraud playbook",1,3,0),
        ("Optional OpenAI LLM",4,3,0),("Analyst copilot",5,3,0),
        ("Synthetic IoT",1,-3,0),("Isolation Forest",3,-3,0),("Anomaly flags",5,-3,0)
    ]
    edges=[(0,1),(1,2),(2,3),(2,4),(3,5),(4,6),(5,7),(6,7),(7,8),(8,9),
           (10,13),(11,10),(10,12),(12,13),(14,15),(15,16),(16,8)]
    fig=go.Figure()
    for a,b in edges:
        fig.add_trace(go.Scatter3d(x=[nodes[a][1],nodes[b][1]],y=[nodes[a][2],nodes[b][2]],z=[nodes[a][3],nodes[b][3]],mode="lines",line=dict(color="#39d9c6",width=4),hoverinfo="skip",showlegend=False))
    fig.add_trace(go.Scatter3d(x=[n[1] for n in nodes],y=[n[2] for n in nodes],z=[n[3] for n in nodes],mode="markers+text",text=[n[0] for n in nodes],textposition="top center",marker=dict(size=9,color=list(range(len(nodes))),colorscale="Teal"),hovertext=[n[0] for n in nodes],hovertemplate="<b>%{hovertext}</b><extra></extra>",showlegend=False))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",height=620,margin=dict(l=0,r=0,t=10,b=0),scene=dict(bgcolor="rgba(0,0,0,0)",xaxis=dict(visible=False),yaxis=dict(visible=False),zaxis=dict(visible=False)))
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("**Three connected workflows**")
    a,b,c=st.columns(3)
    with a: st.markdown("**Transaction intelligence**"); st.caption("Validated transaction data → Random Forest probability + transparent rule signals → risk band → analyst review → SQLite audit.")
    with b: st.markdown("**Investigation copilot**"); st.caption("Local fraud playbook → TF-IDF retrieval → optional OpenAI synthesis → cited analyst guidance. Local retrieval works without an API key.")
    with c: st.markdown("**Device anomaly lab**"); st.caption("Generated telemetry → Isolation Forest → anomaly flags → optional context for human review.")
    st.info("Prototype only: no Razorpay integration, live payment feed, payment execution or automatic blocking. Training data and IoT telemetry are synthetic; human review remains essential.")

st.markdown("---")
st.caption("SENTINEL AI · Defensive fraud-screening prototype · Synthetic data · Local SQLite audit history · Human review remains essential")
