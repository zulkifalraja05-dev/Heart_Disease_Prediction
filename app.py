import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════
st.set_page_config(
    page_title="CardioSense AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ═══════════════════════════════════════════════════
# GLOBAL CSS
# ═══════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
  --bg:#080d18; --surface:#0f1623; --surface2:#151f30;
  --border:rgba(255,255,255,0.06);
  --red:#ef4444; --red-soft:#fca5a5;
  --teal:#14b8a6; --blue:#3b82f6; --gold:#f59e0b; --green:#22c55e;
  --text:#f1f5f9; --muted:#64748b; --muted2:#94a3b8;
}
*,*::before,*::after{box-sizing:border-box}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"],.main{
  background:var(--bg)!important; color:var(--text)!important;}
[data-testid="stSidebar"]{display:none}
header[data-testid="stHeader"],[data-testid="stToolbar"],footer{display:none!important}
h1,h2,h3,h4,h5{font-family:'Space Grotesk',sans-serif!important;color:var(--text)!important;margin:0}
p,span,div,label{font-family:'Inter',sans-serif!important}
::-webkit-scrollbar{width:5px}
::-webkit-scrollbar-track{background:var(--bg)}
::-webkit-scrollbar-thumb{background:var(--red);border-radius:3px}
.block-container{padding:0 2rem 2rem!important;max-width:100%!important}

/* Tabs */
[data-testid="stTabs"] [role="tablist"]{border-bottom:1px solid var(--border)!important;gap:4px}
[data-testid="stTabs"] button[role="tab"]{
  font-family:'Space Grotesk',sans-serif!important;font-weight:600!important;
  font-size:0.88rem!important;letter-spacing:0.04em!important;
  color:var(--muted)!important;border-radius:8px 8px 0 0!important;
  padding:10px 20px!important;border:none!important;
  background:transparent!important;transition:all 0.2s!important}
[data-testid="stTabs"] button[aria-selected="true"]{
  color:var(--red-soft)!important;background:rgba(239,68,68,0.08)!important;
  border-bottom:2px solid var(--red)!important}

/* Selectbox */
[data-testid="stSelectbox"]>div>div{
  background:var(--surface2)!important;border:1px solid var(--border)!important;
  border-radius:10px!important;color:var(--text)!important}

/* Text inputs */
[data-testid="stTextInput"] input{
  background:var(--surface2)!important;border:1px solid var(--border)!important;
  border-radius:10px!important;color:var(--text)!important;
  font-family:'Inter',sans-serif!important}
[data-testid="stTextInput"] input:focus{
  border-color:var(--red)!important;
  box-shadow:0 0 0 2px rgba(239,68,68,0.15)!important}

/* THE BUTTON — glowing full-width pill */
.stButton>button{
  width:100%!important;
  background:linear-gradient(135deg,#dc2626 0%,#ef4444 50%,#b91c1c 100%)!important;
  color:#fff!important;border:none!important;border-radius:14px!important;
  padding:18px 40px!important;font-family:'Space Grotesk',sans-serif!important;
  font-size:1.05rem!important;font-weight:700!important;
  letter-spacing:0.06em!important;text-transform:uppercase!important;
  cursor:pointer!important;transition:all 0.25s ease!important;
  box-shadow:0 6px 24px rgba(239,68,68,0.45),0 1px 0 rgba(255,255,255,0.1) inset!important}
.stButton>button:hover{
  transform:translateY(-3px)!important;
  box-shadow:0 12px 36px rgba(239,68,68,0.6)!important}
.stButton>button:active{transform:translateY(0)!important}

hr{border-color:var(--border)!important;margin:1rem 0!important}
[data-testid="stExpander"]{
  background:var(--surface)!important;border:1px solid var(--border)!important;
  border-radius:12px!important}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
# DATA & MODELS
# ═══════════════════════════════════════════════════
@st.cache_data
def generate_dataset(n=1400):
    np.random.seed(42)
    n_pos = n // 2
    def make_group(n, risk=True):
        age      = np.random.normal(58 if risk else 48, 9, n).clip(29,77).astype(int)
        sex      = np.random.choice([0,1],n,p=[0.3,0.7] if risk else [0.45,0.55])
        cp       = np.random.choice([0,1,2,3],n,p=[0.5,0.15,0.2,0.15] if risk else [0.08,0.25,0.35,0.32])
        trestbps = np.random.normal(145 if risk else 128,18,n).clip(94,200).astype(int)
        chol     = np.random.normal(260 if risk else 226,45,n).clip(140,400).astype(int)
        fbs      = np.random.choice([0,1],n,p=[0.75,0.25] if risk else [0.85,0.15])
        restecg  = np.random.choice([0,1,2],n,p=[0.3,0.5,0.2] if risk else [0.5,0.35,0.15])
        thalach  = np.random.normal(138 if risk else 158,23,n).clip(71,202).astype(int)
        exang    = np.random.choice([0,1],n,p=[0.35,0.65] if risk else [0.8,0.2])
        oldpeak  = np.random.exponential(1.8 if risk else 0.7,n).clip(0,6.2).round(1)
        slope    = np.random.choice([0,1,2],n,p=[0.4,0.4,0.2] if risk else [0.15,0.4,0.45])
        ca       = np.random.choice([0,1,2,3],n,p=[0.25,0.35,0.25,0.15] if risk else [0.6,0.25,0.1,0.05])
        thal     = np.random.choice([0,1,2,3],n,p=[0.05,0.2,0.55,0.2] if risk else [0.05,0.1,0.3,0.55])
        target   = np.ones(n,dtype=int) if risk else np.zeros(n,dtype=int)
        return pd.DataFrame(dict(age=age,sex=sex,cp=cp,trestbps=trestbps,chol=chol,
                                 fbs=fbs,restecg=restecg,thalach=thalach,exang=exang,
                                 oldpeak=oldpeak,slope=slope,ca=ca,thal=thal,target=target))
    df = pd.concat([make_group(n_pos,True),make_group(n-n_pos,False)],ignore_index=True)
    return df.sample(frac=1,random_state=42).reset_index(drop=True)

@st.cache_resource
def train_models(df):
    X = df.drop('target',axis=1); y = df['target']
    scaler = StandardScaler(); X_sc = scaler.fit_transform(X)
    X_tr,X_te,y_tr,y_te = train_test_split(X_sc,y,test_size=0.2,random_state=42,stratify=y)
    models = {
        "Random Forest":       RandomForestClassifier(n_estimators=200,max_depth=8,random_state=42),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150,learning_rate=0.08,random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500,C=0.8,random_state=42),
        "Support Vector":      SVC(probability=True,kernel='rbf',C=1.2,random_state=42),
    }
    trained,metrics={},{}
    for name,m in models.items():
        m.fit(X_tr,y_tr)
        trained[name]=m
        y_pred=m.predict(X_te); y_prob=m.predict_proba(X_te)[:,1]
        fpr,tpr,_=roc_curve(y_te,y_prob); roc_auc=auc(fpr,tpr)
        metrics[name]=dict(acc=(y_pred==y_te).mean(),roc=roc_auc,fpr=fpr,tpr=tpr,
                           cm=confusion_matrix(y_te,y_pred),y_pred=y_pred,y_te=y_te,y_prob=y_prob)
    feat_imp = pd.Series(trained["Random Forest"].feature_importances_,
                         index=X.columns).sort_values(ascending=False)
    return trained,scaler,metrics,feat_imp,X.columns.tolist()

df = generate_dataset()
trained, scaler, metrics, feat_imp, col_names = train_models(df)
ICONS = {"Random Forest":"🌲","Gradient Boosting":"📈","Logistic Regression":"🔵","Support Vector":"⚡"}

# ═══════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════
if "patients" not in st.session_state:
    st.session_state.patients = []

# ═══════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════
st.markdown("""
<div style="background:linear-gradient(135deg,#0f1623,#0b1220,#0f1820);
            border-bottom:1px solid rgba(255,255,255,0.05);
            padding:36px 48px 28px; position:relative; overflow:hidden;">
  <div style="position:absolute;top:-60px;right:10%;width:300px;height:300px;
              background:radial-gradient(circle,rgba(239,68,68,0.12) 0%,transparent 70%);pointer-events:none;"></div>
  <div style="position:absolute;bottom:-40px;left:5%;width:200px;height:200px;
              background:radial-gradient(circle,rgba(20,184,166,0.08) 0%,transparent 70%);pointer-events:none;"></div>
  <div style="display:flex;align-items:center;gap:18px;">
    <div style="width:60px;height:60px;
                background:linear-gradient(135deg,rgba(239,68,68,0.2),rgba(239,68,68,0.05));
                border:1px solid rgba(239,68,68,0.3);border-radius:18px;
                display:flex;align-items:center;justify-content:center;font-size:2rem;">🫀</div>
    <div>
      <div style="font-family:'Space Grotesk',sans-serif;font-size:2.4rem;font-weight:800;
                  letter-spacing:-0.02em;line-height:1.1;
                  background:linear-gradient(90deg,#f87171 0%,#ef4444 40%,#14b8a6 100%);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        CardioSense AI
      </div>
      <div style="color:#64748b;font-family:'Inter',sans-serif;font-size:0.85rem;
                  letter-spacing:0.08em;text-transform:uppercase;margin-top:5px;">
        Advanced Cardiovascular Risk Prediction Platform
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🫀  Risk Assessment",
    "👥  Patient Registry",
    "📊  Model Analytics",
    "🔬  Data Explorer",
    "📋  Health Guide"
])

# ╔══════════════════════════════════════════════════╗
# ║ TAB 1 – RISK ASSESSMENT                         ║
# ╚══════════════════════════════════════════════════╝
with tab1:
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    left, right = st.columns([1, 1.7], gap="large")

    # ── INPUT FORM ──────────────────────────────────
    with left:
        st.markdown("""
        <div style="background:linear-gradient(135deg,#151f30,#0f1a28);
                    border:1px solid rgba(239,68,68,0.2);border-radius:16px;
                    padding:18px 22px 12px;margin-bottom:14px;">
          <div style="font-family:'Space Grotesk',sans-serif;font-size:0.7rem;font-weight:700;
                      letter-spacing:0.15em;color:#ef4444;text-transform:uppercase;margin-bottom:10px;">
            Patient Identity
          </div>""", unsafe_allow_html=True)
        patient_name = st.text_input("Full Name", placeholder="e.g. Muhammad Ali", key="pname",
                                     label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("""<div style="font-family:'Space Grotesk',sans-serif;font-size:0.7rem;font-weight:700;
                       letter-spacing:0.15em;color:#ef4444;text-transform:uppercase;margin:14px 0 6px;">
                       AI Prediction Model</div>""", unsafe_allow_html=True)
        model_keys  = list(trained.keys())
        model_disp  = [f"{ICONS[m]}  {m}" for m in model_keys]
        chosen_disp = st.selectbox("", model_disp, label_visibility="collapsed")
        selected_model = model_keys[model_disp.index(chosen_disp)]

        def sec(icon, title):
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin:20px 0 8px;">
              <span style="font-size:1rem;">{icon}</span>
              <span style="font-family:'Space Grotesk',sans-serif;font-size:0.7rem;font-weight:700;
                           letter-spacing:0.14em;color:#ef4444;text-transform:uppercase;">{title}</span>
              <div style="flex:1;height:1px;background:rgba(255,255,255,0.05);"></div>
            </div>""", unsafe_allow_html=True)

        sec("👤", "Demographics")
        age     = st.slider("Age (years)", 29, 77, 52)
        sex     = st.radio("Biological Sex", ["Female", "Male"], horizontal=True)
        sex_val = 0 if sex == "Female" else 1

        sec("💊", "Symptoms & Clinical History")
        cp_map = {"Typical Angina":0,"Atypical Angina":1,"Non-Anginal Pain":2,"Asymptomatic":3}
        cp     = st.selectbox("Chest Pain Type", list(cp_map.keys()))
        exang  = st.radio("Exercise-Induced Angina", ["No","Yes"], horizontal=True)
        exang_val = 0 if exang=="No" else 1
        fbs    = st.radio("Fasting Blood Sugar > 120 mg/dl", ["No","Yes"], horizontal=True)
        fbs_val = 0 if fbs=="No" else 1

        sec("🩺", "Vital Signs & Lab Values")
        trestbps = st.slider("Resting Blood Pressure (mmHg)", 94, 200, 130)
        chol     = st.slider("Serum Cholesterol (mg/dl)", 140, 400, 246)
        thalach  = st.slider("Maximum Heart Rate Achieved (bpm)", 71, 202, 150)
        oldpeak  = st.slider("ST Depression (Oldpeak)", 0.0, 6.2, 1.0, 0.1)

        sec("🔬", "Diagnostic Results")
        restecg_map = {"Normal":0,"ST-T Wave Abnormality":1,"LV Hypertrophy":2}
        restecg     = st.selectbox("Resting ECG Result", list(restecg_map.keys()))
        slope_map   = {"Upsloping":0,"Flat":1,"Downsloping":2}
        slope       = st.selectbox("Peak Exercise ST Slope", list(slope_map.keys()))
        ca   = st.slider("Major Vessels Colored by Fluoroscopy", 0, 3, 0)
        thal_map = {"Normal":0,"Fixed Defect":1,"Reversible Defect":2,"Unknown":3}
        thal     = st.selectbox("Thalassemia Type", list(thal_map.keys()))

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        analyze_btn = st.button("🫀  Analyze Heart Disease Risk")

    # ── RESULTS ─────────────────────────────────────
    with right:
        uv = dict(age=age,sex=sex_val,cp=cp_map[cp],trestbps=trestbps,chol=chol,
                  fbs=fbs_val,restecg=restecg_map[restecg],thalach=thalach,
                  exang=exang_val,oldpeak=oldpeak,slope=slope_map[slope],
                  ca=ca,thal=thal_map[thal])
        Xi = np.array([[uv[c] for c in col_names]])
        Xs = scaler.transform(Xi)
        prob = trained[selected_model].predict_proba(Xs)[0][1]

        if analyze_btn and patient_name.strip():
            st.session_state.patients.append({
                "name":patient_name.strip(),"age":age,"sex":sex,
                "model":selected_model,"risk_pct":round(prob*100,1),
                "bp":trestbps,"chol":chol,"hr":thalach,
            })

        # Stat cards
        ba = max(metrics[k]['acc'] for k in metrics)
        br = max(metrics[k]['roc'] for k in metrics)
        st.markdown(f"""
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:20px;">
          <div style="background:linear-gradient(145deg,#151f30,#0f1623);
                      border:1px solid rgba(239,68,68,0.25);border-radius:14px;
                      padding:18px 12px;text-align:center;position:relative;overflow:hidden;">
            <div style="position:absolute;top:0;left:0;right:0;height:3px;
                        background:linear-gradient(90deg,#ef4444,#f87171);"></div>
            <div style="font-size:1.3rem;margin-bottom:4px;">🎯</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.7rem;font-weight:800;
                        color:#ef4444;line-height:1;">{ba*100:.1f}%</div>
            <div style="font-family:'Inter',sans-serif;font-size:0.65rem;color:#64748b;
                        letter-spacing:0.1em;text-transform:uppercase;margin-top:5px;">Best Accuracy</div>
          </div>
          <div style="background:linear-gradient(145deg,#151f30,#0f1623);
                      border:1px solid rgba(20,184,166,0.25);border-radius:14px;
                      padding:18px 12px;text-align:center;position:relative;overflow:hidden;">
            <div style="position:absolute;top:0;left:0;right:0;height:3px;
                        background:linear-gradient(90deg,#14b8a6,#5eead4);"></div>
            <div style="font-size:1.3rem;margin-bottom:4px;">📈</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.7rem;font-weight:800;
                        color:#14b8a6;line-height:1;">{br:.3f}</div>
            <div style="font-family:'Inter',sans-serif;font-size:0.65rem;color:#64748b;
                        letter-spacing:0.1em;text-transform:uppercase;margin-top:5px;">Best AUC-ROC</div>
          </div>
          <div style="background:linear-gradient(145deg,#151f30,#0f1623);
                      border:1px solid rgba(59,130,246,0.25);border-radius:14px;
                      padding:18px 12px;text-align:center;position:relative;overflow:hidden;">
            <div style="position:absolute;top:0;left:0;right:0;height:3px;
                        background:linear-gradient(90deg,#3b82f6,#93c5fd);"></div>
            <div style="font-size:1.3rem;margin-bottom:4px;">🧬</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.7rem;font-weight:800;
                        color:#3b82f6;line-height:1;">{len(df):,}</div>
            <div style="font-family:'Inter',sans-serif;font-size:0.65rem;color:#64748b;
                        letter-spacing:0.1em;text-transform:uppercase;margin-top:5px;">Training Samples</div>
          </div>
          <div style="background:linear-gradient(145deg,#151f30,#0f1623);
                      border:1px solid rgba(245,158,11,0.25);border-radius:14px;
                      padding:18px 12px;text-align:center;position:relative;overflow:hidden;">
            <div style="position:absolute;top:0;left:0;right:0;height:3px;
                        background:linear-gradient(90deg,#f59e0b,#fcd34d);"></div>
            <div style="font-size:1.3rem;margin-bottom:4px;">🔬</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.7rem;font-weight:800;
                        color:#f59e0b;line-height:1;">13</div>
            <div style="font-family:'Inter',sans-serif;font-size:0.65rem;color:#64748b;
                        letter-spacing:0.1em;text-transform:uppercase;margin-top:5px;">Clinical Features</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Gauge + Risk card
        gc, rc = st.columns([1.1,1], gap="medium")
        pct = round(prob*100, 1)
        if prob < 0.35:
            gcol="#22c55e"; ncol="#86efac"
        elif prob < 0.65:
            gcol="#f59e0b"; ncol="#fcd34d"
        else:
            gcol="#ef4444"; ncol="#fca5a5"

        with gc:
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pct,
                number={'suffix':'%','font':{'size':48,'color':gcol,'family':'Space Grotesk'},
                        'valueformat':'.1f'},
                gauge={
                    'axis':{'range':[0,100],'tickwidth':1,'tickcolor':'#334155',
                            'tickfont':{'color':'#475569','size':10},'nticks':6},
                    'bar':{'color':gcol,'thickness':0.28},
                    'bgcolor':'rgba(15,22,35,0.8)','borderwidth':0,
                    'steps':[
                        {'range':[0,35],'color':'rgba(34,197,94,0.08)'},
                        {'range':[35,65],'color':'rgba(245,158,11,0.08)'},
                        {'range':[65,100],'color':'rgba(239,68,68,0.08)'},
                    ],
                    'threshold':{'line':{'color':ncol,'width':3},'thickness':0.85,'value':pct}
                },
                title={'text':'<b>Heart Disease Risk Score</b>',
                       'font':{'size':12,'color':'#64748b','family':'Inter'}},
                domain={'x':[0,1],'y':[0,1]}
            ))
            fig_g.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                height=260,margin=dict(t=30,b=10,l=20,r=20),font_color='#e2e8f0'
            )
            st.markdown("""<div style="background:linear-gradient(145deg,#0f1623,#0b1220);
                           border:1px solid rgba(255,255,255,0.06);border-radius:16px;padding:4px;">""",
                        unsafe_allow_html=True)
            st.plotly_chart(fig_g, use_container_width=True, config={'displayModeBar':False})
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("""
            <div style="display:flex;gap:6px;justify-content:center;margin-top:8px;flex-wrap:wrap;">
              <span style="background:rgba(34,197,94,0.1);border:1px solid rgba(34,197,94,0.3);
                           color:#86efac;font-size:0.68rem;padding:3px 10px;border-radius:20px;">0–35% Low</span>
              <span style="background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.3);
                           color:#fcd34d;font-size:0.68rem;padding:3px 10px;border-radius:20px;">35–65% Moderate</span>
              <span style="background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.3);
                           color:#fca5a5;font-size:0.68rem;padding:3px 10px;border-radius:20px;">65–100% High</span>
            </div>""", unsafe_allow_html=True)

        with rc:
            if prob < 0.35:
                bdr="#22c55e";bg1="#052e16";bg2="#14532d";txt="#86efac"
                icon2="✅";lbl="LOW RISK";urg="ROUTINE MONITORING"
                msg="Your cardiovascular profile appears within healthy parameters. Maintain current lifestyle and schedule annual checkups."
                recs=["Annual ECG & blood panel","Continue regular aerobic exercise","Maintain Mediterranean diet","Monitor BP monthly"]
            elif prob < 0.65:
                bdr="#f59e0b";bg1="#1c1203";bg2="#451a03";txt="#fcd34d"
                icon2="⚠️";lbl="MODERATE RISK";urg="MEDICAL REVIEW ADVISED"
                msg="Elevated risk indicators detected. A clinical evaluation is recommended within the next 2–4 weeks."
                recs=["Schedule cardiology appointment","12-lead ECG recommended","Dietary sodium reduction","Daily blood pressure log"]
            else:
                bdr="#ef4444";bg1="#1c0505";bg2="#450a0a";txt="#fca5a5"
                icon2="🚨";lbl="HIGH RISK";urg="IMMEDIATE CONSULTATION"
                msg="Multiple significant risk factors identified. Urgent evaluation by a cardiologist is strongly recommended."
                recs=["Urgent cardiologist referral","Echocardiogram + stress test","Complete lipid panel","Medication review required"]

            pname_d = patient_name.strip() if patient_name.strip() else "Patient"
            rhtml = "".join(f"""<div style="display:flex;align-items:center;gap:8px;margin:5px 0;
                               font-size:0.77rem;color:{txt};opacity:0.9;">
                               <div style="width:5px;height:5px;background:{bdr};border-radius:50%;flex-shrink:0;"></div>
                               {r}</div>""" for r in recs)
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,{bg1},{bg2});
                        border:1px solid {bdr};border-radius:16px;padding:20px 22px;
                        position:relative;overflow:hidden;height:100%;">
              <div style="position:absolute;top:-30px;right:-30px;width:100px;height:100px;
                          background:radial-gradient(circle,{bdr}22 0%,transparent 70%);"></div>
              <div style="font-size:0.62rem;font-weight:700;letter-spacing:0.16em;
                          color:{bdr};text-transform:uppercase;margin-bottom:5px;">{urg}</div>
              <div style="font-family:'Space Grotesk',sans-serif;font-size:1.4rem;font-weight:800;
                          color:{txt};margin-bottom:4px;">{icon2} {lbl}</div>
              <div style="font-size:0.63rem;color:{txt};opacity:0.6;font-family:'Inter',sans-serif;margin-bottom:10px;">
                Patient: <strong>{pname_d}</strong> · Age: <strong>{age}</strong> · {sex} · {ICONS[selected_model]} {selected_model}
              </div>
              <div style="font-size:0.79rem;color:{txt};opacity:0.78;line-height:1.55;
                          font-family:'Inter',sans-serif;margin-bottom:12px;">{msg}</div>
              <div style="height:1px;background:rgba(255,255,255,0.06);margin:10px 0;"></div>
              <div style="font-size:0.65rem;font-weight:700;letter-spacing:0.1em;
                          color:{bdr};text-transform:uppercase;margin-bottom:4px;">Clinical Recommendations</div>
              {rhtml}
            </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

        # Radar + Feature bars
        FEAT_LABELS = {
            'age':'Age','sex':'Gender','cp':'Chest Pain','trestbps':'Blood Pressure',
            'chol':'Cholesterol','fbs':'Blood Sugar','restecg':'ECG Results',
            'thalach':'Max Heart Rate','exang':'Exercise Angina','oldpeak':'ST Depression',
            'slope':'ST Slope','ca':'Vessel Count','thal':'Thalassemia'
        }
        r_labels = ['Age Risk','Blood Pressure','Cholesterol','Heart Rate (inv)','ST Depression','Vessel Blockage']
        r_raw = [
            (age-29)/(77-29),(trestbps-94)/(200-94),(chol-140)/(400-140),
            1-(thalach-71)/(202-71),oldpeak/6.2,ca/3,
        ]
        r_vals = [round(v*10,2) for v in r_raw]+[round(r_raw[0]*10,2)]
        r_cats = r_labels+[r_labels[0]]

        ra_col, fb_col = st.columns([1,1], gap="medium")
        with ra_col:
            st.markdown("""<div style="font-family:'Space Grotesk',sans-serif;font-size:0.72rem;font-weight:700;
                           letter-spacing:0.12em;color:#64748b;text-transform:uppercase;margin-bottom:8px;">
                           Risk Factor Radar</div>""", unsafe_allow_html=True)
            fig_r = go.Figure(go.Scatterpolar(
                r=r_vals,theta=r_cats,fill='toself',
                fillcolor='rgba(239,68,68,0.12)',
                line=dict(color='#ef4444',width=2.5),
                marker=dict(color='#ef4444',size=7,line=dict(color='#fca5a5',width=1.5))
            ))
            fig_r.update_layout(
                polar=dict(
                    bgcolor='rgba(15,22,35,0.8)',
                    radialaxis=dict(visible=True,range=[0,10],gridcolor='rgba(255,255,255,0.05)',
                                    color='#475569',tickfont=dict(size=9)),
                    angularaxis=dict(color='#94a3b8',gridcolor='rgba(255,255,255,0.05)',
                                     tickfont=dict(size=9,family='Inter'))
                ),
                paper_bgcolor='rgba(0,0,0,0)',showlegend=False,
                height=300,margin=dict(t=10,b=10,l=40,r=40),
                font=dict(color='#e2e8f0',family='Inter')
            )
            st.plotly_chart(fig_r, use_container_width=True, config={'displayModeBar':False})

        with fb_col:
            st.markdown("""<div style="font-family:'Space Grotesk',sans-serif;font-size:0.72rem;font-weight:700;
                           letter-spacing:0.12em;color:#64748b;text-transform:uppercase;margin-bottom:8px;">
                           Top Risk Drivers</div>""", unsafe_allow_html=True)
            for feat, imp in feat_imp.head(7).items():
                bp = min(int(imp*500),100)
                st.markdown(f"""
                <div style="margin-bottom:9px;">
                  <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                    <span style="font-size:0.77rem;color:#94a3b8;font-family:'Inter',sans-serif;">
                      {FEAT_LABELS.get(feat,feat)}</span>
                    <span style="font-size:0.77rem;font-weight:700;color:#ef4444;font-family:'Space Grotesk',sans-serif;">
                      {imp*100:.1f}%</span>
                  </div>
                  <div style="height:5px;border-radius:4px;background:rgba(255,255,255,0.04);">
                    <div style="height:5px;border-radius:4px;width:{bp}%;
                                background:linear-gradient(90deg,#ef4444,#14b8a6);"></div>
                  </div>
                </div>""", unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════╗
# ║ TAB 2 – PATIENT REGISTRY                        ║
# ╚══════════════════════════════════════════════════╝
with tab2:
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'Space Grotesk',sans-serif;font-size:1.5rem;font-weight:700;
                color:#f1f5f9;margin-bottom:6px;">👥 Patient Risk Registry</div>
    <div style="color:#64748b;font-size:0.85rem;margin-bottom:22px;">
      Track and compare all analyzed patients. Enter a patient name in Risk Assessment and click Analyze to add entries.
    </div>""", unsafe_allow_html=True)

    pts = st.session_state.patients
    if not pts:
        st.markdown("""
        <div style="text-align:center;padding:60px 20px;
                    background:linear-gradient(135deg,#0f1623,#0b1220);
                    border:1px dashed rgba(255,255,255,0.1);border-radius:20px;">
          <div style="font-size:3rem;margin-bottom:12px;">📋</div>
          <div style="font-family:'Space Grotesk',sans-serif;font-size:1.1rem;color:#475569;">
            No patients analyzed yet</div>
          <div style="color:#334155;font-size:0.85rem;margin-top:6px;">
            Go to Risk Assessment tab, enter a patient name and click the Analyze button.</div>
        </div>""", unsafe_allow_html=True)
    else:
        df_p = pd.DataFrame(pts)
        highest = df_p.loc[df_p['risk_pct'].idxmax()]
        avg_risk = df_p['risk_pct'].mean()
        high_cnt = (df_p['risk_pct']>=65).sum()

        c1,c2,c3,c4 = st.columns(4)
        for col,icon,val,lbl,color in [
            (c1,"👥",len(pts),"Total Patients","#3b82f6"),
            (c2,"📊",f"{avg_risk:.1f}%","Average Risk","#f59e0b"),
            (c3,"🚨",high_cnt,"High Risk Cases","#ef4444"),
            (c4,"⚠️",f"Age {int(highest['age'])}","Highest Risk Age","#ef4444"),
        ]:
            col.markdown(f"""
            <div style="background:linear-gradient(145deg,#151f30,#0f1623);
                        border:1px solid rgba(255,255,255,0.07);border-radius:14px;
                        padding:18px;text-align:center;">
              <div style="font-size:1.4rem;">{icon}</div>
              <div style="font-family:'Space Grotesk',sans-serif;font-size:1.5rem;font-weight:800;
                          color:{color};margin:4px 0;">{val}</div>
              <div style="font-size:0.68rem;color:#64748b;letter-spacing:0.1em;text-transform:uppercase;">{lbl}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

        # Highlight box
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1c0505,#2d0808);
                    border:1px solid rgba(239,68,68,0.4);border-radius:16px;
                    padding:20px 28px;margin-bottom:18px;">
          <div style="font-size:0.65rem;font-weight:700;letter-spacing:0.14em;
                      color:#ef4444;text-transform:uppercase;margin-bottom:8px;">
            🚨 Highest Risk Patient — Requires Immediate Attention
          </div>
          <div style="display:flex;align-items:center;gap:24px;flex-wrap:wrap;">
            <div>
              <div style="font-family:'Space Grotesk',sans-serif;font-size:1.6rem;
                          font-weight:800;color:#fca5a5;">{highest['name']}</div>
              <div style="color:#94a3b8;font-size:0.82rem;">Age {highest['age']} · {highest['sex']}</div>
            </div>
            <div style="background:rgba(239,68,68,0.12);border:1px solid rgba(239,68,68,0.3);
                        border-radius:12px;padding:10px 24px;text-align:center;">
              <div style="font-family:'Space Grotesk',sans-serif;font-size:2rem;font-weight:900;color:#ef4444;">
                {highest['risk_pct']}%</div>
              <div style="font-size:0.62rem;color:#64748b;letter-spacing:0.1em;text-transform:uppercase;">Risk Score</div>
            </div>
            <div style="font-size:0.82rem;color:#94a3b8;">
              BP: <strong style="color:#fca5a5">{highest['bp']} mmHg</strong> ·
              Cholesterol: <strong style="color:#fca5a5">{highest['chol']} mg/dl</strong> ·
              Max HR: <strong style="color:#fca5a5">{highest['hr']} bpm</strong>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        # All patient cards
        st.markdown("""<div style="font-family:'Space Grotesk',sans-serif;font-size:0.7rem;font-weight:700;
                       letter-spacing:0.14em;color:#64748b;text-transform:uppercase;margin-bottom:10px;">
                       All Patients — Sorted by Risk</div>""", unsafe_allow_html=True)
        for _,row in df_p.sort_values('risk_pct',ascending=False).iterrows():
            p=row['risk_pct']
            if p>=65: clr="#ef4444";bg="#1c0505";badge="HIGH RISK";bc="#fca5a5"
            elif p>=35: clr="#f59e0b";bg="#1c1203";badge="MODERATE";bc="#fcd34d"
            else: clr="#22c55e";bg="#052e16";badge="LOW RISK";bc="#86efac"
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,{bg},{bg}cc);
                        border:1px solid {clr}44;border-radius:14px;
                        padding:14px 20px;margin-bottom:8px;
                        display:flex;align-items:center;gap:20px;flex-wrap:wrap;">
              <div style="flex:1;min-width:140px;">
                <div style="font-family:'Space Grotesk',sans-serif;font-size:1rem;
                            font-weight:700;color:#f1f5f9;">{row['name']}</div>
                <div style="color:#64748b;font-size:0.76rem;margin-top:2px;">
                  Age {row['age']} · {row['sex']} · {ICONS.get(row['model'],'')}{row['model']}</div>
              </div>
              <div style="flex:2;min-width:160px;">
                <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                  <span style="font-size:0.7rem;color:#64748b;">Risk Score</span>
                  <span style="font-size:0.7rem;font-weight:700;color:{clr};">{p}%</span>
                </div>
                <div style="height:7px;border-radius:5px;background:rgba(255,255,255,0.04);">
                  <div style="height:7px;border-radius:5px;width:{min(int(p),100)}%;
                              background:linear-gradient(90deg,{clr},{clr}88);"></div>
                </div>
              </div>
              <div style="background:rgba(255,255,255,0.04);border:1px solid {clr}55;
                          border-radius:8px;padding:4px 12px;font-size:0.65rem;font-weight:700;
                          letter-spacing:0.1em;color:{bc};text-transform:uppercase;">{badge}</div>
            </div>""", unsafe_allow_html=True)

        if len(pts) > 1:
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            ds = df_p.sort_values('risk_pct',ascending=False)
            cls_ = ['#ef4444' if x>=65 else '#f59e0b' if x>=35 else '#22c55e' for x in ds['risk_pct']]
            fig_bar = go.Figure(go.Bar(
                x=ds['name'],y=ds['risk_pct'],
                marker=dict(color=cls_,line=dict(color='rgba(0,0,0,0)')),
                text=[f"{v}%" for v in ds['risk_pct']],
                textposition='outside',textfont=dict(color='#e2e8f0',family='Inter',size=12),
                width=0.55
            ))
            fig_bar.update_layout(
                title=dict(text='Patient Risk Score Comparison',
                           font=dict(family='Space Grotesk',color='#94a3b8',size=13)),
                paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,22,35,0.8)',
                xaxis=dict(color='#94a3b8',gridcolor='rgba(255,255,255,0.04)'),
                yaxis=dict(title='Risk Score (%)',range=[0,115],color='#64748b',
                           gridcolor='rgba(255,255,255,0.04)'),
                font=dict(color='#e2e8f0',family='Inter'),height=320,
                margin=dict(t=40,b=30,l=50,r=20)
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar':False})


# ╔══════════════════════════════════════════════════╗
# ║ TAB 3 – MODEL ANALYTICS                         ║
# ╚══════════════════════════════════════════════════╝
with tab3:
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("""<div style="font-family:'Space Grotesk',sans-serif;font-size:1.5rem;font-weight:700;
                   color:#f1f5f9;margin-bottom:20px;">📊 Model Performance Analytics</div>""",
                unsafe_allow_html=True)
    c1,c2 = st.columns(2,gap="large")
    with c1:
        n_ = list(metrics.keys()); a_ = [metrics[k]['acc']*100 for k in n_]
        cl_ = ['#ef4444','#14b8a6','#3b82f6','#f59e0b']
        fig_ac = go.Figure(go.Bar(
            x=n_,y=a_,marker=dict(color=cl_,line=dict(color='rgba(0,0,0,0)')),
            text=[f'{v:.1f}%' for v in a_],textposition='outside',
            textfont=dict(color='#e2e8f0',family='Inter',size=12),width=0.55
        ))
        fig_ac.update_layout(
            title=dict(text='Model Accuracy Comparison',font=dict(family='Space Grotesk',color='#94a3b8',size=13)),
            paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,22,35,0.8)',
            yaxis=dict(range=[75,100],color='#64748b',gridcolor='rgba(255,255,255,0.04)',title='Accuracy (%)'),
            xaxis=dict(color='#94a3b8',tickfont=dict(size=10)),
            font=dict(color='#e2e8f0',family='Inter'),height=340,margin=dict(t=40,b=30,l=50,r=20)
        )
        st.plotly_chart(fig_ac, use_container_width=True, config={'displayModeBar':False})
    with c2:
        fig_roc2 = go.Figure()
        fig_roc2.add_shape(type='line',line=dict(dash='dot',color='#334155',width=1),x0=0,x1=1,y0=0,y1=1)
        for (nm,m),clr in zip(metrics.items(),['#ef4444','#14b8a6','#3b82f6','#f59e0b']):
            fig_roc2.add_trace(go.Scatter(x=m['fpr'],y=m['tpr'],mode='lines',
                name=f"{ICONS[nm]} {nm} (AUC {m['roc']:.3f})",line=dict(color=clr,width=2.5)))
        fig_roc2.update_layout(
            title=dict(text='ROC Curves — All Models',font=dict(family='Space Grotesk',color='#94a3b8',size=13)),
            paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,22,35,0.8)',
            xaxis=dict(title='False Positive Rate',color='#64748b',gridcolor='rgba(255,255,255,0.04)'),
            yaxis=dict(title='True Positive Rate',color='#64748b',gridcolor='rgba(255,255,255,0.04)'),
            legend=dict(bgcolor='rgba(15,22,35,0.9)',bordercolor='rgba(255,255,255,0.06)',
                        borderwidth=1,font=dict(color='#e2e8f0',family='Inter',size=11)),
            font=dict(color='#e2e8f0',family='Inter'),height=340,margin=dict(t=40,b=50,l=60,r=20)
        )
        st.plotly_chart(fig_roc2, use_container_width=True, config={'displayModeBar':False})

    c3,c4 = st.columns(2,gap="large")
    FL = {'age':'Age','sex':'Gender','cp':'Chest Pain Type','trestbps':'Resting BP',
          'chol':'Cholesterol','fbs':'Fasting Blood Sugar','restecg':'Resting ECG',
          'thalach':'Max Heart Rate','exang':'Exercise Angina','oldpeak':'ST Depression',
          'slope':'ST Slope','ca':'Num Vessels','thal':'Thalassemia'}
    with c3:
        t10 = feat_imp.head(10); l10=[FL.get(i,i) for i in t10.index]; v10=t10.values*100
        fig_fi2 = go.Figure(go.Bar(
            x=v10,y=l10,orientation='h',
            marker=dict(color=v10,colorscale=[[0,'#14b8a6'],[0.5,'#ef4444'],[1,'#fca5a5']],
                        line=dict(color='rgba(0,0,0,0)')),
            text=[f'{v:.1f}%' for v in v10],textposition='outside',
            textfont=dict(color='#e2e8f0',family='Inter',size=11)
        ))
        fig_fi2.update_layout(
            title=dict(text='Feature Importance (Random Forest)',font=dict(family='Space Grotesk',color='#94a3b8',size=13)),
            paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,22,35,0.8)',
            xaxis=dict(title='Importance (%)',color='#64748b',gridcolor='rgba(255,255,255,0.04)'),
            yaxis=dict(color='#94a3b8',autorange='reversed',tickfont=dict(size=11)),
            font=dict(color='#e2e8f0',family='Inter'),height=380,margin=dict(t=40,b=50,l=10,r=60)
        )
        st.plotly_chart(fig_fi2, use_container_width=True, config={'displayModeBar':False})
    with c4:
        st.markdown("""<div style="font-family:'Space Grotesk',sans-serif;font-size:0.72rem;font-weight:700;
                       letter-spacing:0.12em;color:#64748b;text-transform:uppercase;margin-bottom:8px;">
                       Confusion Matrix</div>""", unsafe_allow_html=True)
        scm = st.selectbox("Model", list(metrics.keys()), key="cm3")
        cm_ = metrics[scm]['cm']; z_=cm_[::-1]
        fig_cm2 = go.Figure(go.Heatmap(
            z=z_,x=['Predicted: No Disease','Predicted: Disease'],
            y=['Actual: Disease','Actual: No Disease'],
            colorscale=[[0,'rgba(15,22,35,0.95)'],[0.5,'rgba(239,68,68,0.4)'],[1,'rgba(239,68,68,0.9)']],
            showscale=False,text=[[str(v) for v in r] for r in z_],
            texttemplate='<b>%{text}</b>',textfont=dict(size=28,color='white',family='Space Grotesk')
        ))
        fig_cm2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,22,35,0.8)',
            xaxis=dict(color='#94a3b8',tickfont=dict(size=10)),
            yaxis=dict(color='#94a3b8',tickfont=dict(size=10)),
            font=dict(color='#e2e8f0',family='Inter'),height=280,margin=dict(t=10,b=60,l=150,r=20)
        )
        st.plotly_chart(fig_cm2, use_container_width=True, config={'displayModeBar':False})
        tn,fp,fn,tp = cm_.ravel()
        prec=tp/(tp+fp) if (tp+fp) else 0; rec=tp/(tp+fn) if (tp+fn) else 0
        f1=2*prec*rec/(prec+rec) if (prec+rec) else 0
        m1_,m2_,m3_ = st.columns(3)
        m1_.metric("Precision",f"{prec*100:.1f}%")
        m2_.metric("Recall",f"{rec*100:.1f}%")
        m3_.metric("F1-Score",f"{f1*100:.1f}%")


# ╔══════════════════════════════════════════════════╗
# ║ TAB 4 – DATA EXPLORER                           ║
# ╚══════════════════════════════════════════════════╝
with tab4:
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("""<div style="font-family:'Space Grotesk',sans-serif;font-size:1.5rem;font-weight:700;
                   color:#f1f5f9;margin-bottom:20px;">🔬 Clinical Data Explorer</div>""",
                unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    for col,icon,val,lbl,color in [
        (c1,"👥",len(df),"Total Records","#3b82f6"),
        (c2,"🫀",int(df.target.sum()),"Disease Cases","#ef4444"),
        (c3,"💚",int((df.target==0).sum()),"Healthy Cases","#22c55e"),
        (c4,"📅",f"{df.age.mean():.0f} yrs","Average Age","#f59e0b"),
    ]:
        col.markdown(f"""
        <div style="background:linear-gradient(145deg,#151f30,#0f1623);
                    border:1px solid rgba(255,255,255,0.06);border-radius:14px;
                    padding:16px;text-align:center;">
          <div style="font-size:1.3rem;">{icon}</div>
          <div style="font-family:'Space Grotesk',sans-serif;font-size:1.5rem;font-weight:800;color:{color};">{val}</div>
          <div style="font-size:0.65rem;color:#64748b;letter-spacing:0.1em;text-transform:uppercase;">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    feat_opts = {
        'Age Distribution':('age','Age (years)'),'Cholesterol Level':('chol','Cholesterol (mg/dl)'),
        'Blood Pressure':('trestbps','Resting BP (mmHg)'),'Max Heart Rate':('thalach','Max HR (bpm)'),
        'ST Depression':('oldpeak','ST Depression'),
    }
    sf = st.selectbox("Select Feature to Explore", list(feat_opts.keys()))
    fc2,fl2 = feat_opts[sf]
    fig_d = go.Figure()
    fig_d.add_trace(go.Histogram(x=df[df.target==1][fc2],name='Heart Disease',nbinsx=25,
                                  marker_color='rgba(239,68,68,0.75)',opacity=0.9))
    fig_d.add_trace(go.Histogram(x=df[df.target==0][fc2],name='Healthy',nbinsx=25,
                                  marker_color='rgba(20,184,166,0.75)',opacity=0.9))
    fig_d.update_layout(
        barmode='overlay',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,22,35,0.8)',
        xaxis=dict(title=fl2,color='#64748b',gridcolor='rgba(255,255,255,0.04)'),
        yaxis=dict(title='Patient Count',color='#64748b',gridcolor='rgba(255,255,255,0.04)'),
        legend=dict(bgcolor='rgba(0,0,0,0)',font=dict(color='#e2e8f0',family='Inter')),
        font=dict(color='#e2e8f0',family='Inter'),height=300,margin=dict(t=10,b=50,l=60,r=20)
    )
    st.plotly_chart(fig_d, use_container_width=True, config={'displayModeBar':False})

    d1,d2 = st.columns(2,gap="large")
    with d1:
        fig_sc2 = px.scatter(df,x='chol',y='thalach',
            color=df.target.map({0:'Healthy',1:'Heart Disease'}),
            color_discrete_map={'Healthy':'#14b8a6','Heart Disease':'#ef4444'},
            opacity=0.6,labels={'chol':'Cholesterol (mg/dl)','thalach':'Max Heart Rate (bpm)'},
            title='Cholesterol vs Max Heart Rate')
        fig_sc2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,22,35,0.8)',
            title=dict(font=dict(family='Space Grotesk',color='#94a3b8',size=13)),
            legend=dict(bgcolor='rgba(0,0,0,0)',font=dict(color='#e2e8f0',family='Inter')),
            font=dict(color='#e2e8f0',family='Inter'),height=300,margin=dict(t=40,b=50,l=60,r=20)
        )
        st.plotly_chart(fig_sc2, use_container_width=True, config={'displayModeBar':False})
    with d2:
        ar = df.groupby('age')['target'].mean().reset_index()
        fig_ar2 = go.Figure(go.Scatter(
            x=ar['age'],y=ar['target']*100,mode='lines+markers',
            line=dict(color='#ef4444',width=2.5),marker=dict(color='#ef4444',size=5),
            fill='tozeroy',fillcolor='rgba(239,68,68,0.08)'
        ))
        fig_ar2.update_layout(
            title=dict(text='Heart Disease Risk by Age',font=dict(family='Space Grotesk',color='#94a3b8',size=13)),
            paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(15,22,35,0.8)',
            xaxis=dict(title='Age (years)',color='#64748b',gridcolor='rgba(255,255,255,0.04)'),
            yaxis=dict(title='Risk Prevalence (%)',color='#64748b',gridcolor='rgba(255,255,255,0.04)'),
            font=dict(color='#e2e8f0',family='Inter'),height=300,margin=dict(t=40,b=50,l=60,r=20)
        )
        st.plotly_chart(fig_ar2, use_container_width=True, config={'displayModeBar':False})

    with st.expander("📋 View Raw Clinical Dataset (first 30 records)"):
        st.dataframe(df.head(30), use_container_width=True)


# ╔══════════════════════════════════════════════════╗
# ║ TAB 5 – HEALTH GUIDE                            ║
# ╚══════════════════════════════════════════════════╝
with tab5:
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'Space Grotesk',sans-serif;font-size:1.5rem;font-weight:700;
                color:#f1f5f9;margin-bottom:6px;">📋 Cardiovascular Health Guide</div>
    <div style="color:#64748b;font-size:0.85rem;margin-bottom:24px;">
      Evidence-based clinical information on heart disease risk factors, prevention, and emergency signs.
    </div>""", unsafe_allow_html=True)

    g1,g2 = st.columns(2,gap="large")

    def gcard(title,icon,items,color):
        rows="".join(f"""
        <div style="display:flex;gap:10px;padding:10px 0;border-bottom:1px solid rgba(255,255,255,0.04);">
          <div style="width:6px;height:6px;background:{color};border-radius:50%;flex-shrink:0;margin-top:6px;"></div>
          <div style="font-size:0.82rem;color:#94a3b8;line-height:1.5;">{item}</div>
        </div>""" for item in items)
        return f"""
        <div style="background:linear-gradient(145deg,#0f1623,#0b1220);
                    border:1px solid rgba(255,255,255,0.06);border-radius:16px;
                    padding:22px 24px;margin-bottom:16px;">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;">
            <span style="font-size:1.4rem;">{icon}</span>
            <span style="font-family:'Space Grotesk',sans-serif;font-size:1rem;font-weight:700;color:#f1f5f9;">{title}</span>
          </div>{rows}</div>"""

    with g1:
        st.markdown(gcard("Non-Modifiable Risk Factors","🧬",[
            "<strong style='color:#f1f5f9'>Age</strong> — Risk doubles every decade after 45 (men) and 55 (women)",
            "<strong style='color:#f1f5f9'>Biological Sex</strong> — Men carry higher risk pre-menopause; risk equalizes after",
            "<strong style='color:#f1f5f9'>Family History</strong> — First-degree relative with CVD raises risk by 2–3×",
            "<strong style='color:#f1f5f9'>Ethnicity</strong> — South Asian populations carry 3–4× elevated baseline risk",
        ],"#3b82f6"), unsafe_allow_html=True)

        st.markdown(gcard("Modifiable Risk Factors","🎯",[
            "<strong style='color:#f1f5f9'>Hypertension</strong> — BP >140/90 mmHg chronically damages arterial walls",
            "<strong style='color:#f1f5f9'>Dyslipidemia</strong> — LDL >160 mg/dl accelerates atherosclerotic plaque",
            "<strong style='color:#f1f5f9'>Type 2 Diabetes</strong> — Doubles cardiovascular mortality risk",
            "<strong style='color:#f1f5f9'>Obesity</strong> — BMI >30 increases cardiac mechanical workload",
            "<strong style='color:#f1f5f9'>Smoking</strong> — 2–4× higher risk; vascular damage begins immediately",
            "<strong style='color:#f1f5f9'>Physical Inactivity</strong> — Independent major risk factor for CVD",
        ],"#ef4444"), unsafe_allow_html=True)

        st.markdown("""
        <div style="background:linear-gradient(145deg,#0f1623,#0b1220);
                    border:1px solid rgba(255,255,255,0.06);border-radius:16px;padding:20px 24px;">
          <div style="font-family:'Space Grotesk',sans-serif;font-size:1rem;font-weight:700;
                      color:#f1f5f9;margin-bottom:14px;">📊 Clinical Reference Ranges</div>
          <table style="width:100%;border-collapse:collapse;font-size:0.8rem;font-family:'Inter',sans-serif;">
            <thead><tr style="border-bottom:1px solid rgba(255,255,255,0.08);">
              <th style="text-align:left;padding:6px 0;color:#64748b;font-weight:600;">Parameter</th>
              <th style="text-align:center;padding:6px;color:#22c55e;font-weight:600;">Normal</th>
              <th style="text-align:center;padding:6px;color:#ef4444;font-weight:600;">High Risk</th>
            </tr></thead>
            <tbody>
              <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                <td style="padding:8px 0;color:#94a3b8;">Blood Pressure</td>
                <td style="text-align:center;color:#86efac;">&lt;120/80 mmHg</td>
                <td style="text-align:center;color:#fca5a5;">&gt;140/90 mmHg</td>
              </tr>
              <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                <td style="padding:8px 0;color:#94a3b8;">Total Cholesterol</td>
                <td style="text-align:center;color:#86efac;">&lt;200 mg/dl</td>
                <td style="text-align:center;color:#fca5a5;">&gt;240 mg/dl</td>
              </tr>
              <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                <td style="padding:8px 0;color:#94a3b8;">Fasting Blood Sugar</td>
                <td style="text-align:center;color:#86efac;">&lt;100 mg/dl</td>
                <td style="text-align:center;color:#fca5a5;">&gt;126 mg/dl</td>
              </tr>
              <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                <td style="padding:8px 0;color:#94a3b8;">Resting Heart Rate</td>
                <td style="text-align:center;color:#86efac;">60–100 bpm</td>
                <td style="text-align:center;color:#fca5a5;">&gt;100 or &lt;50</td>
              </tr>
              <tr>
                <td style="padding:8px 0;color:#94a3b8;">Body Mass Index</td>
                <td style="text-align:center;color:#86efac;">18.5 – 24.9</td>
                <td style="text-align:center;color:#fca5a5;">&gt;30 (Obese)</td>
              </tr>
            </tbody>
          </table>
        </div>""", unsafe_allow_html=True)

    with g2:
        st.markdown(gcard("Prevention — Physical Activity","💪",[
            "Minimum <strong style='color:#f1f5f9'>150 minutes/week</strong> moderate aerobic exercise (brisk walk, swimming)",
            "Alternatively: <strong style='color:#f1f5f9'>75 min/week</strong> vigorous activity such as running or cycling",
            "Resistance training at least <strong style='color:#f1f5f9'>2 sessions per week</strong>",
            "Break prolonged sitting every <strong style='color:#f1f5f9'>30 minutes</strong> with movement",
        ],"#22c55e"), unsafe_allow_html=True)

        st.markdown(gcard("Prevention — Diet & Nutrition","🥗",[
            "Mediterranean diet: olive oil, oily fish, legumes, whole grains, leafy greens",
            "Limit saturated fats to <strong style='color:#f1f5f9'>&lt;7%</strong> of total daily caloric intake",
            "Sodium restriction to <strong style='color:#f1f5f9'>&lt;2,300 mg/day</strong> (stricter if hypertensive)",
            "Increase dietary fiber to <strong style='color:#f1f5f9'>25–30 g/day</strong>",
            "Limit alcohol: max 1 drink/day (women), 2 drinks/day (men)",
        ],"#14b8a6"), unsafe_allow_html=True)

        st.markdown(gcard("Prevention — Lifestyle & Mental Health","🧘",[
            "Target <strong style='color:#f1f5f9'>7–9 hours</strong> of quality uninterrupted sleep nightly",
            "Practice mindfulness, yoga, or breathing techniques to lower cortisol",
            "Smoking cessation: risk drops by <strong style='color:#f1f5f9'>50% within 1 year</strong> of quitting",
            "Annual cardiac screening after age 40: ECG, lipid panel, blood pressure",
        ],"#f59e0b"), unsafe_allow_html=True)

        st.markdown("""
        <div style="background:linear-gradient(135deg,#1c0505,#2d0808);
                    border:1px solid rgba(239,68,68,0.4);border-radius:16px;padding:22px 24px;">
          <div style="font-family:'Space Grotesk',sans-serif;font-size:1rem;font-weight:700;
                      color:#fca5a5;margin-bottom:14px;">🚨 Emergency Warning Signs</div>
          <div style="font-size:0.82rem;color:#94a3b8;line-height:1.85;">
            Seek emergency care <strong style='color:#fca5a5'>immediately</strong> if you experience:<br><br>
            • Chest pain, tightness, or pressure lasting more than 5 minutes<br>
            • Pain radiating to the left arm, neck, jaw, shoulder, or back<br>
            • Sudden shortness of breath occurring at rest<br>
            • Cold sweats or nausea combined with chest discomfort<br>
            • Sudden dizziness, fainting, or loss of consciousness<br>
            • Rapid, irregular heartbeat accompanied by weakness
          </div>
          <div style="margin-top:16px;padding:10px 14px;background:rgba(239,68,68,0.1);
                      border-radius:10px;font-size:0.75rem;color:#fca5a5;font-style:italic;">
            ⚠️ CardioSense AI is a clinical support tool for educational use only.
            It does not replace diagnosis or treatment by a licensed medical professional.
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:32px;padding:20px;text-align:center;
                border-top:1px solid rgba(255,255,255,0.05);">
      <div style="font-family:'Space Grotesk',sans-serif;font-weight:700;color:#334155;font-size:0.85rem;">
        CardioSense AI · Advanced Cardiovascular Risk Prediction Platform
      </div>
      <div style="color:#1e293b;font-size:0.72rem;margin-top:4px;font-family:'Inter',sans-serif;">
        Random Forest · Gradient Boosting · Logistic Regression · Support Vector Machine | For educational use only
      </div>
    </div>""", unsafe_allow_html=True)