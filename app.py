import os
from datetime import datetime

import pandas as pd
import streamlit as st
from xgboost import DMatrix, XGBClassifier

st.set_page_config(page_title="Machine Health Dashboard", page_icon="⚙️", layout="wide")

@st.cache_resource
def load_model():
    m = XGBClassifier()
    m.load_model("model.json")
    return m

model = load_model()

@st.cache_resource
def load_type_models():
    out = {}
    for code, name in [("HDF", "Heat dissipation failure"), ("PWF", "Power failure"),
                       ("OSF", "Overstrain failure")]:
        m = XGBClassifier()
        m.load_model(f"model_{code}.json")
        out[name] = m
    return out

type_models = load_type_models()

def overall_risk(E):
    """Highest of the main model and the failure type models."""
    probs = [model.predict_proba(E)[:, 1]]
    probs += [m.predict_proba(E)[:, 1] for m in type_models.values()]
    return pd.DataFrame(probs).max().to_numpy()
HISTORY = "history_v2.csv"
COLS = ["Air temperature K", "Process temperature K", "Rotational speed rpm",
        "Torque Nm", "Tool wear min"]
PRESETS = {
    "Normal": ("M", 300.0, 310.0, 1500, 40.0, 100),
    "High wear": ("L", 300.0, 310.0, 1500, 53.0, 220),
    "Heat stress": ("L", 303.0, 310.5, 1320, 45.0, 100),
    "Torque strain": ("L", 300.0, 310.0, 1350, 65.0, 190),
}
KEYS = ["type", "air", "process", "speed", "torque", "wear"]
for k, v in zip(KEYS, PRESETS["Normal"]):
    st.session_state.setdefault(k, v)

# Streamlit forgets widget values on other pages unless they are re-assigned
st.session_state.setdefault("machine_id", "MC-001")
for k in [*KEYS, "machine_id"]:
    st.session_state[k] = st.session_state[k]

def apply_preset(name):
    for k, v in zip(KEYS, PRESETS[name]):
        st.session_state[k] = v

def engineer(X):
    X = X.copy()
    X["Power W"] = X["Torque Nm"] * X["Rotational speed rpm"] * 2 * 3.141592653589793 / 60
    X["Temp diff K"] = X["Process temperature K"] - X["Air temperature K"]
    X["Wear torque"] = X["Tool wear min"] * X["Torque Nm"]
    return X[model.get_booster().feature_names]

def limit_breach(E):
    """True where a documented AI4I safety limit is crossed."""
    power = (E["Power W"] < 3500) | (E["Power W"] > 9000)
    heat = (E["Temp diff K"] < 8.6) & (E["Rotational speed rpm"] < 1380)
    limit = E["Type_L"] * 11000 + E["Type_M"] * 12000
    limit = limit.where(limit > 0, 13000)
    return power | heat | (E["Wear torque"] > limit)

def features(t, values):
    row = dict(zip(COLS, values))
    row["Type_L"] = t == "L"
    row["Type_M"] = t == "M"
    return pd.DataFrame([row])

st.markdown("""<style>
.stApp{background:linear-gradient(160deg,#0b1020,#111a33 60%,#0b1020);color:#e8ecf8}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#0d1428}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label{color:#e8ecf8}
.stButton button,.stDownloadButton button{background:#1c2748;border:1px solid #3b4a7a;border-radius:10px}
.stButton button[kind="primary"]{background:linear-gradient(90deg,#06b6d4,#6366f1);border:0}
[data-testid="stMetric"]{background:#16203d;border-radius:14px}
[data-testid="stMetricValue"],[data-testid="stMetricLabel"] p{color:#e8ecf8}
.hero{padding:22px 28px;border-radius:18px;margin-bottom:18px;
background:linear-gradient(90deg,#0e7490,#4f46e5)}
.hero h1{margin:0;padding:0;font-size:32px}.hero p{margin:6px 0 0;opacity:.9}
</style>
<div class="hero"><h1>⚙️ Intelligent Machine Health Monitoring</h1>
<p>Predictive maintenance with XGBoost and explainable AI, without IoT hardware</p></div>""",
unsafe_allow_html=True)

page = st.sidebar.radio("Navigation", ["Live Diagnosis", "What-If Analysis",
                        "Fleet Check", "History", "Model Performance", "About"])
st.sidebar.info("Final Year Project\n\nData: AI4I 2020 (synthetic)\n\nModel: Tuned XGBoost")
cards = st.container()

if page == "Live Diagnosis":
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Machine parameters")
        machine_id = st.text_input("Machine ID", key="machine_id")
        for col, name in zip(st.columns(4), PRESETS):
            col.button(name, on_click=apply_preset, args=(name,))
        t = st.radio("Machine type (Low / Medium / High)", ["L", "M", "H"], key="type", horizontal=True)
        air = st.slider("Air temperature [K]", 295.0, 305.0, step=0.1, key="air")
        process = st.slider("Process temperature [K]", 305.0, 314.0, step=0.1, key="process")
        speed = st.slider("Rotational speed [rpm]", 1100, 2900, key="speed")
        torque = st.slider("Torque [Nm]", 3.0, 80.0, step=0.1, key="torque")
        wear = st.slider("Tool wear [min]", 0, 260, key="wear")
        run = st.button("Run risk analysis", type="primary")

    data = features(t, [air, process, speed, torque, wear])
    score = float(overall_risk(engineer(data))[0])
    label, color = (("HIGH RISK", "#ff4b4b") if score >= 0.5 else
                    ("MEDIUM RISK", "#ffa62b") if score >= 0.2 else
                    ("HEALTHY", "#21c38a"))
    if limit_breach(engineer(data))[0]:
        label, color = "HIGH RISK", "#ff4b4b"

    with right:
        st.subheader("Diagnostic monitor")
        st.markdown(f"""
        <div style="width:210px;height:210px;border-radius:50%;margin:auto;
        background:conic-gradient({color} {score*360}deg,#8884 0);
        display:flex;align-items:center;justify-content:center">
        <div style="width:170px;height:170px;border-radius:50%;background:#111827;
        display:flex;flex-direction:column;align-items:center;justify-content:center">
        <span style="font-size:36px;font-weight:700;color:white">{score:.1%}</span>
        <span style="color:{color};font-weight:700">{label}</span></div></div>""",
        unsafe_allow_html=True)

        st.markdown("**Why this risk? Feature impact (SHAP values)**")
        contrib = model.get_booster().predict(DMatrix(engineer(data)), pred_contribs=True)[0][:-1]
        names = ["Air temp", "Process temp", "Speed", "Torque", "Tool wear", "Type L", "Type M", "Power", "Temp diff", "Wear x torque"]
        st.bar_chart(pd.Series(contrib, index=names, name="Effect"), horizontal=True)
        st.caption("Explains the main failure model. Positive values increase its risk, negative values reduce it. "
                   "The meter shows the highest model score. Status is also HIGH RISK "
                   "when a safety limit is crossed.")

        st.markdown("**Likely failure type**")
        for col, (name, m) in zip(st.columns(3), type_models.items()):
            col.metric(name.replace(" failure", ""), f"{m.predict_proba(engineer(data))[0][1]:.0%}")

        st.markdown("**Maintenance suggestions**")
        tips = []
        if wear >= 200:
            tips.append("High tool wear: replace the tool.")
        if process - air < 8.6 and speed < 1380:
            tips.append("Poor heat dissipation: inspect the cooling system.")
        if torque * wear > {"L": 11000, "M": 12000, "H": 13000}[t]:
            tips.append("Overstrain: reduce the load or torque.")
        power = torque * speed * 2 * 3.14159 / 60
        if not 3500 <= power <= 9000:
            tips.append(f"Power {power:.0f} W is outside the safe range (3500-9000 W).")
        for tip in tips:
            st.warning(tip)
        if not tips:
            st.info("No rule-based warnings.")

    if run:
        record = data.assign(Time=datetime.now().strftime("%d-%m %H:%M:%S"),
                             Machine=machine_id, Type=t, Risk=round(score * 100, 1), Status=label)
        record[["Time", "Machine", "Type", *COLS, "Risk", "Status"]].to_csv(
            HISTORY, mode="a", index=False, header=not os.path.exists(HISTORY))
        st.toast("Result saved to history")
    report = (f"MAINTENANCE REPORT\nMachine: {machine_id}\nType: {t}\n"
              + "".join(f"{c}: {v}\n" for c, v in zip(COLS, [air, process, speed, torque, wear]))
              + f"Failure risk score: {score:.1%}\nStatus: {label}\n"
              + "".join(f"{n}: {m.predict_proba(engineer(data))[0][1]:.0%}\n" for n, m in type_models.items())
              + "Actions:\n"
              + "".join(f"- {x}\n" for x in (tips or ["No rule-based warnings."])))
    right.download_button("Download maintenance report", report, f"{machine_id}_report.txt")

elif page == "What-If Analysis":
    st.subheader("What-if analysis")
    st.write("See how the risk changes when one parameter changes. "
             "Other values come from the Live Diagnosis page. The curve shows model scores only.")
    ranges = {"Torque Nm": (10, 75), "Tool wear min": (0, 250), "Rotational speed rpm": (1200, 2800)}
    choice = st.selectbox("Parameter to vary", list(ranges))
    base = [st.session_state[k] for k in KEYS[1:]]
    low, high = ranges[choice]
    xs = [low + (high - low) * i / 60 for i in range(61)]
    rows = pd.concat([features(st.session_state["type"], base)] * len(xs), ignore_index=True)
    rows[choice] = xs
    curve = pd.DataFrame({choice: xs, "Risk %": overall_risk(engineer(rows)) * 100})
    st.line_chart(curve, x=choice, y="Risk %")

elif page == "Fleet Check":
    st.subheader("Check many machines at once")
    file = st.file_uploader("Upload a CSV in AI4I format", type="csv")
    sample = st.checkbox("Use sample machines")
    df = None
    if file:
        df = pd.read_csv(file)
    elif sample:
        df = pd.DataFrame([[p[0], *p[1:]] for p in PRESETS.values()], columns=["Type", *COLS])
    if df is not None:
        df.columns = [c.replace("[", "").replace("]", "") for c in df.columns]
        missing = [c for c in ["Type", *COLS] if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        elif (df[COLS].apply(pd.to_numeric, errors="coerce").isna().any().any()
              or not df["Type"].isin(["L", "M", "H"]).all() or df.empty):
            st.error("The file has empty or invalid values. Type must be L, M or H.")
        else:
            X = df[COLS].assign(Type_L=df["Type"] == "L", Type_M=df["Type"] == "M")
            df = df.drop(columns=["Risk", "Status"], errors="ignore")
            df["Risk %"] = (overall_risk(engineer(X)) * 100).round(1)
            breach = limit_breach(engineer(X)).to_numpy()
            df["Limit crossed"] = ["Yes" if b else "No" for b in breach]
            df = df.sort_values("Risk %", ascending=False)
            c1, c2 = st.columns(2)
            c1.metric("Machines checked", len(df), border=True)
            c2.metric("High risk machines", int(((df["Risk %"] >= 50) | (df["Limit crossed"] == "Yes")).sum()), border=True)
            st.dataframe(df.head(100), hide_index=True)
            st.download_button("Download fleet report", df.to_csv(index=False), "fleet_report.csv")

hist = pd.read_csv(HISTORY) if os.path.exists(HISTORY) else None
if page == "History":
    st.subheader("Inspection history")
    if hist is None:
        st.info("No records yet. Run a risk analysis first.")
    else:
        st.line_chart(hist["Risk"])
        st.dataframe(hist.iloc[::-1], hide_index=True)
        st.download_button("Download history", hist.to_csv(index=False), "history.csv")
        if st.button("Clear history"):
            os.remove(HISTORY)
            st.rerun()

if page == "Model Performance":
    st.subheader("Final model: tuned XGBoost with engineered features")
    for col, (k, v) in zip(st.columns(4), [("Precision", "0.92"), ("Recall", "0.81"),
                                           ("F1-score", "0.86"), ("Average precision", "0.90")]):
        col.metric(k, v, border=True)
    st.write("5-fold cross-validation on training data: precision 0.902 ± 0.045, "
             "recall 0.797 ± 0.020, F1-score 0.846 ± 0.022.")
    st.markdown("**Comparison on 2,000 test records (68 failures)**")
    st.dataframe(pd.DataFrame({
        "Model": ["Random Forest", "Random Forest + SMOTE", "XGBoost (basic)", "XGBoost (final)"],
        "Precision": [0.94, 0.47, 0.74, 0.92], "Recall": [0.47, 0.72, 0.75, 0.81],
        "F1-score": [0.63, 0.57, 0.74, 0.86]}), hide_index=True)
    left, right = st.columns(2)
    left.markdown("**Confusion matrix**")
    left.table(pd.DataFrame([[1927, 5], [13, 55]], index=["Actual normal", "Actual failure"],
                            columns=["Predicted normal", "Predicted failure"]))
    right.image("pr_curve.png")
    st.markdown("**Failure type models (test data)**")
    st.dataframe(pd.DataFrame({"Failure type": ["Heat dissipation", "Power", "Overstrain"],
                               "Precision": [0.93, 0.92, 0.94], "Recall": [0.97, 0.85, 1.00],
                               "F1-score": [0.95, 0.88, 0.97]}), hide_index=True)

if page == "About":
    st.subheader("Problem statement")
    st.write("Unexpected machine failures cause downtime and repair costs. Continuous IoT "
             "monitoring can be expensive. This system estimates failure risk from manually "
             "entered readings, so maintenance can be planned earlier.")
    st.subheader("System architecture")
    st.graphviz_chart('''digraph { rankdir=LR; bgcolor="white";
        node [shape=box, style="rounded,filled", fillcolor="#e0f2fe"];
        "Manual entry / CSV" -> "Feature engineering";
        "Feature engineering" -> "XGBoost models" -> "Dashboard";
        "Feature engineering" -> "Safety limit rules" -> "Dashboard";
        "XGBoost models" -> "SHAP explanation" -> "Dashboard"; }''')
    st.subheader("Limitations")
    st.write("- The AI4I 2020 dataset is synthetic, so real machines may behave differently.\n"
             "- Readings are entered manually, so there is no continuous monitoring.\n"
             "- Tool wear failure could not be predicted by the model.")
    st.subheader("Future scope")
    st.write("- Validate on real industrial data.\n- Connect live sensors.\n"
             "- Estimate remaining useful life.")

if page == "Live Diagnosis":
    hist = pd.read_csv(HISTORY) if os.path.exists(HISTORY) else None
    c1, c2, c3 = cards.columns(3)
    c1.metric("Total inspections", 0 if hist is None else len(hist), border=True)
    c2.metric("High risk found", 0 if hist is None else int((hist["Status"] == "HIGH RISK").sum()), border=True)
    c3.metric("Average model risk", "-" if hist is None else f"{hist['Risk'].mean():.1f}%", border=True)
