import io
import os
from typing import TypedDict

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

load_dotenv()

st.set_page_config(
    page_title="AI Student Performance Analyzer",
    page_icon="🎓",
    layout="wide",
)


# ---------------------------------------------------------
# 1. Sample Data (જો યુઝર CSV અપલોડ ન કરે તો ટેસ્ટિંગ માટે)
# ---------------------------------------------------------
def get_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "student_id": "S01",
                "name": "આરવ પટેલ",
                "class_grade": "10-A",
                "subject": "Maths",
                "test1": 75,
                "test2": 50,
                "test3": 38,
                "attendance_pct": 72,
            },
            {
                "student_id": "S02",
                "name": "દિયા શાહ",
                "class_grade": "10-A",
                "subject": "Science",
                "test1": 88,
                "test2": 90,
                "test3": 92,
                "attendance_pct": 96,
            },
            {
                "student_id": "S03",
                "name": "રોહન દેસાઈ",
                "class_grade": "10-B",
                "subject": "Maths",
                "test1": 60,
                "test2": 55,
                "test3": 52,
                "attendance_pct": 66,
            },
            {
                "student_id": "S04",
                "name": "મીરા જોષી",
                "class_grade": "10-B",
                "subject": "English",
                "test1": 78,
                "test2": 76,
                "test3": 74,
                "attendance_pct": 85,
            },
        ]
    )


# ---------------------------------------------------------
# 2. LangGraph State & Nodes
# ---------------------------------------------------------
class StudentState(TypedDict):
    student: dict
    avg_score: float
    risk_level: str
    remedial_plan: str


def calculate_metrics_node(state: StudentState) -> StudentState:
    s = state["student"]
    t1 = float(s.get("test1", 0))
    t2 = float(s.get("test2", 0))
    t3 = float(s.get("test3", 0))
    att = float(s.get("attendance_pct", 0))

    avg_score = round((t1 + t2 + t3) / 3.0, 2)

    # Early-warning risk rules
    if avg_score < 50 or att < 75:
        risk_level = "HIGH"
    elif avg_score < 70 or att < 85:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        **state,
        "avg_score": avg_score,
        "risk_level": risk_level,
    }


def _fallback_plan(name: str, subject: str, avg_score: float, att: float, risk: str) -> str:
    if risk == "HIGH":
        return (
            f"{name} માટે ({subject}, Avg: {avg_score}, Attendance: {att}%): "
            "તાત્કાલિક 1-on-1 mentoring, પાયાના મુદ્દાઓનું પુનરાવર્તન અને વાલી સાથે બેઠક જરૂરી છે."
        )
    if risk == "MEDIUM":
        return (
            f"{name} માટે ({subject}, Avg: {avg_score}, Attendance: {att}%): "
            "અઠવાડિક practice worksheets અને શંકા-સમાધાન સત્ર રાખવાથી સ્કોર સુધરી શકે છે."
        )
    return (
        f"{name} માટે ({subject}, Avg: {avg_score}, Attendance: {att}%): "
        "પ્રદર્શન સારું છે; Olympiad/advanced પ્રશ્નો અને peer mentoring માટે પ્રોત્સાહિત કરો."
    )


def generate_remedial_plan_node(state: StudentState) -> StudentState:
    s = state["student"]
    name = str(s.get("name", "વિદ્યાર્થી"))
    subject = str(s.get("subject", "Subject"))
    att = float(s.get("attendance_pct", 0))
    avg_score = state["avg_score"]
    risk = state["risk_level"]

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {
            **state,
            "remedial_plan": _fallback_plan(name, subject, avg_score, att, risk),
        }

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = (
            f"તમે એક અનુભવી શિક્ષક અને AI mentor છો. નીચેના વિદ્યાર્થી માટે "
            f"ગુજરાતીમાં 1-2 વાક્યનો ટૂંકો અને વ્યવહારુ remedial plan આપો:\n"
            f"નામ: {name}, વિષય: {subject}, Test1: {s.get('test1')}, "
            f"Test2: {s.get('test2')}, Test3: {s.get('test3')}, "
            f"Average: {avg_score}, Attendance: {att}%, Risk: {risk}."
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        plan_text = (response.text or "").strip()
        if not plan_text:
            plan_text = _fallback_plan(name, subject, avg_score, att, risk)
    except Exception:
        plan_text = _fallback_plan(name, subject, avg_score, att, risk)

    return {
        **state,
        "remedial_plan": plan_text,
    }


@st.cache_resource
def build_graph():
    builder = StateGraph(StudentState)
    builder.add_node("calculate_metrics", calculate_metrics_node)
    builder.add_node("generate_plan", generate_remedial_plan_node)

    builder.set_entry_point("calculate_metrics")
    builder.add_edge("calculate_metrics", "generate_plan")
    builder.add_edge("generate_plan", END)
    return builder.compile()


# ---------------------------------------------------------
# 3. Streamlit UI
# ---------------------------------------------------------
st.title("🎓 AI Student Performance Analyzer & Early-Warning Dashboard")
st.caption("Pure Python + LangGraph + Streamlit (n8n અને FastAPI વગર)")

uploaded_file = st.file_uploader("વિદ્યાર્થીઓની CSV ફાઇલ અપલોડ કરો", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.info("કોઈ CSV અપલોડ થયેલ નથી — હાલ Sample Data બતાવવામાં આવી રહ્યો છે.")
    df = get_sample_df()

required_cols = {"student_id", "name", "subject", "test1", "test2", "test3", "attendance_pct"}
missing = required_cols - set(df.columns)
if missing:
    st.error(f"CSV માં આ કૉલમ ખૂટે છે: {', '.join(sorted(missing))}")
    st.stop()

st.subheader("📋 ઇનપુટ ડેટા")
st.dataframe(df, width="stretch")

if st.button("🚀 AI વિશ્લેષણ ચલાવો", type="primary"):
    graph = build_graph()
    rows = []

    with st.spinner("LangGraph એજન્ટ વિદ્યાર્થીઓનું વિશ્લેષણ કરી રહ્યો છે..."):
        for _, row in df.iterrows():
            result = graph.invoke(
                {
                    "student": row.to_dict(),
                    "avg_score": 0.0,
                    "risk_level": "",
                    "remedial_plan": "",
                }
            )
            rows.append(
                {
                    **row.to_dict(),
                    "avg_score": result["avg_score"],
                    "risk_level": result["risk_level"],
                    "remedial_plan": result["remedial_plan"],
                }
            )

    out_df = pd.DataFrame(rows)
    st.session_state["analyzed_df"] = out_df

if "analyzed_df" in st.session_state:
    out_df = st.session_state["analyzed_df"]

    # KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("કુલ વિદ્યાર્થી", len(out_df))
    c2.metric("HIGH Risk", int((out_df["risk_level"] == "HIGH").sum()))
    c3.metric("MEDIUM Risk", int((out_df["risk_level"] == "MEDIUM").sum()))
    c4.metric("LOW Risk", int((out_df["risk_level"] == "LOW").sum()))

    # Risk Filter
    selected_risk = st.multiselect(
        "Risk Level મુજબ ફિલ્ટર કરો",
        options=["HIGH", "MEDIUM", "LOW"],
        default=["HIGH", "MEDIUM", "LOW"],
    )
    filtered_df = out_df[out_df["risk_level"].isin(selected_risk)]

    st.subheader("📊 Risk & Performance Charts")
    col_left, col_right = st.columns(2)

    with col_left:
        risk_counts = out_df["risk_level"].value_counts().reset_index()
        risk_counts.columns = ["risk_level", "count"]
        fig_risk = px.bar(
            risk_counts,
            x="risk_level",
            y="count",
            color="risk_level",
            title="Risk Level Distribution",
            color_discrete_map={"HIGH": "#d62728", "MEDIUM": "#ff7f0e", "LOW": "#2ca02c"},
        )
        st.plotly_chart(fig_risk, width="stretch")

    with col_right:
        fig_avg = px.bar(
            out_df,
            x="name",
            y="avg_score",
            color="risk_level",
            title="વિદ્યાર્થી દીઠ સરેરાશ માર્ક્સ (Average Score)",
            color_discrete_map={"HIGH": "#d62728", "MEDIUM": "#ff7f0e", "LOW": "#2ca02c"},
        )
        st.plotly_chart(fig_avg, width="stretch")

    st.subheader("📝 વિગતવાર રિપોર્ટ અને Remedial Plan")
    st.dataframe(filtered_df, width="stretch")

    csv_buf = io.StringIO()
    filtered_df.to_csv(csv_buf, index=False)
    st.download_button(
        label="⬇️ રિપોર્ટ CSV ડાઉનલોડ કરો",
        data=csv_buf.getvalue(),
        file_name="student_risk_report.csv",
        mime="text/csv",
    )