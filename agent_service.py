import os
from typing import List, Literal, TypedDict
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

# .env ફાઇલમાંથી API Key વાંચવા માટે
load_dotenv()

app = FastAPI(title="Student Early-Warning API")

# Gemini AI મોડેલ સેટઅપ
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.2,
)

# દરેક વિદ્યાર્થીનો ડેટા કેવો દેખાશે તેનો નિયમ
class StudentInput(BaseModel):
    student_id: str
    name: str
    class_grade: str
    subject: str
    test1: float
    test2: float
    test3: float
    attendance_pct: float = Field(ge=0, le=100)

class BatchInput(BaseModel):
    students: List[StudentInput]

# AI નો જવાબ કેવા ફોર્મેટમાં આવશે તેનો નિયમ
class StudentReport(BaseModel):
    student_id: str
    name: str
    avg_score: float
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    remedial_plan: str

class GraphState(TypedDict):
    students: List[dict]
    reports: List[dict]

# Node 1: સરેરાશ અને Risk Level ગણતરી
def calculate_risk_node(state: GraphState) -> GraphState:
    rows = []
    for s in state["students"]:
        avg = round((s["test1"] + s["test2"] + s["test3"]) / 3, 1)
        if avg < 45 or s["attendance_pct"] < 70:
            risk = "HIGH"
        elif avg < 65 or s["attendance_pct"] < 82:
            risk = "MEDIUM"
        else:
            risk = "LOW"
        rows.append({**s, "avg_score": avg, "risk_level": risk})
    return {"students": state["students"], "reports": rows}

# Node 2: HIGH/MEDIUM વિદ્યાર્થીઓ માટે AI ઉપાય
def advisor_node(state: GraphState) -> GraphState:
    structured_llm = llm.with_structured_output(StudentReport)
    final_rows = []

    for r in state["reports"]:
        if r["risk_level"] == "LOW":
            final_rows.append({
                "student_id": r["student_id"],
                "name": r["name"],
                "avg_score": r["avg_score"],
                "risk_level": r["risk_level"],
                "remedial_plan": "પ્રદર્શન સારું છે; વધારાના પ્રેક્ટિસ પ્રશ્નો આપો.",
            })
            continue

        try:
            prompt = (
                f"વિદ્યાર્થી: {r['name']}, વિષય: {r['subject']}, "
                f"સરેરાશ: {r['avg_score']}%, હાજરી: {r['attendance_pct']}%, "
                f"જોખમ: {r['risk_level']}. "
                "ગુજરાતીમાં 1-2 વાક્યનો સરળ remedial_plan આપો."
            )
            ai_out: StudentReport = structured_llm.invoke(prompt)
            final_rows.append(ai_out.model_dump())
            
        except Exception as e:
            final_rows.append({
                "student_id": r["student_id"],
                "name": r["name"],
                "avg_score": r["avg_score"],
                "risk_level": r["risk_level"],
                "remedial_plan": f"Fallback plan: નિયમિત પ્રેક્ટિસ અને હાજરી પર ધ્યાન આપો. (Error: {type(e).__name__})",
            })

# LangGraph Workflow જોડવો
builder = StateGraph(GraphState)
builder.add_node("calc", calculate_risk_node)
builder.add_node("advisor", advisor_node)
builder.set_entry_point("calc")
builder.add_edge("calc", "advisor")
builder.add_edge("advisor", END)
graph = builder.compile()

@app.post("/analyze")
def analyze_students(data: BatchInput):
    payload = [s.model_dump() for s in data.students]
    result = graph.invoke({"students": payload, "reports": []})
    return {"results": result["reports"]}