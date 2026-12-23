Project : AI Student Performance Analyzer & Early-Warning Dashboard
Technologies: Python, LangGraph, Google Gemini AI, Streamlit, Pandas, Plotly, SMTP Automation
• Developed an end-to-end, single-file EdTech analytics dashboard to analyze student performance,
identify academic risks early, and generate actionable remedial plans.
• Built a deterministic LangGraph workflow (StateGraph) to compute average scores, classify students
into HIGH, MEDIUM, and LOW risk categories, and route them for AI-driven feedback.
• Integrated Google Gemini AI (gemini-2.5-flash) with a graceful rule-based fallback mechanism to
deliver personalized, Gujarati-language remedial plans without application downtime.
• Designed an interactive Streamlit UI featuring CSV ingestion, dynamic KPI cards, multi-select risk
filtering, Plotly visualizations, and one-click CSV report exports.
• Automated early-warning notifications for educators by integrating Python smtplib with Gmail App
Passwords to dispatch consolidated HIGH-risk student alerts directly from the dashboard.
