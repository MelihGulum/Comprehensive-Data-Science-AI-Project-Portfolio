from src.graph.state import InvestigationState

def report_agent(state: InvestigationState) -> dict:
    evidence_lines = "\n".join(f"- {item}" for item in state.get("evidence", []))
    status = "ACCEPTED" if state.get("accepted") else "UNRESOLVED"
    report = f"""INCIDENT INVESTIGATION REPORT
=============================
Incident: {state["incident"]}
Status: {status}
LLM revision attempts: {state.get("retry_count", 0)}

Most likely root cause:
{state.get("root_cause", "Unknown")}

Confidence: {state.get("confidence", 0):.0%}

Evidence:
{evidence_lines}

Critic:
{state.get("critique", "Not evaluated")}
"""
    return {"final_report": report}
