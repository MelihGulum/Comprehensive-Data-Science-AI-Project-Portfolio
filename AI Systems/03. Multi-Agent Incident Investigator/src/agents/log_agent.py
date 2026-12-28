from src.data.simulator import load_incident
from src.graph.state import InvestigationState
from src.tools.log_tools import analyze_logs

def log_agent(state: InvestigationState) -> dict:
    if "log" not in state.get("requested_agents", []):
        return {"log_findings": []}
    if "logs" not in state.get("requested_agents", []):
        return {}
    data = load_incident(state["incident_id"])
    return {"log_findings": analyze_logs(data["logs"])}
