from src.data.simulator import load_incident
from src.graph.state import InvestigationState
from src.tools.metric_tools import analyze_metrics

def metrics_agent(state: InvestigationState) -> dict:
    if "metrics" not in state.get("requested_agents", []):
        return {"metric_findings": []}
    if "metrics" not in state.get("requested_agents", []):
        return {}
    data = load_incident(state["incident_id"])
    return {"metric_findings": analyze_metrics(data["metrics"])}
