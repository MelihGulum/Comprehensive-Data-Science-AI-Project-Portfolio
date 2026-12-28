from src.data.simulator import load_incident
from src.graph.state import InvestigationState
from src.tools.pipeline_tools import inspect_pipeline

def pipeline_agent(state: InvestigationState) -> dict:
    if "pipeline" not in state.get("requested_agents", []):
        return {"pipeline_findings": []}
    if "pipeline" not in state.get("requested_agents", []):
        return {}
    data = load_incident(state["incident_id"])
    return {"pipeline_findings": inspect_pipeline(data["pipeline"])}
