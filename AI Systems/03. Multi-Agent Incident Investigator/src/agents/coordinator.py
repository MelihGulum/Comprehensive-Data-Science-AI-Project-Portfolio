from pydantic import BaseModel, Field
from src.graph.state import InvestigationState
from src.llm import structured
from src.runtime import agent_var

class RoutingDecision(BaseModel):
    agents: list[str] = Field(description="Subset of: logs, metrics, pipeline")
    rationale: str

def coordinator(state: InvestigationState) -> dict:
    agent_var.set("coordinator")
    decision = structured(
        f"""You coordinate an SRE incident investigation.
Incident: {state['incident']}
Choose the minimum useful specialist set from: logs, metrics, pipeline.
logs = application log anomalies
metrics = CPU/memory/latency/Kafka lag
pipeline = deployment, restart, downstream dependency state
For ambiguous incidents, choose multiple specialists.
Return only supported specialist names.""",
        RoutingDecision,
    )
    allowed = {"logs", "metrics", "pipeline"}
    agents = [a for a in decision.agents if a in allowed]
    if not agents:
        agents = ["logs", "metrics", "pipeline"]
    return {"requested_agents": agents, "routing_rationale": decision.rationale}
