from pydantic import BaseModel, Field
from src.graph.state import InvestigationState
from src.llm import structured
from src.runtime import agent_var

class RootCauseAnalysis(BaseModel):
    root_cause: str
    confidence: float = Field(ge=0.0, le=1.0)

def root_cause_agent(state: InvestigationState) -> dict:
    agent_var.set("root_cause")
    evidence = (
        state.get("log_findings", [])
        + state.get("metric_findings", [])
        + state.get("pipeline_findings", [])
    )
    revision = state.get("revision_context", "")
    result = structured(
        f"""You are a senior SRE performing root-cause analysis.
Incident: {state['incident']}

Observed evidence:
{chr(10).join('- ' + x for x in evidence)}

Previous critic feedback, if any:
{revision or 'None'}

Infer the single most likely root cause. Use ONLY supplied evidence.
If this is a revision, explicitly correct unsupported assumptions.
Be concrete but do not claim facts absent from evidence.
Return a confidence between 0 and 1.""",
        RootCauseAnalysis,
    )
    return {"root_cause": result.root_cause, "confidence": result.confidence, "evidence": evidence}
