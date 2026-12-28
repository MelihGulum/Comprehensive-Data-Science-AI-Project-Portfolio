from pydantic import BaseModel, Field
from src.graph.state import InvestigationState
from src.llm import structured
from src.runtime import agent_var

class CriticDecision(BaseModel):
    accepted: bool
    critique: str
    unsupported_claims: list[str] = Field(default_factory=list)

def critic_agent(state: InvestigationState) -> dict:
    agent_var.set("critic")
    evidence = state.get("evidence", [])
    result = structured(
        f"""You are an independent incident-analysis critic.
Incident: {state['incident']}
Proposed root cause: {state.get('root_cause')}
Confidence: {state.get('confidence')}
Evidence:
{chr(10).join('- ' + x for x in evidence)}

Accept only when the causal explanation is materially supported by the evidence.
Reject if it invents a cause, contradicts evidence, or overstates certainty.
Do not add new evidence.""",
        CriticDecision,
    )
    return result.model_dump()
