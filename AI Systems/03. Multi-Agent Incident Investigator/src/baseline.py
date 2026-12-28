from pydantic import BaseModel, Field
from src.llm import structured
from src.runtime import agent_var

class SingleAgentResult(BaseModel):
    root_cause: str
    confidence: float = Field(ge=0, le=1)

def run_single_agent(incident: dict) -> SingleAgentResult:
    agent_var.set("single_agent")
    # Fair baseline: same raw observability inputs, one LLM call, no specialists/critic.
    return structured(
        f"""You are a senior SRE. Diagnose the single most likely root cause.

Incident:
{incident['description']}

Raw logs:
{incident['logs']}

Raw metrics:
{incident['metrics']}

Pipeline state:
{incident['pipeline']}

Use only supplied evidence. Return one concrete root cause and confidence.""",
        SingleAgentResult,
    )
