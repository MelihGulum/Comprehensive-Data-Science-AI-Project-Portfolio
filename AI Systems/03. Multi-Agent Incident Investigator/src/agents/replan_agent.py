from src.graph.state import InvestigationState

def replan_agent(state: InvestigationState) -> dict:
    retry_count = state.get("retry_count", 0) + 1
    unsupported = state.get("unsupported_claims", [])
    critique = state.get("critique", "")
    revision_context = (
        f"Critic rejected attempt {retry_count}. Critique: {critique}. "
        f"Unsupported claims: {unsupported}. Re-analyze the same evidence conservatively."
    )
    return {"retry_count": retry_count, "revision_context": revision_context}
