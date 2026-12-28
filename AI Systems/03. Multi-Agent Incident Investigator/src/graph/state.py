from typing import TypedDict

class InvestigationState(TypedDict, total=False):
    incident_id: str
    incident: str
    requested_agents: list[str]
    routing_rationale: str
    run_id: str
    log_findings: list[str]
    metric_findings: list[str]
    pipeline_findings: list[str]
    root_cause: str
    confidence: float
    evidence: list[str]
    critique: str
    unsupported_claims: list[str]
    accepted: bool
    retry_count: int
    max_retries: int
    revision_context: str
    final_report: str
