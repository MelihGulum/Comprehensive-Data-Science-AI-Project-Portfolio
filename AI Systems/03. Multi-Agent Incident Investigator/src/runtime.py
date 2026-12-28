from contextvars import ContextVar

run_id_var = ContextVar("run_id", default="unknown")
incident_id_var = ContextVar("incident_id", default="unknown")
agent_var = ContextVar("agent", default="unknown")
