from langgraph.graph import StateGraph, START, END
from src.graph.state import InvestigationState
from src.agents.coordinator import coordinator
from src.agents.log_agent import log_agent
from src.agents.metrics_agent import metrics_agent
from src.agents.pipeline_agent import pipeline_agent
from src.agents.root_cause_agent import root_cause_agent
from src.agents.critic_agent import critic_agent
from src.agents.replan_agent import replan_agent
from src.agents.report_agent import report_agent

def _after_critic(state: InvestigationState) -> str:
    if state.get("accepted", False):
        return "report"
    if state.get("retry_count", 0) >= state.get("max_retries", 2):
        return "report"
    return "replan"

def build_graph():
    graph = StateGraph(InvestigationState)
    graph.add_node("coordinator", coordinator)
    graph.add_node("log_agent", log_agent)
    graph.add_node("metrics_agent", metrics_agent)
    graph.add_node("pipeline_agent", pipeline_agent)
    graph.add_node("root_cause", root_cause_agent)
    graph.add_node("critic", critic_agent)
    graph.add_node("replan", replan_agent)
    graph.add_node("report", report_agent)

    graph.add_edge(START, "coordinator")
    graph.add_edge("coordinator", "log_agent")
    graph.add_edge("log_agent", "metrics_agent")
    graph.add_edge("metrics_agent", "pipeline_agent")
    graph.add_edge("pipeline_agent", "root_cause")
    graph.add_edge("root_cause", "critic")
    graph.add_conditional_edges("critic", _after_critic, {
        "report": "report",
        "replan": "replan",
    })
    graph.add_edge("replan", "root_cause")
    graph.add_edge("report", END)
    return graph.compile()
