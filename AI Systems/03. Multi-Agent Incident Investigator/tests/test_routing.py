from src.graph.workflow import _after_critic

def test_critic_accept_routes_to_report():
    assert _after_critic({"accepted": True, "retry_count": 0, "max_retries": 2}) == "report"

def test_critic_reject_routes_to_replan():
    assert _after_critic({"accepted": False, "retry_count": 0, "max_retries": 2}) == "replan"

def test_retry_limit_routes_to_report():
    assert _after_critic({"accepted": False, "retry_count": 2, "max_retries": 2}) == "report"
