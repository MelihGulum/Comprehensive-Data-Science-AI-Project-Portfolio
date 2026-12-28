import os
import pytest
from src.data.simulator import load_incident
from src.graph.workflow import build_graph

@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="requires GEMINI_API_KEY")
def test_end_to_end_incident_is_accepted():
    incident = load_incident()
    result = build_graph().invoke({"incident_id": "inc_001", "incident": incident["description"]})
    assert result["accepted"] is True
    assert result["confidence"] >= 0.5
    assert result["root_cause"]
    assert "ACCEPTED" in result["final_report"]
