from src.data.simulator import load_incident
from src.tools.log_tools import analyze_logs
from src.tools.pipeline_tools import inspect_pipeline

def test_v073_expected_tool_contracts():
    incident = load_incident()
    logs = " ".join(analyze_logs(incident["logs"])).lower()
    pipeline = " ".join(inspect_pipeline(incident["pipeline"])).lower()
    assert "processing-duration" in logs
    assert "crash/restart is unlikely" in pipeline
