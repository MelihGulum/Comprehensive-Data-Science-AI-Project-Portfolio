from src.data.simulator import load_incident
from src.tools.log_tools import analyze_logs
from src.tools.metric_tools import analyze_metrics
from src.tools.pipeline_tools import inspect_pipeline

def test_log_agent_detects_deployment_and_slow_processing():
    data = load_incident()
    findings = " ".join(analyze_logs(data["logs"])).lower()
    assert "deployment" in findings
    assert "processing-duration" in findings

def test_metrics_detect_lag_and_latency_growth():
    data = load_incident()
    findings = " ".join(analyze_metrics(data["metrics"])).lower()
    assert "consumer lag increased" in findings
    assert "processing latency increased" in findings

def test_pipeline_rules_out_common_failures():
    data = load_incident()
    findings = " ".join(inspect_pipeline(data["pipeline"])).lower()
    assert "crash/restart is unlikely" in findings
    assert "downstream api failure is not indicated" in findings
