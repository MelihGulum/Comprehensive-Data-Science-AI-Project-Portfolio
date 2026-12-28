def inspect_pipeline(pipeline: dict) -> list[str]:
    findings = [
        f"Consumer status is {pipeline['consumer_status']} with {pipeline['restarts']} restarts.",
        f"Current deployed version is {pipeline['version']} (deployed at {pipeline['deployment_at']}).",
        f"Downstream API status is {pipeline['downstream_api']}."
    ]
    if pipeline["restarts"] >= 3 or pipeline["consumer_status"] == "restarting":
        findings.append("Repeated consumer crashes/restarts are strongly indicated.")
    elif pipeline["consumer_status"] == "running":
        findings.append("Consumer crash/restart is unlikely.")
    if pipeline["downstream_api"] == "degraded":
        findings.append("Downstream API degradation is strongly indicated.")
    elif pipeline["downstream_api"] == "healthy":
        findings.append("Downstream API failure is not indicated.")
    return findings
