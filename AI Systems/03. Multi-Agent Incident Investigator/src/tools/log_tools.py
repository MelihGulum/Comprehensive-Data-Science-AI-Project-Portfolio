def analyze_logs(logs: list[dict]) -> list[str]:
    findings = []
    text = " ".join(x["message"].lower() for x in logs)
    deployments = [x for x in logs if "deployment" in x["message"].lower() and "no recent" not in x["message"].lower()]
    warnings = [x for x in logs if x["level"] == "WARN"]
    errors = [x for x in logs if x["level"] == "ERROR"]

    if deployments:
        findings.append(f"Deployment event detected: {deployments[0]['message']}.")
    if "processing duration" in text:
        findings.append("Processing-duration increase detected; repeated slow batch-processing warnings are present.")
    if "cpu throttling" in text or "worker pool saturation" in text:
        findings.append("Logs indicate CPU/worker saturation.")
    if "downstream" in text and ("timeout" in text or "exceeded" in text):
        findings.append("Logs indicate downstream API timeouts.")
    if "terminated unexpectedly" in text:
        findings.append("Logs show repeated unexpected consumer termination.")
    if warnings:
        findings.append(f"{len(warnings)} warning log(s) detected.")
    if errors:
        findings.append(f"{len(errors)} error log(s) detected.")
    return findings or ["No significant log anomaly detected."]
