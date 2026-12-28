def _growth(values: list[float]) -> float:
    if not values or values[0] == 0:
        return 0.0
    return (values[-1] - values[0]) / values[0]

def analyze_metrics(metrics: dict[str, list[float]]) -> list[str]:
    findings = []
    lag_growth = _growth(metrics["consumer_lag"])
    latency_growth = _growth(metrics["processing_latency_ms"])
    if lag_growth > 1.0:
        findings.append(f"Kafka consumer lag increased {lag_growth:.1f}x relative to baseline.")
    if latency_growth > 1.0:
        findings.append(f"Processing latency increased {latency_growth:.1f}x relative to baseline.")

    cpu = metrics["cpu_pct"]
    memory = metrics["memory_pct"]
    if max(cpu) >= 90:
        findings.append(f"CPU reached saturation ({max(cpu):.0f}%).")
    else:
        findings.append("CPU stayed below saturation levels.")
    if max(memory) >= 90:
        findings.append(f"Memory reached saturation ({max(memory):.0f}%).")
    else:
        findings.append("Memory stayed below saturation levels.")
    return findings
