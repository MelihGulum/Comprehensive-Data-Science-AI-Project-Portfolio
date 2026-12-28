INCIDENTS = {
    "inc_001": {
        "description": "Kafka consumer lag suddenly increased and recommendation pipeline is slowing down.",
        "logs": [
            {"level":"INFO","message":"deployment recommendation-consumer:v2.4.0 completed"},
            {"level":"WARN","message":"batch processing duration increased after deployment"},
        ],
        "metrics": {
            "consumer_lag":[100,180,500,1100],
            "processing_latency_ms":[500,700,2500,4800],
            "cpu_pct":[40,45,48,50],
            "memory_pct":[50,51,52,53],
        },
        "pipeline": {
            "service":"recommendation-consumer","version":"v2.4.0",
            "deployment_at":"10:00","consumer_status":"running",
            "restarts":0,"downstream_api":"healthy",
        },
        "ground_truth_label":"bad_deployment",
        "ground_truth":"bad_deployment",
    },
    "inc_002": {
        "description": "Orders consumer lag is rising while processing latency is stable.",
        "logs": [
            {"level":"WARN","message":"CPU throttling detected"},
            {"level":"WARN","message":"worker pool saturation"},
        ],
        "metrics": {
            "consumer_lag":[80,150,500,1200],
            "processing_latency_ms":[500,510,530,550],
            "cpu_pct":[70,88,96,98],
            "memory_pct":[48,49,50,51],
        },
        "pipeline": {
            "service":"orders-consumer","version":"v1.8.2",
            "deployment_at":"last week","consumer_status":"running",
            "restarts":0,"downstream_api":"healthy",
        },
        "ground_truth_label":"cpu_saturation",
        "ground_truth":"cpu_saturation",
    },
    "inc_003": {
        "description": "Payment consumer latency and Kafka lag increased without a recent deployment.",
        "logs": [
            {"level":"WARN","message":"downstream payment-profile API timeout"},
            {"level":"ERROR","message":"downstream request exceeded timeout"},
        ],
        "metrics": {
            "consumer_lag":[70,150,400,950],
            "processing_latency_ms":[430,900,2200,3900],
            "cpu_pct":[35,37,40,42],
            "memory_pct":[50,51,52,53],
        },
        "pipeline": {
            "service":"payment-consumer","version":"v3.1.0",
            "deployment_at":"2 days ago","consumer_status":"running",
            "restarts":0,"downstream_api":"degraded",
        },
        "ground_truth_label":"downstream_api",
        "ground_truth":"downstream_api",
    },
    "inc_004": {
        "description": "Inventory stream lag is rising while processing latency remains stable.",
        "logs": [
            {"level":"ERROR","message":"consumer process terminated unexpectedly"},
            {"level":"INFO","message":"consumer restarted"},
        ],
        "metrics": {
            "consumer_lag":[30,120,500,1500],
            "processing_latency_ms":[410,420,430,450],
            "cpu_pct":[30,31,30,29],
            "memory_pct":[45,46,45,44],
        },
        "pipeline": {
            "service":"inventory-consumer","version":"v5.0.1",
            "deployment_at":"yesterday","consumer_status":"restarting",
            "restarts":6,"downstream_api":"healthy",
        },
        "ground_truth_label":"consumer_crash",
        "ground_truth":"consumer_crash",
    },
}

def list_incidents():
    return list(INCIDENTS.keys())

def load_incident(incident_id: str = "inc_001"):
    if incident_id not in INCIDENTS:
        raise KeyError(f"Unknown incident: {incident_id}")
    return INCIDENTS[incident_id]
