# v0.6 keeps the benchmark intentionally modest (12 cases) to stay intermediate-high.
# Cases vary wording and signal clarity but reuse four understandable incident families.

CASES = [
 {"id":"b01","label":"bad_deployment","difficulty":"easy","description":"Kafka lag rose immediately after recommendation-consumer v2.4.0 deployment.",
  "logs":[{"level":"INFO","message":"deployment recommendation-consumer:v2.4.0 completed"},{"level":"WARN","message":"processing duration increased after deployment"}],
  "metrics":{"consumer_lag":[100,180,500,1100],"processing_latency_ms":[500,700,2500,4800],"cpu_pct":[40,45,48,50],"memory_pct":[50,51,52,53]},
  "pipeline":{"service":"recommendation-consumer","version":"v2.4.0","deployment_at":"10:00","consumer_status":"running","restarts":0,"downstream_api":"healthy"}},
 {"id":"b02","label":"bad_deployment","difficulty":"medium","description":"Recommendation consumer is falling behind; resource usage looks normal.",
  "logs":[{"level":"INFO","message":"deployment recommendation-consumer:v2.4.0 completed"},{"level":"WARN","message":"batch processing duration=4.6s"}],
  "metrics":{"consumer_lag":[100,130,300,800],"processing_latency_ms":[500,600,1800,4200],"cpu_pct":[42,45,47,49],"memory_pct":[52,53,54,54]},
  "pipeline":{"service":"recommendation-consumer","version":"v2.4.0","deployment_at":"10:00","consumer_status":"running","restarts":0,"downstream_api":"healthy"}},
 {"id":"b03","label":"bad_deployment","difficulty":"hard","description":"Consumer lag and processing latency increased during the morning.",
  "logs":[{"level":"INFO","message":"deployment recommendation-consumer:v2.4.0 completed"},{"level":"INFO","message":"consumer remains alive"}],
  "metrics":{"consumer_lag":[90,120,260,620],"processing_latency_ms":[480,550,1300,3000],"cpu_pct":[44,47,49,52],"memory_pct":[55,55,56,57]},
  "pipeline":{"service":"recommendation-consumer","version":"v2.4.0","deployment_at":"09:55","consumer_status":"running","restarts":0,"downstream_api":"healthy"}},

 {"id":"c01","label":"cpu_saturation","difficulty":"easy","description":"Orders consumer lag rose while CPU hit 98%.",
  "logs":[{"level":"WARN","message":"CPU throttling detected"},{"level":"WARN","message":"worker pool saturation"}],
  "metrics":{"consumer_lag":[80,150,500,1200],"processing_latency_ms":[500,510,530,550],"cpu_pct":[70,88,96,98],"memory_pct":[48,49,50,51]},
  "pipeline":{"service":"orders-consumer","version":"v1.8.2","deployment_at":"yesterday","consumer_status":"running","restarts":0,"downstream_api":"healthy"}},
 {"id":"c02","label":"cpu_saturation","difficulty":"medium","description":"Orders stream throughput dropped without a recent deployment.",
  "logs":[{"level":"WARN","message":"worker pool saturation"},{"level":"INFO","message":"no deployment today"}],
  "metrics":{"consumer_lag":[70,120,350,900],"processing_latency_ms":[490,500,520,540],"cpu_pct":[72,85,93,97],"memory_pct":[50,51,52,53]},
  "pipeline":{"service":"orders-consumer","version":"v1.8.2","deployment_at":"last week","consumer_status":"running","restarts":0,"downstream_api":"healthy"}},
 {"id":"c03","label":"cpu_saturation","difficulty":"hard","description":"Consumer lag is accumulating although dependencies are healthy.",
  "logs":[{"level":"WARN","message":"CPU throttling detected"}],
  "metrics":{"consumer_lag":[60,100,280,700],"processing_latency_ms":[500,510,515,530],"cpu_pct":[75,84,91,95],"memory_pct":[47,48,49,50]},
  "pipeline":{"service":"orders-consumer","version":"v1.8.2","deployment_at":"last week","consumer_status":"running","restarts":0,"downstream_api":"healthy"}},

 {"id":"d01","label":"downstream_api","difficulty":"easy","description":"Payment processing slowed while the downstream profile API is degraded.",
  "logs":[{"level":"WARN","message":"downstream payment-profile API timeout"},{"level":"ERROR","message":"downstream request exceeded timeout"}],
  "metrics":{"consumer_lag":[70,150,400,950],"processing_latency_ms":[430,900,2200,3900],"cpu_pct":[35,37,40,42],"memory_pct":[50,51,52,53]},
  "pipeline":{"service":"payment-consumer","version":"v3.1.0","deployment_at":"2 days ago","consumer_status":"running","restarts":0,"downstream_api":"degraded"}},
 {"id":"d02","label":"downstream_api","difficulty":"medium","description":"Payment consumer latency and lag increased with normal CPU.",
  "logs":[{"level":"WARN","message":"downstream payment-profile API timeout"}],
  "metrics":{"consumer_lag":[80,140,330,800],"processing_latency_ms":[450,700,1700,3200],"cpu_pct":[36,38,39,41],"memory_pct":[51,52,52,53]},
  "pipeline":{"service":"payment-consumer","version":"v3.1.0","deployment_at":"2 days ago","consumer_status":"running","restarts":0,"downstream_api":"degraded"}},
 {"id":"d03","label":"downstream_api","difficulty":"hard","description":"Payment event throughput fell; local resources remain normal.",
  "logs":[{"level":"ERROR","message":"downstream request exceeded 3s timeout"}],
  "metrics":{"consumer_lag":[75,130,290,690],"processing_latency_ms":[440,650,1500,2800],"cpu_pct":[34,36,38,40],"memory_pct":[49,50,51,52]},
  "pipeline":{"service":"payment-consumer","version":"v3.1.0","deployment_at":"2 days ago","consumer_status":"running","restarts":0,"downstream_api":"degraded"}},

 {"id":"r01","label":"consumer_crash","difficulty":"easy","description":"Inventory stream stopped progressing after repeated consumer restarts.",
  "logs":[{"level":"ERROR","message":"consumer process terminated unexpectedly"},{"level":"INFO","message":"consumer restarted"}],
  "metrics":{"consumer_lag":[30,120,500,1500],"processing_latency_ms":[410,420,430,450],"cpu_pct":[30,31,30,29],"memory_pct":[45,46,45,44]},
  "pipeline":{"service":"inventory-consumer","version":"v5.0.1","deployment_at":"yesterday","consumer_status":"restarting","restarts":6,"downstream_api":"healthy"}},
 {"id":"r02","label":"consumer_crash","difficulty":"medium","description":"Inventory lag is rising but CPU and latency look normal.",
  "logs":[{"level":"ERROR","message":"consumer process terminated unexpectedly"},{"level":"INFO","message":"consumer restarted"}],
  "metrics":{"consumer_lag":[40,100,360,1000],"processing_latency_ms":[420,425,430,440],"cpu_pct":[31,30,32,30],"memory_pct":[46,46,45,45]},
  "pipeline":{"service":"inventory-consumer","version":"v5.0.1","deployment_at":"yesterday","consumer_status":"restarting","restarts":5,"downstream_api":"healthy"}},
 {"id":"r03","label":"consumer_crash","difficulty":"hard","description":"Inventory stream intermittently loses progress while dependencies remain healthy.",
  "logs":[{"level":"ERROR","message":"consumer process terminated unexpectedly"}],
  "metrics":{"consumer_lag":[35,90,250,720],"processing_latency_ms":[415,420,425,435],"cpu_pct":[29,30,31,30],"memory_pct":[44,45,45,46]},
  "pipeline":{"service":"inventory-consumer","version":"v5.0.1","deployment_at":"yesterday","consumer_status":"restarting","restarts":4,"downstream_api":"healthy"}},
]

def list_cases():
    return CASES.copy()
