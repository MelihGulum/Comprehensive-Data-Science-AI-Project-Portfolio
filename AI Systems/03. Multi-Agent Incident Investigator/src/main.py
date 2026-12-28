import argparse, uuid
from src.data.simulator import load_incident, list_incidents
from src.graph.workflow import build_graph
from src.runtime import run_id_var, incident_id_var
from src.db import init_db, log_run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--incident", default="inc_001", choices=list_incidents())
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()

    init_db()
    run_id = "run_" + uuid.uuid4().hex[:10]
    run_id_var.set(run_id)
    incident_id_var.set(args.incident)

    incident = load_incident(args.incident)
    result = build_graph().invoke({
        "run_id": run_id,
        "incident_id": args.incident,
        "incident": incident["description"],
        "retry_count": 0,
        "max_retries": args.max_retries,
    })
    log_run(run_id, args.incident, result.get("accepted", False),
            result.get("confidence", 0), result.get("retry_count", 0),
            result.get("root_cause", ""))
    print(f"Run ID: {run_id}")
    print(f"Routed specialists: {result.get('requested_agents', [])}")
    print(f"Routing rationale: {result.get('routing_rationale', '')}")
    print(result["final_report"])

if __name__ == "__main__":
    main()
