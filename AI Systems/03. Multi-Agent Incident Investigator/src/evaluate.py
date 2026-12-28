import argparse, csv, uuid
from pathlib import Path
from src.data.simulator import load_incident, list_incidents
from src.graph.workflow import build_graph
from src.runtime import run_id_var, incident_id_var
from src.db import init_db, log_run

def keyword_match(label: str, text: str) -> bool:
    text = text.lower()
    terms = {
        "bad_deployment": ["deployment", "v2.4.0"],
        "cpu_saturation": ["cpu", "saturation"],
        "downstream_api": ["downstream", "api"],
        "consumer_crash": ["crash", "restart"],
    }
    return all(term in text for term in terms[label])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/evaluation.csv")
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()
    init_db()
    app = build_graph()
    rows = []
    for incident_id in list_incidents():
        run_id = "run_" + uuid.uuid4().hex[:10]
        run_id_var.set(run_id); incident_id_var.set(incident_id)
        incident = load_incident(incident_id)
        result = app.invoke({
            "run_id": run_id, "incident_id": incident_id,
            "incident": incident["description"],
            "retry_count": 0, "max_retries": args.max_retries,
        })
        log_run(run_id, incident_id, result.get("accepted", False),
                result.get("confidence", 0), result.get("retry_count", 0),
                result.get("root_cause", ""))
        rows.append({
            "run_id": run_id, "incident_id": incident_id,
            "ground_truth_label": incident["ground_truth_label"],
            "routed_agents": "|".join(result.get("requested_agents", [])),
            "accepted": result.get("accepted", False),
            "confidence": result.get("confidence", 0),
            "retry_count": result.get("retry_count", 0),
            "keyword_correct": keyword_match(incident["ground_truth_label"], result.get("root_cause", "")),
            "root_cause": result.get("root_cause", ""),
        })
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    correct=sum(r["keyword_correct"] for r in rows)
    print(f"Evaluated {len(rows)} incidents; keyword accuracy={correct/len(rows):.0%}; saved={out}")
    print("Detailed LLM telemetry: data/runs.db")

if __name__ == "__main__":
    main()
