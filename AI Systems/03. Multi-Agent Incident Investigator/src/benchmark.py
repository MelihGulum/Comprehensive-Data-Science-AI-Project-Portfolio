import argparse, csv, sqlite3, uuid
from pathlib import Path
from statistics import mean
from src.data.simulator import load_incident, list_incidents
from src.graph.workflow import build_graph
from src.baseline import run_single_agent
from src.runtime import run_id_var, incident_id_var
from src.db import init_db, log_run, DB_PATH

TERMS = {
    "bad_deployment": ["deployment", "v2.4.0"],
    "cpu_saturation": ["cpu", "saturation"],
    "downstream_api": ["downstream", "api"],
    "consumer_crash": ["crash", "restart"],
}

EXPECTED_ROUTE = {
    "bad_deployment": {"logs", "metrics", "pipeline"},
    "cpu_saturation": {"logs", "metrics"},
    "downstream_api": {"logs", "metrics", "pipeline"},
    "consumer_crash": {"logs", "pipeline"},
}

def correct(label, text):
    t=text.lower()
    return all(x in t for x in TERMS[label])

def telemetry(run_id):
    with sqlite3.connect(DB_PATH) as con:
        row=con.execute("""SELECT COALESCE(SUM(input_tokens),0),
            COALESCE(SUM(output_tokens),0), COALESCE(SUM(latency_ms),0),
            COUNT(*) FROM llm_calls WHERE run_id=?""",(run_id,)).fetchone()
    return {"input_tokens":row[0],"output_tokens":row[1],"llm_latency_ms":row[2],"llm_calls":row[3]}

def route_scores(expected, actual):
    e,a=set(expected),set(actual)
    tp=len(e&a)
    precision=tp/len(a) if a else 0
    recall=tp/len(e) if e else 0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0
    exact=e==a
    return precision,recall,f1,exact

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",default="data/benchmark.csv")
    ap.add_argument("--max-retries",type=int,default=2)
    args=ap.parse_args()
    init_db()
    app=build_graph()
    rows=[]

    for incident_id in list_incidents():
        incident=load_incident(incident_id)
        label=incident["ground_truth_label"]

        # Single-agent baseline
        srun="single_"+uuid.uuid4().hex[:10]
        run_id_var.set(srun); incident_id_var.set(incident_id)
        s=run_single_agent(incident)
        st=telemetry(srun)
        rows.append({
            "architecture":"single_agent","run_id":srun,"incident_id":incident_id,
            "label":label,"correct":correct(label,s.root_cause),
            "confidence":s.confidence,"accepted":"","retry_count":0,
            "routed_agents":"","route_precision":"","route_recall":"",
            "route_f1":"","route_exact":"","root_cause":s.root_cause,**st
        })

        # Multi-agent system
        mrun="multi_"+uuid.uuid4().hex[:10]
        run_id_var.set(mrun); incident_id_var.set(incident_id)
        m=app.invoke({"run_id":mrun,"incident_id":incident_id,
            "incident":incident["description"],"retry_count":0,
            "max_retries":args.max_retries})
        log_run(mrun,incident_id,m.get("accepted",False),m.get("confidence",0),
                m.get("retry_count",0),m.get("root_cause",""))
        mt=telemetry(mrun)
        actual=m.get("requested_agents",[])
        rp,rr,rf,re=route_scores(EXPECTED_ROUTE[label],actual)
        rows.append({
            "architecture":"multi_agent","run_id":mrun,"incident_id":incident_id,
            "label":label,"correct":correct(label,m.get("root_cause","")),
            "confidence":m.get("confidence",0),"accepted":m.get("accepted",False),
            "retry_count":m.get("retry_count",0),
            "routed_agents":"|".join(actual),"route_precision":rp,
            "route_recall":rr,"route_f1":rf,"route_exact":re,
            "root_cause":m.get("root_cause",""),**mt
        })

    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

    print("\\nBENCHMARK SUMMARY")
    print("="*65)
    for arch in ("single_agent","multi_agent"):
        r=[x for x in rows if x["architecture"]==arch]
        acc=sum(bool(x["correct"]) for x in r)/len(r)
        print(f"{arch:12} accuracy={acc:.0%} | avg calls={mean(x['llm_calls'] for x in r):.2f} "
              f"| avg tokens={mean(x['input_tokens']+x['output_tokens'] for x in r):.0f} "
              f"| avg LLM latency={mean(x['llm_latency_ms'] for x in r):.0f} ms")
    mr=[x for x in rows if x["architecture"]=="multi_agent"]
    print(f"multi routing avg F1={mean(x['route_f1'] for x in mr):.2f} | "
          f"exact={sum(x['route_exact'] for x in mr)/len(mr):.0%}")
    print(f"Saved: {out}")

if __name__=="__main__":
    main()
