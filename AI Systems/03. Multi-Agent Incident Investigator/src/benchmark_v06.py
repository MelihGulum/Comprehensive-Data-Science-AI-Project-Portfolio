import argparse, csv, sqlite3, uuid
from pathlib import Path
from statistics import mean
from src.data.benchmark_cases import list_cases
from src.graph.workflow import build_graph
from src.baseline import run_single_agent
from src.runtime import run_id_var, incident_id_var
from src.db import init_db, DB_PATH

TERMS={
 "bad_deployment":["deployment","v2.4.0"],
 "cpu_saturation":["cpu","saturation"],
 "downstream_api":["downstream","api"],
 "consumer_crash":["crash","restart"],
}
EXPECTED={
 "bad_deployment":{"logs","metrics","pipeline"},
 "cpu_saturation":{"logs","metrics"},
 "downstream_api":{"logs","metrics","pipeline"},
 "consumer_crash":{"logs","pipeline"},
}
def correct(label,text):
    t=text.lower()
    return all(x in t for x in TERMS[label])
def tele(run):
    with sqlite3.connect(DB_PATH) as c:
        x=c.execute("select coalesce(sum(input_tokens),0),coalesce(sum(output_tokens),0),coalesce(sum(latency_ms),0),count(*) from llm_calls where run_id=?",(run,)).fetchone()
    return x
def route_f1(e,a):
    e,a=set(e),set(a); tp=len(e&a)
    p=tp/len(a) if a else 0; r=tp/len(e) if e else 0
    return 2*p*r/(p+r) if p+r else 0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",default="data/benchmark_v06.csv")
    ap.add_argument("--max-retries",type=int,default=1)
    args=ap.parse_args()
    init_db(); app=build_graph(); rows=[]
    for case in list_cases():
        # Baseline
        run="s_"+uuid.uuid4().hex[:8];run_id_var.set(run);incident_id_var.set(case["id"])
        s=run_single_agent(case); it,ot,lat,calls=tele(run)
        rows.append(dict(architecture="single_agent",case_id=case["id"],difficulty=case["difficulty"],
            label=case["label"],correct=correct(case["label"],s.root_cause),confidence=s.confidence,
            route_f1="",llm_calls=calls,total_tokens=it+ot,llm_latency_ms=lat,root_cause=s.root_cause))
        # Multi
        run="m_"+uuid.uuid4().hex[:8];run_id_var.set(run);incident_id_var.set(case["id"])
        m=app.invoke({"run_id":run,"incident_id":case["id"],"incident":case["description"],
                      "retry_count":0,"max_retries":args.max_retries})
        it,ot,lat,calls=tele(run)
        rows.append(dict(architecture="multi_agent",case_id=case["id"],difficulty=case["difficulty"],
            label=case["label"],correct=correct(case["label"],m.get("root_cause","")),
            confidence=m.get("confidence",0),route_f1=route_f1(EXPECTED[case["label"]],m.get("requested_agents",[])),
            llm_calls=calls,total_tokens=it+ot,llm_latency_ms=lat,root_cause=m.get("root_cause","")))
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print("V0.6 BENCHMARK (12 cases)")
    for arch in ("single_agent","multi_agent"):
        r=[x for x in rows if x["architecture"]==arch]
        print(f"{arch}: accuracy={sum(x['correct'] for x in r)/len(r):.0%}, avg_tokens={mean(x['total_tokens'] for x in r):.0f}, avg_calls={mean(x['llm_calls'] for x in r):.2f}, avg_latency={mean(x['llm_latency_ms'] for x in r):.0f}ms")
        for d in ("easy","medium","hard"):
            q=[x for x in r if x["difficulty"]==d]
            print(f"  {d}: {sum(x['correct'] for x in q)}/{len(q)} correct")
    m=[x for x in rows if x["architecture"]=="multi_agent"]
    print(f"multi-agent routing F1: {mean(x['route_f1'] for x in m):.2f}")
    print(f"Saved: {out}")

if __name__=="__main__": main()
