import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path("data/runs.db")

def init_db(path: Path = DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS llm_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            run_id TEXT NOT NULL,
            incident_id TEXT,
            agent TEXT,
            model TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            latency_ms REAL,
            success INTEGER,
            error TEXT
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            ts TEXT NOT NULL,
            incident_id TEXT NOT NULL,
            accepted INTEGER,
            confidence REAL,
            retry_count INTEGER,
            root_cause TEXT
        )""")

def log_call(run_id, incident_id, agent, model, input_tokens, output_tokens,
             latency_ms, success=True, error=None, path: Path = DB_PATH):
    init_db(path)
    with sqlite3.connect(path) as con:
        con.execute("""INSERT INTO llm_calls
        (ts,run_id,incident_id,agent,model,input_tokens,output_tokens,latency_ms,success,error)
        VALUES (?,?,?,?,?,?,?,?,?,?)""", (
            datetime.now(timezone.utc).isoformat(), run_id, incident_id, agent, model,
            input_tokens, output_tokens, latency_ms, int(success), error
        ))

def log_run(run_id, incident_id, accepted, confidence, retry_count, root_cause,
            path: Path = DB_PATH):
    init_db(path)
    with sqlite3.connect(path) as con:
        con.execute("""INSERT OR REPLACE INTO runs
        (run_id,ts,incident_id,accepted,confidence,retry_count,root_cause)
        VALUES (?,?,?,?,?,?,?)""", (
            run_id, datetime.now(timezone.utc).isoformat(), incident_id, int(accepted),
            confidence, retry_count, root_cause
        ))
