import uuid
import time
import sqlite3
from html import escape
from textwrap import dedent

import streamlit as st

from src.data.simulator import load_incident, list_incidents
from src.graph.workflow import build_graph
from src.runtime import run_id_var, incident_id_var
from src.db import init_db, log_run, DB_PATH


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Multi-Agent Incident Investigator",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLES
# ============================================================

st.markdown(
    """
<style>
    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,.18);
    }
    
    .hero-copy {
        opacity: .65;
        max-width: 780px;
        margin-top: .55rem;
        font-size: .95rem;
    }

    .status-pill {
        display: inline-block;
        padding: .32rem .72rem;
        border-radius: 999px;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .04em;
        border: 1px solid rgba(128,128,128,.25);
    }

    .status-success {
        background: rgba(34,197,94,.10);
        border-color: rgba(34,197,94,.35);
    }

    .status-warning {
        background: rgba(245,158,11,.10);
        border-color: rgba(245,158,11,.35);
    }

    .status-neutral {
        background: rgba(128,128,128,.08);
    }

    .panel {
        border: 1px solid rgba(128,128,128,.18);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        margin-bottom: .8rem;
        background: rgba(128,128,128,.025);
    }

    .panel-title {
        font-size: .76rem;
        text-transform: uppercase;
        letter-spacing: .09em;
        font-weight: 700;
        opacity: .55;
        margin-bottom: .65rem;
    }

    .root-cause {
        font-size: 1.05rem;
        line-height: 1.7;
    }

    .agent-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: .68rem .15rem;
        border-bottom: 1px solid rgba(128,128,128,.12);
        gap: 1rem;
    }

    .agent-row:last-child {
        border-bottom: none;
    }

    .agent-name {
        font-weight: 650;
        font-size: .9rem;
    }

    .agent-meta {
        font-size: .76rem;
        opacity: .55;
        margin-top: .15rem;
    }

    .agent-state {
        font-size: .72rem;
        font-weight: 700;
        white-space: nowrap;
    }

    .graph {
        padding: 1.2rem .5rem .4rem .5rem;
        text-align: center;
    }

    .graph-node {
        display: inline-block;
        min-width: 135px;
        padding: .7rem .9rem;
        border-radius: 10px;
        border: 1px solid rgba(128,128,128,.28);
        font-size: .82rem;
        font-weight: 650;
        background: rgba(128,128,128,.04);
    }

    .graph-active {
        border-color: rgba(34,197,94,.65);
        background: rgba(34,197,94,.08);
    }

    .graph-skipped {
        opacity: .35;
    }

    .graph-arrow {
        opacity: .35;
        font-size: 1.1rem;
        margin: .25rem 0;
    }

    .graph-agents {
        display: flex;
        justify-content: center;
        gap: .65rem;
        flex-wrap: wrap;
    }

    .evidence-item {
        border-left: 2px solid rgba(128,128,128,.35);
        padding: .45rem 0 .45rem .8rem;
        margin-bottom: .55rem;
        font-size: .87rem;
        line-height: 1.5;
    }

    .mono {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: .78rem;
    }

    .footer-note {
        opacity: .45;
        font-size: .75rem;
        margin-top: 1rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,.16);
        border-radius: 12px;
        padding: .8rem 1rem;
        background: rgba(128,128,128,.02);
    }

    div[data-testid="stMetricLabel"] {
        opacity: .6;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

SPECIALISTS = {
    "logs": ("Log Agent", "Application logs & anomalies"),
    "metrics": ("Metrics Agent", "CPU, memory, latency & Kafka lag"),
    "pipeline": ("Pipeline Agent", "Deployments, restarts & dependencies"),
}


def safe(value):
    return escape(str(value or ""))


def get_telemetry(run_id):
    """Read telemetry already written by src.llm."""
    try:
        with sqlite3.connect(DB_PATH) as con:
            rows = con.execute(
                """
                SELECT
                    agent,
                    model,
                    input_tokens,
                    output_tokens,
                    latency_ms,
                    success
                FROM llm_calls
                WHERE run_id = ?
                ORDER BY id
                """,
                (run_id,),
            ).fetchall()
    except Exception:
        return []

    return [
        {
            "agent": row[0],
            "model": row[1],
            "input_tokens": row[2] or 0,
            "output_tokens": row[3] or 0,
            "latency_ms": row[4] or 0,
            "success": bool(row[5]),
        }
        for row in rows
    ]


def render_graph(routed_agents=None, accepted=None, started=False):
    routed = set(routed_agents or [])

    st.markdown("##### INVESTIGATION GRAPH")
    st.caption("Live view of the multi-agent orchestration pipeline")

    # ---------------------------------------------------------
    # Coordinator
    # ---------------------------------------------------------

    coordinator_state = "COMPLETED" if started else "IDLE"

    with st.container(border=True):
        c1, c2 = st.columns([5, 1])

        with c1:
            st.markdown("**① Coordinator**")
            st.caption(
                "Analyzes the incident and decides which specialist "
                "agents should participate."
            )

        with c2:
            if started:
                st.success(coordinator_state)
            else:
                st.caption(coordinator_state)

    st.markdown(
        "<div style='text-align:center;font-size:22px;opacity:.4'>↓</div>",
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # Specialists
    # ---------------------------------------------------------

    log_col, metric_col, pipeline_col = st.columns(3)

    specialists = [
        (
            log_col,
            "logs",
            "② Log Agent",
            "Logs & anomalies",
        ),
        (
            metric_col,
            "metrics",
            "③ Metrics Agent",
            "Latency, CPU & Kafka lag",
        ),
        (
            pipeline_col,
            "pipeline",
            "④ Pipeline Agent",
            "Deployments & dependencies",
        ),
    ]

    for column, key, name, description in specialists:

        with column:

            with st.container(border=True):

                st.markdown(f"**{name}**")
                st.caption(description)

                if not started:
                    st.caption("○ IDLE")

                elif key in routed:
                    st.success("✓ EXECUTED")

                else:
                    st.caption("○ SKIPPED")

    st.markdown(
        "<div style='text-align:center;font-size:22px;opacity:.4'>↓</div>",
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # Root Cause
    # ---------------------------------------------------------

    with st.container(border=True):
        c1, c2 = st.columns([5, 1])

        with c1:
            st.markdown("**⑤ Root Cause Agent**")
            st.caption(
                "Synthesizes specialist evidence into a single "
                "root-cause hypothesis."
            )

        with c2:
            if started:
                st.success("COMPLETED")
            else:
                st.caption("IDLE")

    st.markdown(
        "<div style='text-align:center;font-size:22px;opacity:.4'>↓</div>",
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # Critic
    # ---------------------------------------------------------

    with st.container(border=True):
        c1, c2 = st.columns([5, 1])

        with c1:
            st.markdown("**⑥ Critic Agent**")
            st.caption(
                "Validates whether the diagnosis is sufficiently "
                "supported by collected evidence."
            )

        with c2:

            if not started:
                st.caption("IDLE")

            elif accepted:
                st.success("✓ ACCEPTED")

            else:
                st.warning("↻ REVIEW")


def render_agent_trace(routed_agents, telemetry, retry_count):
    routed = set(routed_agents or [])

    latency_by_agent = {}

    for call in telemetry:
        agent = call["agent"]

        latency_by_agent.setdefault(agent, 0)
        latency_by_agent[agent] += call["latency_ms"]

    st.markdown("### Agent Execution Trace")

    agents = [
        (
            "Coordinator",
            "Routing & task decomposition",
            True,
            "coordinator",
        ),
        (
            "Log Agent",
            "Application logs & anomalies",
            "logs" in routed,
            None,
        ),
        (
            "Metrics Agent",
            "CPU, memory, latency & Kafka lag",
            "metrics" in routed,
            None,
        ),
        (
            "Pipeline Agent",
            "Deployments, restarts & dependencies",
            "pipeline" in routed,
            None,
        ),
        (
            "Root Cause Agent",
            "Evidence synthesis",
            True,
            "root_cause",
        ),
        (
            "Critic Agent",
            "Independent validation",
            True,
            "critic",
        ),
    ]

    with st.container(border=True):

        for index, (
            name,
            description,
            executed,
            telemetry_key,
        ) in enumerate(agents):

            left, right = st.columns([4, 1])

            with left:
                st.markdown(f"**{name}**")

                detail = description

                if (
                    telemetry_key
                    and telemetry_key in latency_by_agent
                ):
                    latency_seconds = (
                        latency_by_agent[telemetry_key] / 1000
                    )

                    detail += (
                        f" · {latency_seconds:.2f}s"
                    )

                st.caption(detail)

            with right:
                if executed:
                    st.success("EXECUTED")
                else:
                    st.caption("○ SKIPPED")

            if index < len(agents) - 1:
                st.divider()

        if retry_count > 0:
            st.divider()

            left, right = st.columns([4, 1])

            with left:
                st.markdown("**Replan Loop**")
                st.caption(
                    "Critic requested another root-cause analysis."
                )

            with right:
                st.warning(
                    f"{retry_count} RETRY"
                )

# ============================================================
# HEADER
# ============================================================

header_left, header_right = st.columns([5, 1])

# ============================================================
# HEADER
# ============================================================

header_left, header_right = st.columns([5, 1])

with header_left:
    st.markdown("**AI OPERATIONS / MULTI-AGENT SYSTEM**")
    st.title("Incident Investigator")

    st.markdown(
        """
        Evidence-driven root cause analysis using dynamic specialist routing,  
        structured reasoning and independent critic validation.
        """
    )

with header_right:
    st.write("")
    st.write("")
    st.markdown("`● GEMINI · CONFIGURED`")

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("### Investigation Control")

    incident_id = st.selectbox(
        "Incident",
        list_incidents(),
        help="Select a synthetic production incident.",
    )

    incident = load_incident(incident_id)

    max_retries = st.slider(
        "Critic retry budget",
        min_value=0,
        max_value=2,
        value=1,
        help="Maximum number of root-cause revisions requested by the critic.",
    )

    st.divider()

    st.caption("INCIDENT DESCRIPTION")
    st.write(incident["description"])

    st.divider()

    investigate = st.button(
        "Run investigation",
        type="primary",
        use_container_width=True,
    )

    st.caption(
        "Gemini is used for routing, synthesis and critique. "
        "Specialist evidence extraction is deterministic."
    )


# ============================================================
# EMPTY STATE
# ============================================================

if not investigate and "last_result" not in st.session_state:

    left, right = st.columns([1.25, 1])

    with left:
        render_graph(
            routed_agents=[],
            accepted=None,
            started=False,
        )

    with right:
        st.markdown(
            dedent(
                """
                <div class="panel" style="min-height:310px;">
                  <div class="panel-title">How the system works</div>

                  <p>
                    <b>1. Coordinator</b><br>
                    <span style="opacity:.6">
                      Analyzes the incident and selects the specialists
                      required for investigation.
                    </span>
                  </p>

                  <p>
                    <b>2. Specialist Agents</b><br>
                    <span style="opacity:.6">
                      Tool-backed agents inspect logs, metrics,
                      deployments and pipeline state.
                    </span>
                  </p>

                  <p>
                    <b>3. Root Cause Agent</b><br>
                    <span style="opacity:.6">
                      Combines specialist evidence into an
                      evidence-backed diagnosis.
                    </span>
                  </p>

                  <p>
                    <b>4. Critic Agent</b><br>
                    <span style="opacity:.6">
                      Independently validates the diagnosis and
                      triggers replanning when necessary.
                    </span>
                  </p>
                </div>
                """
            ).strip(),
            unsafe_allow_html=True,
        )

    st.stop()


# ============================================================
# INVESTIGATION
# ============================================================

if investigate:

    init_db()

    run_id = "ui_" + uuid.uuid4().hex[:10]

    run_id_var.set(run_id)
    incident_id_var.set(incident_id)

    started = time.perf_counter()

    with st.status(
        "Running multi-agent investigation...",
        expanded=True,
    ) as status:

        st.write("**Coordinator** · determining investigation strategy")

        try:
            result = build_graph().invoke(
                {
                    "run_id": run_id,
                    "incident_id": incident_id,
                    "incident": incident["description"],
                    "retry_count": 0,
                    "max_retries": max_retries,
                }
            )

            elapsed = time.perf_counter() - started

            log_run(
                run_id,
                incident_id,
                result.get("accepted", False),
                result.get("confidence", 0),
                result.get("retry_count", 0),
                result.get("root_cause", ""),
            )

            telemetry = get_telemetry(run_id)

            st.write(
                "**Routing** · "
                + ", ".join(result.get("requested_agents", []))
            )
            st.write("**Root Cause Agent** · evidence synthesis completed")
            st.write("**Critic** · validation completed")

            if result.get("accepted"):
                status.update(
                    label="Investigation accepted by critic",
                    state="complete",
                    expanded=False,
                )
            else:
                status.update(
                    label="Investigation completed — unresolved",
                    state="error",
                    expanded=False,
                )

            st.session_state["last_result"] = {
                "result": result,
                "run_id": run_id,
                "incident_id": incident_id,
                "telemetry": telemetry,
                "elapsed": elapsed,
            }

        except Exception as exc:
            status.update(
                label="Investigation failed",
                state="error",
                expanded=True,
            )

            st.error(
                "The investigation could not be completed. "
                "Check the Gemini model/API configuration."
            )

            st.exception(exc)
            st.stop()


# ============================================================
# RESULTS
# ============================================================

payload = st.session_state["last_result"]

result = payload["result"]
run_id = payload["run_id"]
telemetry = payload["telemetry"]
elapsed = payload["elapsed"]

accepted = result.get("accepted", False)
confidence = result.get("confidence", 0)
retry_count = result.get("retry_count", 0)
routed_agents = result.get("requested_agents", [])


# ------------------------------------------------------------
# STATUS
# ------------------------------------------------------------

status_class = "status-success" if accepted else "status-warning"
status_text = "ACCEPTED" if accepted else "UNRESOLVED"

st.markdown(
    f"""
    <div style="margin:1.2rem 0 .8rem 0;">
        <span class="status-pill {status_class}">
            {'✓' if accepted else '!'} {status_text}
        </span>
        <span style="opacity:.45;font-size:.8rem;margin-left:.6rem;">
            {safe(run_id)}
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# KPI ROW
# ------------------------------------------------------------

total_tokens = sum(
    call["input_tokens"] + call["output_tokens"]
    for call in telemetry
)

llm_calls = len(telemetry)

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric("Confidence", f"{confidence:.0%}")
k2.metric("Specialists", len(routed_agents))
k3.metric("Critic retries", retry_count)
k4.metric("LLM calls", llm_calls)
k5.metric("Total runtime", f"{elapsed:.2f}s")


# ------------------------------------------------------------
# GRAPH + ROOT CAUSE
# ------------------------------------------------------------

graph_col, diagnosis_col = st.columns([1.25, 1])

with graph_col:
    render_graph(
        routed_agents=routed_agents,
        accepted=accepted,
        started=True,
    )

with diagnosis_col:
    st.markdown("### Root Cause Diagnosis")

    with st.container(border=True):
        st.write(
            result.get(
                "root_cause",
                "No root cause was produced."
            )
        )

        st.divider()

        st.markdown("**Coordinator Rationale**")
        st.caption(
            result.get(
                "routing_rationale",
                "No routing rationale was recorded."
            )
        )


# ------------------------------------------------------------
# TRACE + EVIDENCE
# ------------------------------------------------------------

trace_col, evidence_col = st.columns([1, 1.25])

with trace_col:
    render_agent_trace(
        routed_agents,
        telemetry,
        retry_count,
    )

with evidence_col:

    st.markdown("### Evidence Used")

    with st.container(border=True):

        evidence = result.get("evidence", [])

        if evidence:

            for item in evidence:
                st.markdown(
                    f"- {item}"
                )

        else:
            st.caption(
                "No evidence was recorded."
            )

# ------------------------------------------------------------
# CRITIC
# ------------------------------------------------------------

st.markdown("### Critic Assessment")

with st.container(border=True):

    critique = result.get(
        "critique",
        "No critic feedback was recorded."
    )

    if accepted:
        st.success("Diagnosis accepted")

    else:
        st.warning("Diagnosis requires review")

    st.write(critique)


# ------------------------------------------------------------
# TELEMETRY
# ------------------------------------------------------------

with st.expander("LLM telemetry & execution details"):

    if telemetry:

        rows = []

        for i, call in enumerate(telemetry, start=1):
            rows.append(
                {
                    "#": i,
                    "Agent": call["agent"],
                    "Model": call["model"],
                    "Input tokens": call["input_tokens"],
                    "Output tokens": call["output_tokens"],
                    "Latency (ms)": round(call["latency_ms"], 1),
                    "Status": "OK" if call["success"] else "ERROR",
                }
            )

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True,
        )

        t1, t2, t3 = st.columns(3)

        t1.metric(
            "Input tokens",
            sum(x["input_tokens"] for x in telemetry),
        )

        t2.metric(
            "Output tokens",
            sum(x["output_tokens"] for x in telemetry),
        )

        t3.metric(
            "Total tokens",
            total_tokens,
        )

    else:
        st.info("No LLM telemetry was recorded for this run.")


# ------------------------------------------------------------
# RAW STATE — DEBUG / ENGINEERING VIEW
# ------------------------------------------------------------

with st.expander("Engineering view · final graph state"):
    st.json(result)


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.markdown(
    f"""
    <div class="footer-note">
        Run <span class="mono">{safe(run_id)}</span>
        · Incident <span class="mono">{safe(payload['incident_id'])}</span>
        · Multi-Agent Incident Investigator
    </div>
    """,
    unsafe_allow_html=True,
)