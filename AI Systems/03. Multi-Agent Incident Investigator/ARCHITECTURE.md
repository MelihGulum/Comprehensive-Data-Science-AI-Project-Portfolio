# Architecture

```text
                         ┌─────────────────┐
Incident ───────────────▶│ Gemini          │
                         │ Coordinator     │
                         └────────┬────────┘
                                  │ dynamic routing
                   ┌──────────────┼──────────────┐
                   ▼              ▼              ▼
               Log Tool      Metrics Tool   Pipeline Tool
                   └──────────────┼──────────────┘
                                  ▼
                         ┌─────────────────┐
                         │ Root Cause      │
                         │ Agent (Gemini)  │
                         └────────┬────────┘
                                  ▼
                         ┌─────────────────┐
                         │ Critic (Gemini) │
                         └──────┬─────┬────┘
                              reject accept
                                │     │
                                ▼     ▼
                             Replan  Report
                                │
                                └──▶ Root Cause
```

## Design choices

- **Specialists are tool-backed:** deterministic inspection of logs, metrics and pipeline state.
- **Gemini is used where reasoning matters:** routing, synthesis and critique.
- **Shared LangGraph state:** passes findings and decisions between nodes.
- **Bounded feedback:** critic retry count prevents unbounded loops.
- **SQLite observability:** LLM calls record model, tokens, latency and errors.
- **Fair baseline:** the single-agent baseline receives the same raw incident inputs.
