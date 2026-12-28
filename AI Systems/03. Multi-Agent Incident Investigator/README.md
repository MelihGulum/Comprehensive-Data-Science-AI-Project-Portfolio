# Multi-Agent Incident Investigator

A multi-agent AI system that investigates synthetic data engineering incidents and produces evidence-backed root cause diagnoses.

The project simulates production-style failures such as increasing Kafka consumer lag, CPU saturation, downstream API degradation, and consumer crashes.

Instead of giving all information to a single LLM, specialized agents investigate different evidence sources and collaborate on the final diagnosis.

## Application Screenshots

The Streamlit dashboard provides an interface for launching investigations and reviewing evidence-backed root cause diagnoses.

### Main Dashboard

![Main Dashboard](docs/screenshots/main_page.png)

### Investigation Output

![Investigation Output](docs/screenshots/output.png)

## Architecture

```text
                         Incident
                            │
                            ▼
                     ┌─────────────┐
                     │ Coordinator │
                     └──────┬──────┘
                            │
                     Dynamic Routing
                            │
             ┌──────────────┼──────────────┐
             ▼              ▼              ▼
        Log Agent      Metrics Agent   Pipeline Agent
             │              │              │
             └──────────────┼──────────────┘
                            ▼
                    ┌──────────────┐
                    │  Root Cause  │
                    │    Agent     │
                    └──────┬───────┘
                           ▼
                    ┌──────────────┐
                    │ Critic Agent │
                    └──────┬───────┘
                           │
                    ┌──────┴──────┐
                    ▼             ▼
                  ACCEPT        REJECT
                    │             │
                  Report        Replan
                                  │
                                  └──► Root Cause