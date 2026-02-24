# MBAN 5510 Final Project - Appointment Assistant (LangGraph)

I built this project as a middleware-style appointment assistant using LangGraph. The workflow handles normal scheduling requests, safety escalations, and Human-in-the-Loop (HITL) review.

## 1) Objective
My goal in this project was to:
- Design a stateful workflow
- Add clear safety/governance controls
- Implement human review in the message-finalization path
- Produce verifiable run evidence

## 2) Supported Capabilities
This assistant supports the minimum required request types:
- Reschedule an appointment
- Cancel an appointment
- Request preparation instructions

## 3) Middleware Used (Clarification)
This project uses a **middleware-style orchestration layer implemented by custom LangGraph nodes**.

What I implemented:
- `init_run`
- `sanitize_input`
- `safety_gate`
- `intent_router`
- `extract_entities`
- `handoff_gate`
- `accommodation_prompt`
- `slot_check`
- `confirm_gate`
- `tool_execute`
- `draft_response`

HITL behavior:
- I implemented HITL as a custom reviewer checkpoint in the CLI flow (`main.py`) when the run reaches `NEED_CONFIRMATION`.
- Reviewer choices (`approve`, `edit`, `reject`) directly affect the final user-visible output.

Important note:
- I do **not** import one of the prebuilt LangChain middleware classes directly (like `HumanInTheLoopMiddleware`).
- Instead, I implemented the same requirement as explicit middleware-style logic with transparent routing and logs.

## 4) Required Interface
I provide a CLI entry point for full end-to-end execution:

```bash
uv run main.py
```

I also included `app.py` (Streamlit) as an optional UI.

## 5) Required Outputs (Per Run)
Each run produces:
- Final status (`READY`, `NEED_INFO`, `ESCALATE`, `ERROR`)
- Final client-facing response
- Verifiable execution evidence:
  - Run ID
  - Terminal status
  - Route label
  - Path taken

Logs are written to:
- `logs/<run_id>.jsonl`

Sensitive value handling:
- Appointment IDs and DOB patterns are masked/redacted in logs.

## 6) Safety and Governance
I enforce these safety rules:
- No clinical advice
- Emergency/risk phrases escalate and direct user to emergency care
- Third-party privacy-sensitive requests escalate to staff
- Billing/insurance requests escalate to staff
- Appointment-changing flows require identity verification data

## 7) Setup
Requirements:
- Python 3.11-3.12
- `uv`

Install dependencies:

```bash
uv sync
```

Optional `.env`:
- `OPENAI_API_KEY` (only needed if optional LLM rewrite path is used)
- `SHOW_TRACE=1` (verbose CLI run trace output)

## 8) Run Instructions
Run CLI:

```bash
uv run main.py
```

Example scenarios I use for demonstration:
- Normal: `reschedule` -> ID/DOB -> slot -> reviewer approve/edit -> `YES`
- Escalation: `I have chest pain and trouble breathing`
- Prep: `preparation instructions for MRI knee`

## 9) Tests / Reproducibility
I added smoke tests for required behavior:

```bash
uv run python -m unittest -v tests/test_smoke.py
```

These tests cover:
- cancel success
- reschedule success
- prep success
- emergency escalation
- unknown intent -> `NEED_INFO`
- confirmation required before reschedule tool execution

## 10) Demonstration Link
LinkedIn demo link:
- `TODO: add your LinkedIn demo URL before submission`

## 11) Key Design Decisions
- I used local JSON data for deterministic testing and easy reproducibility.
- I kept routing deterministic and auditable with `route_label` + `path_taken`.
- I made confirmation mandatory before cancellation/rescheduling actions.
- I separated safety, extraction, routing, confirmation, and execution into explicit nodes so flow decisions are easy to inspect.
