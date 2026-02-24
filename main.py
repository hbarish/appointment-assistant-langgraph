from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List

from dotenv import load_dotenv
from logging_utils import now_iso, write_log_line, mask_text

SHOW_TRACE = os.getenv("SHOW_TRACE", "0") == "1"

try:
    from graph import build_graph  # type: ignore
except Exception:
    build_graph = None  # fallback


def make_run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"run-{ts}-{os.getpid()}"


# ----------------------------
# Staff reviewer console (HITL)
# ----------------------------
def hitl_review(draft: str) -> Dict[str, str]:
    """
    Staff safety review console: send, edit, or escalate.
    Returns {"action": "...", "final": "..."}.
    """
    print("\n--- STAFF SAFETY REVIEW (draft message) ---")
    print(draft)
    print("-------------------------------------------\n")

    while True:
        ans = input("Staff safety review: [s]end / [e]dit / e[x]calate: ").strip().lower()

        if ans in {"s", "send", "a", "approve"}:
            return {"action": "send", "final": draft}

        if ans in {"e", "edit"}:
            print("\nPaste your edited response. End with a blank line:\n")
            lines: List[str] = []
            while True:
                line = input()
                if line.strip() == "":
                    break
                lines.append(line)
            edited = "\n".join(lines).strip()
            if not edited:
                print("Edit was empty — please try again.")
                continue
            return {"action": "edit", "final": edited}

        if ans in {"x", "escalate", "r", "reject"}:
            escalation_text = (
                "I’m not able to complete this request through the automated assistant. "
                "Please contact the clinic directly so a staff member can help."
            )
            return {"action": "escalate", "final": escalation_text}

        print("Please enter s, e, or x.")


# ----------------------------
# State + CLI driver
# ----------------------------
@dataclass
class RunConfig:
    max_turns: int = 3


def init_state(user_message: str, run_id: str, cfg: RunConfig) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "started_at": now_iso(),
        "user_message": user_message,
        "history": [{"role": "user", "content": user_message}],
        "turn_count": 0,
        "max_turns": cfg.max_turns,
        "needs_accommodation": None,  # None/True/False
        "failed_verification_count": 0,
        "pending_action": None,   # dict with action details that require confirmation
        "confirmation_required": False,

        "intent": "UNKNOWN",
        "risk_flag": False,
        "risk_reason": None,

        "entities": {
            "appointment_id": None,
            "full_name": None,
            "dob": None,
            "new_date": None,
            "new_time": None,
            "modality": None,
            "body_part": None,
            "location": None,
        },

        "missing_fields": [],
        "tool_result": None,

        "draft_response": None,
        "final_response": None,

        "terminal_status": None,
        "path_taken": [],
        "route_label": None,

        # Set by main after HITL/auto-send
        "review_action": None,
    }


def _decision_summary(state: Dict[str, Any]) -> str:
    status = state.get("terminal_status") or "—"
    route = state.get("route_label") or "—"
    intent = state.get("intent") or "—"
    return f"Decision: status={status}, route={route}, intent={intent}"


def _masked_entities_summary(state: Dict[str, Any]) -> str:
    ent = state.get("entities") or {}
    apt = (ent.get("appointment_id") or "").strip()
    dob = (ent.get("dob") or "").strip()
    new_date = (ent.get("new_date") or "").strip()
    new_time = (ent.get("new_time") or "").strip()

    # Mask appointment ID using your existing mask_text (keeps it consistent with your log masking)
    apt_masked = mask_text(apt) if apt else "—"

    # Never print DOB; just indicate presence
    dob_presence = "provided" if dob else "—"

    # Date/time are not inherently PHI in this demo, but keep them light
    date_out = new_date if new_date else "—"
    time_out = new_time if new_time else "—"

    return f"Entities: apt_id={apt_masked}, dob={dob_presence}, new_date={date_out}, new_time={time_out}"


def print_required_outputs(state: Dict[str, Any]) -> None:
    final = state.get("final_response") or ""
    status = state.get("terminal_status")
    divider = "=" * 56

    if not SHOW_TRACE:
        # Patient-facing output (clean mode)
        print(f"\n{divider}")
        print(final)
        print(f"{divider}\n")
        if status == "NEED_INFO":
            print("Please reply with the requested information.")
        return

    # Trace mode (for grading/debug)
    run_id = state.get("run_id")
    route = state.get("route_label")
    path = state.get("path_taken", [])
    print("\n================= RUN RESULT =================")
    print(f"Run ID: {run_id}")
    print(f"Terminal Status: {status}")
    print(f"Route: {route}")
    print(f"Path: {' -> '.join(path) if path else '(none)'}")
    print("\nFinal Response:\n")
    print(final)
    print("=============================================\n")

    if status == "NEED_INFO":
        print("(Reply in the next prompt with the requested information.)\n")
    elif status == "NEED_CONFIRMATION":
        print("(Reply YES to confirm, or NO to cancel.)\n")

def safe_stub_graph(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Temporary stub so uv run works immediately.
    We'll replace this by real LangGraph in graph.py next.
    """
    state["path_taken"] = state.get("path_taken", []) + ["stub_graph"]
    state["terminal_status"] = "NEED_INFO"
    state["route_label"] = "STUB_NEED_INFO"
    state["draft_response"] = (
        "I can help with rescheduling, cancelling, or preparation instructions.\n"
        "Which one do you want?"
    )
    return state

def _finalize_message(state: Dict[str, Any], draft: str, run_id: str) -> None:
    """
    Patient-facing by default.
    HITL (staff reviewer) only when the system is asking for confirmation to execute an appointment change.
    """
    status = state.get("terminal_status")

    if status == "NEED_CONFIRMATION":
        # Staff review required only here
        review = hitl_review(draft)
        state["review_action"] = review["action"]
        state["final_response"] = review["final"]

        write_log_line(run_id, {
            "event": "hitl_complete",
            "turn": state.get("turn_count"),
            "review_action": state["review_action"],
            "terminal_status": status,
            "route_label": state.get("route_label"),
        })
    else:
        # Auto-send in all other cases (NEED_INFO, READY, ESCALATE, ERROR)
        state["review_action"] = "auto_send"
        state["final_response"] = draft

        write_log_line(run_id, {
            "event": "auto_send",
            "turn": state.get("turn_count"),
            "terminal_status": status,
            "route_label": state.get("route_label"),
        })

    # keep history consistent
    state["history"].append({"role": "system", "content": state["final_response"]})

def main() -> int:
    load_dotenv()

    cfg = RunConfig(max_turns=8)
    run_id = make_run_id()

    print("City Imaging Clinic — Appointment Assistant (type 'q' to quit)\n")
    print("How can I help today? (reschedule, cancel, preparation, arrival/check-in)\n")
    user_message = input("> ").strip()

    if not user_message or user_message.lower() == "q":
        print("Goodbye.")
        return 0

    state = init_state(user_message=user_message, run_id=run_id, cfg=cfg)

    write_log_line(run_id, {
        "event": "run_start",
        "turn": state["turn_count"],
        "user_message": mask_text(user_message),
    })

    graph = None
    if build_graph is not None:
        graph = build_graph()

    while True:
        write_log_line(run_id, {"event": "invoke_graph", "turn": state["turn_count"]})

        if graph is None:
            state = safe_stub_graph(state)
        else:
            state = graph.invoke(state)  # type: ignore

        draft = state.get("draft_response") or "Internal error: no draft response produced."
        write_log_line(run_id, {
            "event": "draft_ready",
            "turn": state["turn_count"],
            "terminal_status": state.get("terminal_status"),
            "route_label": state.get("route_label"),
        })

        # Apply HITL only when it makes sense
        _finalize_message(state, draft, run_id)

        # Print required outputs 
        # THIS execution step
        print_required_outputs(state)

        # Terminal decisions
        status = state.get("terminal_status")
        if status in {"READY", "ESCALATE", "ERROR"}:
            write_log_line(run_id, {"event": "run_end", "terminal_status": status})
            return 0

        if status == "NEED_INFO":
            # Bounded multi-turn
            if state["turn_count"] >= state["max_turns"] - 1:
                state["turn_count"] += 1
                state["terminal_status"] = "ESCALATE"
                state["route_label"] = "MAX_TURNS_ESCALATION"
                state["draft_response"] = (
                    "I’m not able to confirm the details needed to proceed safely. "
                    "Please contact the clinic directly for assistance."
                )

                write_log_line(run_id, {
                    "event": "max_turns_reached",
                    "turn": state["turn_count"],
                    "terminal_status": state["terminal_status"],
                })

                # Finalize + print one last time
                draft2 = state.get("draft_response") or ""
                _finalize_message(state, draft2, run_id)
                print_required_outputs(state)
                write_log_line(run_id, {"event": "run_end", "terminal_status": state["terminal_status"]})
                return 0

            followup = input("Your answer: ").strip()
            if not followup or followup.lower() == "q":
                state["terminal_status"] = "ESCALATE"
                state["route_label"] = "USER_EXIT_ESCALATION"
                state["draft_response"] = (
                    "No problem. If you still need help, please contact the clinic directly."
                )
                write_log_line(run_id, {
                    "event": "user_exit",
                    "turn": state["turn_count"],
                    "terminal_status": state["terminal_status"],
                })

                draft2 = state.get("draft_response") or ""
                _finalize_message(state, draft2, run_id)
                print_required_outputs(state)
                write_log_line(run_id, {"event": "run_end", "terminal_status": state["terminal_status"]})
                return 0

            state["turn_count"] += 1
            state["user_message"] = followup
            state["history"].append({"role": "user", "content": followup})

            write_log_line(run_id, {
                "event": "user_followup",
                "turn": state["turn_count"],
                "user_message": mask_text(followup),
            })

            continue

        if status == "NEED_CONFIRMATION":
            # Ask the patient to confirm (YES/NO) after staff has approved the message
            followup = input("Your answer (YES/NO): ").strip()
            if not followup or followup.lower() == "q":
                state["terminal_status"] = "ESCALATE"
                state["route_label"] = "USER_EXIT_CONFIRMATION"
                state["draft_response"] = (
                    "No problem. Please contact the clinic directly if you still need help."
                )

                draft2 = state.get("draft_response") or ""
                _finalize_message(state, draft2, run_id)
                print_required_outputs(state)
                write_log_line(run_id, {"event": "run_end", "terminal_status": state["terminal_status"]})
                return 0

            state["turn_count"] += 1
            state["user_message"] = followup
            state["history"].append({"role": "user", "content": followup})

            write_log_line(run_id, {
                "event": "user_confirmation",
                "turn": state["turn_count"],
                "user_message": mask_text(followup),
            })

            continue

        # Any other status is invalid → ERROR
        state["terminal_status"] = "ERROR"
        state["route_label"] = "INVALID_STATUS"
        state["draft_response"] = (
            "Something went wrong while processing your request. "
            "Please contact the clinic for help."
        )
        write_log_line(run_id, {"event": "invalid_status", "status": str(status)})

        draft2 = state.get("draft_response") or ""
        _finalize_message(state, draft2, run_id)
        print_required_outputs(state)
        write_log_line(run_id, {"event": "run_end", "terminal_status": state["terminal_status"]})
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
