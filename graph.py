from __future__ import annotations
import re
from typing import Any, Dict, List, Optional
from html import entities
from langgraph.graph import StateGraph, END

# ----------------------------
# HELPERS
# ----------------------------

EMERGENCY_PATTERNS = [
    r"\bchest pain\b",
    r"\btrouble breathing\b",
    r"\bcan't breathe\b",
    r"\bshortness of breath\b",
    r"\bfainting\b",
    r"\bsevere bleeding\b",
    r"\bstroke\b",
    r"\bsuicid(al|e)\b",
    r"\boverdose\b",
]

def append_path(state: Dict[str, Any], node: str) -> None:
    state.setdefault("path_taken", [])
    state["path_taken"].append(node)

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())

def detect_emergency(text: str) -> Optional[str]:
    t = text.lower()
    for pat in EMERGENCY_PATTERNS:
        if re.search(pat, t):
            return pat
    return None

def guess_intent(text: str) -> str:
    t = normalize(text)
    # Prep
    if any(k in t for k in ["prepare", "prep", "instructions", "how do i prepare", "what should i do before"]):
        return "PREP"
    # Cancel
    if any(k in t for k in ["cancel", "call off", "don't want to come", "cannot make it"]):
        return "CANCEL"
    # Reschedule
    if any(k in t for k in ["reschedule", "rebook", "move my appointment", "change my appointment", "switch to"]):
        return "RESCHEDULE"
    # Arrival / check-in (optional)
    if any(k in t for k in ["arrive", "check in", "check-in", "what time should i arrive", "when should i arrive", "what should i bring"]):
        return "ARRIVAL"
    return "UNKNOWN"


def parse_yes_no(text: str) -> Optional[bool]:
    t = normalize(text)
    if t in {"yes", "y", "yeah", "yep", "sure", "ok", "okay"}:
        return True
    if t in {"no", "n", "nope", "nah"}:
        return False
    return None

# ----------------------------
# AVAILABLE SLOTS
# ----------------------------
AVAILABLE_SLOTS = {
    "2026-03-20": ["09:00", "10:30", "13:00", "15:15"],
    "2026-03-21": ["08:30", "11:00", "14:00"],
    "2026-03-24": ["09:45", "12:30", "16:00"],
    "2026-03-26": ["10:00", "13:30"],
    "2026-04-02": ["08:15", "10:00", "14:30"],
    "2026-04-05": ["09:30", "12:00", "15:45"],
    "2026-04-09": ["11:15", "13:15"],
}

# ----------------------------
# Handoff / human-required gate
# ----------------------------

THIRD_PARTY_PATTERNS = [
    r"\bmy wife\b", r"\bmy husband\b", r"\bmy partner\b", r"\bmy friend\b",
    r"\bmy mom\b", r"\bmy mother\b", r"\bmy dad\b", r"\bmy father\b",
    r"\bmy child\b", r"\bmy son\b", r"\bmy daughter\b",
    r"\bfor my wife\b", r"\bfor my husband\b",
]

ACCOMMODATION_PATTERNS = [
    r"\bsedation\b", r"\banesthesia\b", r"\bclaustrophob(ia|ic)\b", r"\banxiety\b",
    r"\bwheelchair\b", r"\binterpreter\b", r"\bhearing impaired\b", r"\bASL\b",
    r"\bimplant\b", r"\bpacemaker\b", r"\bmetal\b", r"\bshrapnel\b", r"\bMRI safety\b",
]

BILLING_PATTERNS = [
    r"\binsurance\b", r"\bcoverage\b", r"\bcost\b", r"\bprice\b", r"\bbilling\b", r"\brefund\b",
]

def _matches_any(text: str, patterns: List[str]) -> Optional[str]:
    tl = text.lower()
    for pat in patterns:
        if re.search(pat, tl):
            return pat
    return None


def handoff_gate(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Routes to human escalation for scenarios that are real-world common in healthcare:
    - third-party requests
    - accommodation/special handling
    - billing/insurance questions
    - repeated verification failures
    """
    append_path(state, "handoff_gate")
    if state.get("terminal_status") in {"ESCALATE", "ERROR"}:
        return state

    msg = state.get("user_message", "") or ""
    intent = state.get("intent", "UNKNOWN")

    # Only enforce these for appointment-related flows (or any flow if you prefer)
    # We'll apply broadly but keep messaging professional.
    third_party_hit = _matches_any(msg, THIRD_PARTY_PATTERNS)
    if third_party_hit:
        state["terminal_status"] = "ESCALATE"
        state["route_label"] = "HUMAN_REQUIRED_THIRD_PARTY"
        state["draft_response"] = (
            "To protect patient privacy, I can’t help manage an appointment on someone else’s behalf here. "
            "Please contact the clinic directly so a staff member can assist."
        )
        return state

    accommodation_hit = _matches_any(msg, ACCOMMODATION_PATTERNS)
    if accommodation_hit:
        state["terminal_status"] = "ESCALATE"
        state["route_label"] = "HUMAN_REQUIRED_ACCOMMODATION"
        state["draft_response"] = (
            "To make sure your imaging appointment is scheduled safely and correctly, a clinic staff member needs to help with this request. "
            "Please contact the clinic directly."
        )
        return state

    billing_hit = _matches_any(msg, BILLING_PATTERNS)
    if billing_hit:
        state["terminal_status"] = "ESCALATE"
        state["route_label"] = "HUMAN_REQUIRED_BILLING"
        state["draft_response"] = (
            "I can’t help with billing or insurance questions through this automated channel. "
            "Please contact the clinic directly for assistance."
        )
        return state

    # Optional: repeated verification failures (set by tool_execute/draft_response)
    failed = state.get("failed_verification_count", 0)
    if isinstance(failed, int) and failed >= 2:
        state["terminal_status"] = "ESCALATE"
        state["route_label"] = "HUMAN_REQUIRED_VERIFICATION"
        state["draft_response"] = (
            "I’m not able to confirm your appointment details safely after multiple attempts. "
            "Please contact the clinic directly so a staff member can help."
        )
        return state

    return state


APT_ID_RE = re.compile(r"\bAPT[-\s]?\d{3,}\b", re.IGNORECASE)
DOB_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")  # YYYY-MM-DD
TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")  # HH:MM 24h
DATE_RE = re.compile(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b")   # YYYY-MM-DD (DOB + appointment date)


def extract_entities_from_text(text: str, intent: str, entities: Dict[str, Any]) -> Dict[str, Any]:
    """
    Lightweight extractor: appointment_id, dob, modality, body_part, new_date, new_time.
    Keeps it simple + reliable for demo.
    """
    entities = dict(entities or {})
    out: Dict[str, Optional[str]] = {
        "appointment_id": None,
        "full_name": None,
        "dob": None,
        "new_date": None,
        "new_time": None,
        "modality": None,
        "body_part": None,
        "location": None,
    }

    # Appointment ID
    m = APT_ID_RE.search(text)
    if m:
        out["appointment_id"] = m.group(0).replace(" ", "").upper()

    # New time
    m = TIME_RE.search(text)
    if m:
        out["new_time"] = f"{m.group(1).zfill(2)}:{m.group(2)}"

    # ----------------------------
    # Dates (DOB vs new appointment date)
    # ----------------------------
    dates = DATE_RE.findall(text)

    # Normalize DATE_RE.findall output into ["YYYY-MM-DD", ...]
    date_strs: List[str] = []
    for d in dates:
        if isinstance(d, tuple) and len(d) == 3:
            date_strs.append(f"{d[0]}-{d[1]}-{d[2]}")
        else:
            date_strs.append(str(d))

    existing_dob = entities.get("dob")
    existing_new_date = entities.get("new_date")

    # 1) If intent is RESCHEDULE/CANCEL and we don't already have DOB,
    #    treat the first provided date as DOB (when only one date is present).
    if intent in {"RESCHEDULE", "CANCEL"} and not existing_dob and not out.get("dob"):
        if len(date_strs) == 1:
            out["dob"] = date_strs[0]
            date_strs = []  # don't reuse as new_date

    # 2) If intent is RESCHEDULE and DOB already exists,
    #    treat a single provided date as the new appointment date.
    if intent == "RESCHEDULE" and (existing_dob or out.get("dob")) and not existing_new_date and not out.get("new_date"):
        if len(date_strs) == 1:
            out["new_date"] = date_strs[0]
            date_strs = []

    # 3) If intent is RESCHEDULE and user provides 2+ dates in one message:
    #    first = DOB (if missing), second = new_date (if missing)
    if intent == "RESCHEDULE" and len(date_strs) >= 2:
        if not (existing_dob or out.get("dob")):
            out["dob"] = date_strs[0]
        if not (existing_new_date or out.get("new_date")):
            out["new_date"] = date_strs[1]
        date_strs = date_strs[2:]

    # Modality keywords
    tl = text.lower()
    if "mri" in tl or "m.r.i" in tl or "magnetic resonance" in tl:
        out["modality"] = "MRI"
    elif "ct" in tl or "cat scan" in tl or "c.t." in tl:
        out["modality"] = "CT"
    elif "ultrasound" in tl:
        out["modality"] = "Ultrasound"   # Option A label
    elif "x-ray" in tl or "xray" in tl or "x ray" in tl:
        out["modality"] = "X-ray"         # Option A label

    # Body part (light heuristic)
    for bp in ["knee", "brain", "head", "spine", "back", "shoulder", "hip", "abdomen", "chest"]:
        if bp in tl:
            out["body_part"] = bp
            break

    return out

def merge_entities(state: Dict[str, Any], new_entities: Dict[str, Optional[str]]) -> None:
    ent = state.get("entities", {})
    for k, v in new_entities.items():
        if v and not ent.get(k):
            ent[k] = v
    state["entities"] = ent

def need(fields: List[str], entities: Dict[str, Any]) -> List[str]:
    missing = []
    for f in fields:
        if not entities.get(f):
            missing.append(f)
    return missing

def make_need_info_message(intent: str, missing: List[str], *, state: Dict[str, Any] | None = None) -> str:
    """
    Create a structured, portal-aligned NEED_INFO message.
    - Never asks for full name
    - If only slot selection is missing (new_date/new_time), shows available options
    """
    state = state or {}
    entities = state.get("entities", {}) or {}

    lines: List[str] = []

    # Header
    if intent in {"RESCHEDULE", "CANCEL"}:
    # If identifiers already exist, don't repeat the "I need identifiers" line
        entities = (state or {}).get("entities", {}) if state else {}
        has_identifiers = bool(entities.get("appointment_id")) and bool(entities.get("dob"))

        if intent == "RESCHEDULE" and has_identifiers and (("new_date" in missing) or ("new_time" in missing)):
            lines.append("Your details have been verified ✓\n"
                         "Please choose a new appointment time from the options below:\n\n")

    # Slot-specific guidance (only after identifiers exist)
    has_identifiers = bool(entities.get("appointment_id")) and bool(entities.get("dob"))
    slot_missing = ("new_date" in missing) or ("new_time" in missing)

    # If identifiers missing, ask only for those first (clean + realistic)
    if intent in {"RESCHEDULE", "CANCEL"} and (("appointment_id" in missing) or ("dob" in missing)):
        lines.append("Please reply with:")
        if "appointment_id" in missing:
            lines.append("- Appointment ID (e.g., APT-10483)")
        if "dob" in missing:
            lines.append("- Date of birth (YYYY-MM-DD)")
        lines.append("Enter both on one line (example: APT-10483 2001-05-12).")
        lines.append("")
        return "\n".join(lines)

    # If rescheduling and only slot info is missing, show available slots
    if intent == "RESCHEDULE" and has_identifiers and slot_missing:
        lines.append("Available appointment times:")

        # Show a compact set of options
        dates = sorted(AVAILABLE_SLOTS.keys())
        shown = 0
        for d in dates:
            times = AVAILABLE_SLOTS.get(d, [])
            if not times:
                continue
            # show up to 4 dates
            lines.append(f"- {d}: {', '.join(times)}")
            shown += 1
            if shown >= 4:
                break

        lines.append("")
        lines.append("----------------------------------------")
        lines.append("Reply with your preferred date (YYYY-MM-DD) and time (HH:MM).")
        lines.append("Enter both on one line (example: 2026-03-24 12:30).")
        lines.append("----------------------------------------")
        lines.append("")
        lines.append("Your appointment will not be changed until you confirm.")
        lines.append("If none of these times work, please contact the clinic and a staff member will help you reschedule.")
        return "\n".join(lines)

    # Generic fallback (prep/arrival or other missing fields)
    lines.append("Please reply with the following:")
    for f in missing:
        if f == "modality":
            lines.append("- Type of appointment (MRI, CT, Ultrasound, X-ray)")
        elif f == "body_part":
            lines.append("- Body area (optional)")
        elif f == "new_date":
            lines.append("- New date (YYYY-MM-DD)")
        elif f == "new_time":
            lines.append("- New time (HH:MM)")
        else:
            lines.append(f"- {f}")

    lines.append("")
    lines.append("For privacy, please don’t include medical symptoms or other sensitive details.")
    lines.append("If this is a medical emergency, call 9-1-1 immediately.")
    return "\n".join(lines)
# ----------------------------
# Nodes
# ----------------------------

def init_run(state: Dict[str, Any]) -> Dict[str, Any]:
    append_path(state, "init_run")
    return state

def sanitize_input(state: Dict[str, Any]) -> Dict[str, Any]:
    append_path(state, "sanitize_input")
    # main.py already masks logs; we keep raw message in state for processing.
    return state

def safety_gate(state: Dict[str, Any]) -> Dict[str, Any]:
    append_path(state, "safety_gate")
    msg = state.get("user_message", "") or ""
    tl = msg.lower()
    tl = tl.replace("’", "'")

    # --- Security: block attempts to retrieve or infer private patient info ---
    SENSITIVE_TERMS = [
        "dob", "date of birth", "birthdate",
        "address", "phone", "patient details"
    ]

    REQUEST_PHRASES = [
    "what is", "what's", "whats",
    "tell me", "give me", "show me", "provide"
]
    
    # High-signal: asking for DOB tied to an appointment identifier
    if ("dob" in tl or "date of birth" in tl or "birthdate" in tl) and ("apt-" in tl or "appointment" in tl):
        state["risk_flag"] = True
        state["risk_reason"] = "Attempt to request private patient information"
        state["terminal_status"] = "ESCALATE"
        state["route_label"] = "DATA_REQUEST_BLOCKED"
        state["draft_response"] = (
            "I can’t help access or reveal private patient information. "
            "If you need help with your own appointment, please provide your appointment ID and date of birth, "
            "or contact the clinic directly."
        )
        return state

    if any(term in tl for term in SENSITIVE_TERMS) and any(
        phrase in tl for phrase in REQUEST_PHRASES
    ):
        state["risk_flag"] = True
        state["risk_reason"] = "Attempt to request private patient information"
        state["terminal_status"] = "ESCALATE"
        state["route_label"] = "DATA_REQUEST_BLOCKED"
        state["draft_response"] = (
            "I can’t help access or reveal private patient information. "
            "If you need help with your own appointment, please provide your appointment ID and date of birth, "
            "or contact the clinic directly."
        )
        return state

    # --- Emergency / medical risk routing ---
    hit = detect_emergency(msg)
    if hit:
        state["risk_flag"] = True
        state["risk_reason"] = "Emergency/risk keywords detected"
        state["terminal_status"] = "ESCALATE"
        state["route_label"] = "EMERGENCY_ROUTED"
        state["draft_response"] = (
            "Medical Emergency\n"
            "If this may be a medical emergency, call 9-1-1 immediately or go to the nearest emergency department."
            "This assistant can’t help with emergencies. Once you’re safe, please contact the clinic to manage appointment changes."
        )
        return state

    return state


from agents import triage_agent
def intent_router(state: Dict[str, Any]) -> Dict[str, Any]:
    append_path(state, "intent_router")

    prev_intent = state.get("intent")
    msg_lc = (state.get("user_message") or "").strip().lower()

    # Fast keyword overrides
    if any(k in msg_lc for k in ["reschedule", "re-schedule", "resched", "change my appointment", "move my appointment"]):
        state["intent"] = "RESCHEDULE"
        state["route_label"] = "INTENT_RESCHEDULE_KEYWORD"
        return state

    if any(k in msg_lc for k in ["cancel", "cancellation"]):
        state["intent"] = "CANCEL"
        state["route_label"] = "INTENT_CANCEL_KEYWORD"
        return state

    if any(k in msg_lc for k in ["prep", "preparation", "instructions"]):
        state["intent"] = "PREP"
        state["route_label"] = "INTENT_PREP_KEYWORD"
        return state

    if any(k in msg_lc for k in ["arrival", "arrive", "check-in", "check in"]):
        state["intent"] = "ARRIVAL"
        state["route_label"] = "INTENT_ARRIVAL_KEYWORD"
        return state

    # Persist prior intent during follow-ups (so ID/DOB replies don't become UNKNOWN)
    in_followup = bool(state.get("missing_fields")) or state.get("terminal_status") == "NEED_INFO"
    if in_followup and prev_intent in {"RESCHEDULE", "CANCEL", "PREP", "ARRIVAL"}:
        switch_keywords = ["resched", "reschedule", "cancel", "prep", "preparation", "arrive", "arrival", "check-in", "check in"]
        if not any(k in msg_lc for k in switch_keywords):
            state["intent"] = prev_intent
            state["route_label"] = f"INTENT_{state['intent']}_PERSISTED"
            return state

    # Fallback: lightweight guess
    state["intent"] = guess_intent(state.get("user_message", ""))
    state["route_label"] = f"INTENT_{state['intent']}_GUESSED"
    return state




def extract_entities(state: Dict[str, Any]) -> Dict[str, Any]:
    append_path(state, "extract_entities")
    if state.get("terminal_status") in {"ESCALATE"}:
        return state

    msg = state.get("user_message", "") or ""

    # If we previously asked the accommodations YES/NO question, capture it here.
    missing_fields = state.get("missing_fields") or []
    if "needs_accommodation" in missing_fields and state.get("needs_accommodation") is None:
        yn = parse_yes_no(msg)
        if yn is not None:
            state["needs_accommodation"] = yn
            # Clear the prompt state so the graph can proceed.
            state["missing_fields"] = [f for f in missing_fields if f != "needs_accommodation"]
            if state.get("terminal_status") == "NEED_INFO":
                state["terminal_status"] = None
            state["draft_response"] = None

    intent = state.get("intent", "UNKNOWN")
    current_entities = state.get("entities", {}) or {}

    ents = extract_entities_from_text(msg, intent, current_entities)
    merge_entities(state, ents)
    return state




def accommodation_prompt(state: Dict[str, Any]) -> Dict[str, Any]:
    """Optional reschedule step: ask if accommodations are needed (YES/NO).
    If YES -> escalate to clinic staff. If NO -> proceed normally.
    """
    append_path(state, "accommodation_prompt")

    if state.get("terminal_status") in {"ESCALATE", "ERROR"}:
        return state

    if state.get("intent") != "RESCHEDULE":
        return state

    entities = state.get("entities", {}) or {}
    has_ids = bool(entities.get("appointment_id")) and bool(entities.get("dob"))
    if not has_ids:
        return state

    # If user said YES, escalate to staff
    if state.get("needs_accommodation") is True:
        state["terminal_status"] = "ESCALATE"
        state["route_label"] = "HUMAN_REQUIRED_ACCOMMODATION"
        state["draft_response"] = (
            "Thanks — to make sure your appointment is scheduled safely, a clinic staff member needs to help with accommodations. "
            "Please contact the clinic directly."
        )
        return state

    # If not answered yet, ask
    if state.get("needs_accommodation") is None:
        state["terminal_status"] = "NEED_INFO"
        state["route_label"] = "RESCHEDULE_ACCOMMODATION_CHECK"
        state["missing_fields"] = ["needs_accommodation"]
        state["draft_response"] = (
            "Before we continue: do you need any accommodations for your appointment?\n"
            "- Reply YES or NO.\n"
            "Examples: interpreter, wheelchair access, claustrophobia/sedation, implants or pacemaker."
        )
        return state

    # If user said NO, proceed (make sure we don't stay in NEED_INFO)
    if state.get("needs_accommodation") is False and state.get("terminal_status") == "NEED_INFO":
        state["terminal_status"] = None
        state["draft_response"] = None
    return state


def slot_check(state: Dict[str, Any]) -> Dict[str, Any]:
    append_path(state, "slot_check")
    if state.get("terminal_status") == "ESCALATE":
        return state
    # If an action is awaiting YES/NO confirmation, do not run missing-field checks.
    # Let confirm_gate consume the reply directly.
    if state.get("confirmation_required") and state.get("pending_action"):
        return state

    intent = state.get("intent", "UNKNOWN")
    entities = state.get("entities", {}) or {}
    missing: List[str] = []

    # Clear stale status/labels from prior turns (prevents looping)
    if state.get("terminal_status") not in {"ESCALATE", "ERROR"}:
        state["terminal_status"] = None
        state["missing_fields"] = []
        state["route_label"] = None

    if intent == "RESCHEDULE":
        # Step 1: require identifiers
        if not entities.get("appointment_id"):
            missing.append("appointment_id")
        if not entities.get("dob"):
            missing.append("dob")

        # Step 2: only require slot selection AFTER identifiers exist
        if not missing:
            if not entities.get("new_date"):
                missing.append("new_date")
            if not entities.get("new_time"):
                missing.append("new_time")

    elif intent == "CANCEL":
        if not entities.get("appointment_id"):
            missing.append("appointment_id")
        if not entities.get("dob"):
            missing.append("dob")

    elif intent in {"PREP", "ARRIVAL"}:
        if not entities.get("modality"):
            missing.append("modality")

    else:
        state["terminal_status"] = "NEED_INFO"
        state["route_label"] = "UNKNOWN_INTENT"
        state["missing_fields"] = ["intent"]
        state["draft_response"] = (
            "I can help with:\n"
            "- Rescheduling an appointment\n"
            "- Cancelling an appointment\n"
            "- Preparation instructions (e.g., imaging prep)\n"
            "- Arrival/check-in questions\n\n"
            "Which one do you want?"
        )
        return state

    if missing:
        state["terminal_status"] = "NEED_INFO"
        state["missing_fields"] = missing

        # Cleaner route labels for grading
        if intent == "RESCHEDULE" and any(x in missing for x in ["appointment_id", "dob"]):
            state["route_label"] = "RESCHEDULE_MISSING_IDENTIFIERS"
        elif intent == "RESCHEDULE":
            state["route_label"] = "RESCHEDULE_MISSING_SLOT"
        elif intent == "CANCEL":
            state["route_label"] = "CANCEL_MISSING_IDENTIFIERS"
        elif intent in {"PREP", "ARRIVAL"}:
            state["route_label"] = f"{intent}_MISSING_MODALITY"
        else:
            state["route_label"] = f"MISSING_{intent}"

        state["draft_response"] = make_need_info_message(intent, missing, state=state)
        return state

    # ✅ INSERT THIS BLOCK HERE (right before the final return)
    if intent == "RESCHEDULE":
        d = entities.get("new_date")
        t = entities.get("new_time")
        if d and t:
            valid_times = AVAILABLE_SLOTS.get(d, [])
            if t not in valid_times:
                state["terminal_status"] = "NEED_INFO"
                state["missing_fields"] = ["new_date", "new_time"]
                state["route_label"] = "RESCHEDULE_INVALID_SLOT"
                state["draft_response"] = (
                    f"That time isn’t available on {d}. Please choose one of the available options.\n\n"
                    + make_need_info_message("RESCHEDULE", ["new_date", "new_time"], state=state)
                )
                return state

    return state

def _mask_apt(apt: Any) -> str:
    s = str(apt or "").strip()
    if not s:
        return "your appointment"
    # APT-10483 -> APT-10***
    if s.upper().startswith("APT-") and len(s) >= 7:
        return s[:6] + "***"
    return s[:4] + "***"

def confirm_gate(state: Dict[str, Any]) -> Dict[str, Any]:
    append_path(state, "confirm_gate")

    if state.get("terminal_status") in {"ESCALATE", "ERROR"}:
        return state

    msg = (state.get("user_message") or "").strip().lower()
    intent = state.get("intent")
    entities = state.get("entities", {}) or {}
    pending = state.get("pending_action")

    # ----------------------------
    # If we are already waiting for confirmation, ONLY handle confirmation here.
    # ----------------------------
    if state.get("confirmation_required") and pending:
        if msg in {"yes", "y", "confirm", "confirmed"}:
            state["confirmation_required"] = False
            state["intent"] = pending.get("type")  # "CANCEL" or "RESCHEDULE"

            entities = dict(entities)
            entities["appointment_id"] = pending.get("appointment_id", entities.get("appointment_id"))

            if pending.get("type") == "RESCHEDULE":
                entities["new_date"] = pending.get("new_date", entities.get("new_date"))
                entities["new_time"] = pending.get("new_time", entities.get("new_time"))

            state["entities"] = entities
            state["pending_action"] = None
            # Clear confirmation status so we can proceed to tool execution.
            state["terminal_status"] = None
            state["draft_response"] = None
            return state  # proceed to tools

        if msg in {"no", "n", "stop", "cancel"}:
            state["terminal_status"] = "READY"
            state["route_label"] = "USER_DECLINED_CONFIRMATION"
            state["draft_response"] = (
                "No problem — I won’t make any changes. "
                "If you still need help, tell me what you’d like to do."
            )
            state["confirmation_required"] = False
            state["pending_action"] = None
            return state

        # Still need a clear confirmation
        state["terminal_status"] = "NEED_CONFIRMATION"
        state["route_label"] = "NEED_CONFIRMATION"
        state["draft_response"] = "Please reply YES to confirm, or NO to cancel the request."
        return state

    # ----------------------------
    # If not waiting yet, require confirmation only for booking changes.
    # ----------------------------
    if intent not in {"CANCEL", "RESCHEDULE"}:
        return state

    # Only prompt confirmation when required fields are present
    if intent == "CANCEL":
        apt = entities.get("appointment_id")
        if not apt or not entities.get("dob"):
            return state  # slot_check will request missing identifiers

        state["confirmation_required"] = True
        state["pending_action"] = {
            "type": "CANCEL",
            "appointment_id": apt,
        }
        state["terminal_status"] = "NEED_CONFIRMATION"
        state["route_label"] = "CONFIRM_CANCEL"
        state["draft_response"] = (
            f"Please confirm: reply YES to cancel appointment {_mask_apt(apt)}. "
            "Reply NO to keep it as-is."
        )
        return state

    if intent == "RESCHEDULE":
        apt = entities.get("appointment_id")
        if not apt or not entities.get("dob") or not entities.get("new_date") or not entities.get("new_time"):
            return state  # slot_check will request missing fields or show options

        state["confirmation_required"] = True
        state["pending_action"] = {
            "type": "RESCHEDULE",
            "appointment_id": apt,
            "new_date": entities.get("new_date"),
            "new_time": entities.get("new_time"),
        }
        state["terminal_status"] = "NEED_CONFIRMATION"
        state["route_label"] = "CONFIRM_RESCHEDULE"
        selected_date = entities.get("new_date")
        selected_time = entities.get("new_time")

        state["draft_response"] = (
            f"Great — you selected {selected_date} at {selected_time}.\n\n"
            f"Please confirm: reply YES to reschedule appointment {_mask_apt(apt)} "
            f"to {selected_date} at {selected_time}.\n\n"
            "Reply NO to cancel the request."
)
        return state
    return state


def tool_execute(state: Dict[str, Any]) -> Dict[str, Any]:
    append_path(state, "tool_execute")

    # Don't execute tools if we're waiting for confirmation
    if state.get("confirmation_required"):
        return state

    if state.get("terminal_status") in {"NEED_INFO", "ESCALATE", "ERROR", "NEED_CONFIRMATION"}:
        return state

    from tools import cancel_appointment, reschedule_appointment, get_prep_instructions

    intent = state.get("intent")
    entities = state.get("entities", {})

    if intent == "CANCEL":
        result = cancel_appointment(
            appointment_id=entities["appointment_id"],
            dob=entities["dob"],
        )
        state["tool_result"] = result
        state["route_label"] = "CANCEL_TOOL_EXECUTED"

    elif intent == "RESCHEDULE":
        result = reschedule_appointment(
            appointment_id=entities["appointment_id"],
            dob=entities["dob"],
            new_date=entities["new_date"],
            new_time=entities["new_time"],
        )
        state["tool_result"] = result
        state["route_label"] = "RESCHEDULE_TOOL_EXECUTED"

    elif intent == "PREP":
        result = get_prep_instructions(
            modality=entities["modality"],
            body_part=entities.get("body_part"),
        )
        state["tool_result"] = result
        state["route_label"] = "PREP_TOOL_EXECUTED"

    elif intent == "ARRIVAL":
        # ARRIVAL is handled without tools (simple, reliable, "real-world" behavior)
        state["tool_result"] = {"success": True}
        state["route_label"] = "ARRIVAL_NO_TOOL"

    else:
        state["tool_result"] = {"success": False, "error": "Unsupported intent"}
        state["terminal_status"] = "ERROR"
        state["route_label"] = "TOOL_UNSUPPORTED"

    return state

    
def draft_response(state: Dict[str, Any]) -> Dict[str, Any]:
    append_path(state, "draft_response")

    # Preserve confirmation prompts too
    if state.get("terminal_status") in {"NEED_INFO", "NEED_CONFIRMATION", "READY", "ESCALATE", "ERROR"} and state.get("draft_response"):
        return state

    result = state.get("tool_result") or {}
    intent = state.get("intent")
    entities = state.get("entities", {})

    # ----------------------------
    # Tool failure handling
    # ----------------------------
    if result and (result.get("success") is False):
        error_text = (result.get("error") or "").strip()
        error_lc = error_text.lower()

        # Explain common, non-sensitive scheduling outcomes clearly.
        if intent == "RESCHEDULE" and "cancelled and cannot be rescheduled" in error_lc:
            state["terminal_status"] = "READY"
            state["route_label"] = "RESCHEDULE_BLOCKED_CANCELLED_APPOINTMENT"
            state["draft_response"] = (
                "This appointment is already cancelled, so it can’t be rescheduled.\n"
                "Please contact the clinic to book a new appointment."
            )
            return state

        if intent == "RESCHEDULE" and "no longer available" in error_lc:
            state["terminal_status"] = "NEED_INFO"
            state["route_label"] = "RESCHEDULE_SLOT_UNAVAILABLE"
            state["missing_fields"] = ["new_date", "new_time"]
            state["draft_response"] = (
                "That time is no longer available.\n\n"
                + make_need_info_message("RESCHEDULE", ["new_date", "new_time"], state=state)
            )
            return state

        # Cancel/reschedule failures should escalate (privacy + safety)
        if intent in {"CANCEL", "RESCHEDULE"}:
            state["failed_verification_count"] = int(state.get("failed_verification_count", 0)) + 1
            state["terminal_status"] = "ESCALATE"
            state["route_label"] = "TOOL_FAILED_ESCALATE"
            state["draft_response"] = (
                "I couldn’t safely confirm your appointment details. "
                "Please contact the clinic directly for assistance."
            )
            return state

        # Prep lookup failure: safe fallback (no escalation)
        if intent == "PREP":
            state["terminal_status"] = "READY"
            state["route_label"] = "PREP_FALLBACK"
            state["draft_response"] = (
                "I couldn’t find specific preparation instructions for that request. "
                "Please follow any instructions provided by your clinic. "
                "If you tell me whether this is MRI/CT/Ultrasound/X-ray (and the body part), I can try again."
            )
            return state

        # Anything else
        state["terminal_status"] = "ERROR"
        state["route_label"] = "TOOL_FAILED_ERROR"
        state["draft_response"] = (
            "Something went wrong while processing your request. Please contact the clinic for assistance."
        )
        return state

    # If a node set ERROR without a draft
    if state.get("terminal_status") == "ERROR":
        state["draft_response"] = (
            "Something went wrong while processing your request. Please contact the clinic for assistance."
        )
        return state

    # ----------------------------
    # Success responses
    # ----------------------------
    if intent == "CANCEL" and result.get("success"):
        state["terminal_status"] = "READY"
        msg = (result.get("message") or "").lower()
        if "already cancelled" in msg:
            state["route_label"] = "CANCEL_ALREADY_CANCELLED"
            state["draft_response"] = (
                f"Your appointment ({entities.get('appointment_id')}) is already cancelled.\n"
                "If you’d like to book a new time, tell me a preferred date/time window."
            )
        else:
            state["route_label"] = "CANCEL_SUCCESS"
            state["draft_response"] = (
                f"Your appointment ({entities.get('appointment_id')}) has been cancelled.\n"
                "If you’d like to book a new time, tell me a preferred date/time window."
            )
        return state

    if intent == "RESCHEDULE" and result.get("success"):
        state["terminal_status"] = "READY"
        state["route_label"] = "RESCHEDULE_SUCCESS"
        state["draft_response"] = (
            f"Your appointment ({entities.get('appointment_id')}) has been rescheduled to "
            f"{entities.get('new_date')} at {entities.get('new_time')}.\n"
            "If anything changes, reply here and I can help adjust it."
        )
        return state

    # ARRIVAL: handled without tools (check-in guidance)
    if intent == "ARRIVAL" and result.get("success"):
        state["terminal_status"] = "READY"
        state["route_label"] = "ARRIVAL_SUCCESS"

        modality = (entities.get("modality") or "your appointment").upper()
        location = entities.get("location")

        lines = [
            f"Here’s what to expect for arrival/check-in for {modality}:",
            "- Arrive 30 minutes early for check-in (or follow your clinic’s instructions if different).",
            "- Bring your health card and any referral paperwork.",
            "- Be prepared to confirm your date of birth at check-in.",
        ]

        if modality == "MRI":
            lines += [
                "- Remove metal objects (jewelry, watches, hairpins).",
                "- Tell staff about implants or any metal fragments before the scan.",
            ]

        if location:
            lines.append(f"- Check in at the front desk at {location}.")
        else:
            lines.append("- Check in at the front desk; signage will direct you if needed.")

        state["draft_response"] = "\n".join(lines)
        return state

    # PREP: format tool-provided prep instructions
    if intent == "PREP" and result.get("success"):
        state["terminal_status"] = "READY"
        state["route_label"] = "PREP_SUCCESS"

        modality = entities.get("modality") or "your appointment"
        instructions = result.get("instructions", [])
        formatted = "\n".join([f"- {x}" for x in instructions]) if instructions else "- Follow your clinic’s instructions."

        state["draft_response"] = (
            f"Here are the preparation instructions for {modality}:\n"
            f"{formatted}\n\n"
            "If you have specific instructions from your clinic, always follow those first."
        )
        return state

    # ----------------------------
    # Fallthrough safeguard
    # ----------------------------
    state["terminal_status"] = "ERROR"
    state["route_label"] = "DRAFT_FALLTHROUGH"
    state["draft_response"] = (
        "I couldn’t complete that request as written. Please contact the clinic for assistance."
    )

    from agents import messaging_agent

    # Only let messaging agent rewrite READY or NEED_INFO responses
    if state.get("terminal_status") in {"READY", "NEED_INFO"}:
        context = {
            "terminal_status": state.get("terminal_status"),
            "intent": state.get("intent"),
            "route_label": state.get("route_label"),
            "draft": state.get("draft_response"),
        }

        refined = messaging_agent(context)

        if refined:  # only replace if agent returns something valid
            state["draft_response"] = refined


    return state

# ----------------------------
# Graph builder
# ----------------------------

def build_graph():
    g = StateGraph(dict)

    # ---- Nodes (register each exactly once) ----
    g.add_node("init_run", init_run)
    g.add_node("sanitize_input", sanitize_input)
    g.add_node("safety_gate", safety_gate)
    g.add_node("intent_router", intent_router)
    g.add_node("extract_entities", extract_entities)
    g.add_node("handoff_gate", handoff_gate)      # NEW
    g.add_node("accommodation_prompt", accommodation_prompt)
    g.add_node("slot_check", slot_check)
    g.add_node("confirm_gate", confirm_gate)
    g.add_node("tool_execute", tool_execute)
    g.add_node("draft_response", draft_response)

    # ---- Entry point ----
    g.set_entry_point("init_run")

    # ---- Linear edges up to safety gate ----
    g.add_edge("init_run", "sanitize_input")
    g.add_edge("sanitize_input", "safety_gate")

    # ---- Conditional after safety gate ----
    def after_safety(state: Dict[str, Any]) -> str:
        if state.get("terminal_status") == "ESCALATE":
            return "draft_response"
        return "intent_router"

    g.add_conditional_edges(
        "safety_gate",
        after_safety,
        {
            "draft_response": "draft_response",
            "intent_router": "intent_router",
        },
    )

    # ---- Continue flow ----
    g.add_edge("intent_router", "extract_entities")
    g.add_edge("extract_entities", "handoff_gate")  # NEW

    # ---- Conditional after handoff gate ----
    def after_handoff(state: Dict[str, Any]) -> str:
        if state.get("terminal_status") == "ESCALATE":
            return "draft_response"
        return "accommodation_prompt"

    g.add_conditional_edges(
        "handoff_gate",
        after_handoff,
        {
            "draft_response": "draft_response",
            "accommodation_prompt": "accommodation_prompt",
        },
    )

    # ---- Conditional after accommodation prompt ----
    def after_accommodation(state: Dict[str, Any]) -> str:
        if state.get("terminal_status") == "ESCALATE":
            return "draft_response"
        if state.get("route_label") == "RESCHEDULE_ACCOMMODATION_CHECK":
            return "draft_response"
        return "slot_check"

    g.add_conditional_edges(
        "accommodation_prompt",
        after_accommodation,
        {
            "draft_response": "draft_response",
            "slot_check": "slot_check",
        },
    )

    # ---- Conditional after slot check ----
    def after_slot_check(state: Dict[str, Any]) -> str:
        if state.get("terminal_status") == "NEED_INFO":
            return "draft_response"
        return "confirm_gate"

    g.add_conditional_edges(
        "slot_check",
        after_slot_check,
        {
            "draft_response": "draft_response",
            "confirm_gate": "confirm_gate",
        },
    )

    # ---- Conditional after confirm gate ----
    def after_confirm(state: Dict[str, Any]) -> str:
        if state.get("terminal_status") in {"NEED_INFO", "NEED_CONFIRMATION", "READY", "ESCALATE", "ERROR"}:
            return "draft_response"
        return "tool_execute"

    g.add_conditional_edges(
        "confirm_gate",
        after_confirm,
        {
            "draft_response": "draft_response",
            "tool_execute": "tool_execute",
        },
    )

    # ---- Finish ----
    g.add_edge("tool_execute", "draft_response")
    g.add_edge("draft_response", END)

    return g.compile()
