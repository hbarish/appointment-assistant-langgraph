# ===================== City Imaging Clinic — Patient Portal (Streamlit) =====================
# Patient-facing portal UI (clean + deterministic)
# - Reschedule / Cancel: uses LangGraph backend (invoke)
# - Prep / Arrival: deterministic content (no invoke, no duplication)
# - Confirmation: patient-facing YES/NO
# - Sidebar: run evidence for grading (optional)

from __future__ import annotations

import html
import json
import os
import re
import textwrap
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from graph import build_graph
from main import RunConfig, init_state

# -------------------- Page config --------------------
st.set_page_config(
    page_title="City Imaging Clinic — Patient Portal",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- Theme constants --------------------
CLINIC_BLUE = "#1d4ed8"
SLATE_50 = "#f8fafc"
SLATE_100 = "#f1f5f9"
SLATE_500 = "#64748b"
SLATE_600 = "#475569"
SLATE_900 = "#0f172a"
DANGER = "#b91c1c"
SUCCESS = "#16a34a"

# -------------------- Availability (demo) --------------------
AVAILABLE_SLOTS: Dict[str, List[str]] = {
    "2026-03-20": ["09:00", "10:30", "13:00", "15:15"],
    "2026-03-21": ["08:30", "11:00", "14:00"],
    "2026-03-24": ["09:45", "12:30", "16:00"],
    "2026-03-26": ["10:00", "13:30"],
    "2026-04-02": ["08:15", "10:00", "14:30"],
    "2026-04-05": ["09:30", "12:00", "15:45"],
    "2026-04-09": ["11:15", "13:15"],
}

# -------------------- Paths --------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PREP_PATH = DATA_DIR / "prep_instructions.json"
LOGO_PATHS = [
    DATA_DIR / "logo.png",
    DATA_DIR / "logo.jpg",
    DATA_DIR / "logo.jpeg",
    DATA_DIR / "logo.webp",
]

# -------------------- Regex validation --------------------
_APT_PAT = re.compile(r"^APT-\d{3,}$", re.IGNORECASE)  # allow 3+ digits
_DOB_PAT = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# -------------------- Session helpers --------------------
def make_run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"ui-run-{ts}-{os.getpid()}"


def ensure_session() -> None:
    st.session_state.setdefault("run_id", make_run_id())
    st.session_state.setdefault("state", None)
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("pending_confirmation", False)
    st.session_state.setdefault("confirmation_text", "")
    st.session_state.setdefault("pending_request", None)
    st.session_state.setdefault("last_receipt", None)
    st.session_state.setdefault("flash_success", None)


def reset_session() -> None:
    st.session_state.run_id = make_run_id()
    st.session_state.state = None
    st.session_state.last_result = None
    st.session_state.pending_confirmation = False
    st.session_state.confirmation_text = ""
    st.session_state.pending_request = None
    st.session_state.last_receipt = None
    st.session_state.flash_success = None


# -------------------- Masking + safe rendering --------------------
def mask_appointment_id(apt_id: str) -> str:
    apt_id = (apt_id or "").strip().upper()
    if not apt_id:
        return "—"
    m = re.match(r"^(APT-)(\d{2})(\d+)$", apt_id)
    if not m:
        return apt_id[:4] + "*" * max(0, len(apt_id) - 4)
    return f"{m.group(1)}{m.group(2)}" + ("*" * len(m.group(3)))


def safe_render_text(text: str) -> None:
    """
    Never show raw HTML tags from a model in the UI.
    If the model returns HTML, escape it so it displays as text safely.
    """
    if not text:
        return
    looks_html = "<" in text and ">" in text and ("</" in text or "<div" in text or "<p" in text)
    st.markdown(html.escape(text) if looks_html else text)


def looks_like_emergency(text: str) -> bool:
    t = (text or "").lower()
    triggers = [
        "chest pain",
        "trouble breathing",
        "shortness of breath",
        "stroke",
        "fainting",
        "overdose",
        "severe bleeding",
    ]
    return any(x in t for x in triggers)


# -------------------- Prep JSON loader --------------------
@dataclass
class PrepContent:
    # modality -> {"standard":[...], "body_parts": {part: [...]} }
    data: Dict[str, Dict[str, Any]]


def _normalize_modality_key(k: str) -> str:
    up = (k or "").strip().upper()
    if up == "ULTRASOUND":
        return "Ultrasound"
    if up in {"XRAY", "X-RAY", "X RAY"}:
        return "X-ray"
    if up == "MRI":
        return "MRI"
    if up == "CT":
        return "CT"
    return k.title()


def load_prep_json(path: Path) -> PrepContent:
    if not path.exists():
        return PrepContent(
            data={
                "MRI": {"standard": ["Preparation instructions are currently unavailable."], "body_parts": {}},
                "CT": {"standard": ["Preparation instructions are currently unavailable."], "body_parts": {}},
                "Ultrasound": {"standard": ["Preparation instructions are currently unavailable."], "body_parts": {}},
                "X-ray": {"standard": ["Preparation instructions are currently unavailable."], "body_parts": {}},
            }
        )

    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}

    for modality_raw, payload in raw.items():
        modality = _normalize_modality_key(modality_raw)
        payload = payload or {}

        if "standard" in payload or "body_parts" in payload:
            out[modality] = {
                "standard": payload.get("standard", []) or [],
                "body_parts": payload.get("body_parts", {}) or {},
            }
        else:
            # legacy schema
            standard = payload.get("default", []) or []
            body_parts = {k: v for k, v in payload.items() if k != "default"}
            out[modality] = {"standard": standard, "body_parts": body_parts}

    for m in ["MRI", "CT", "Ultrasound", "X-ray"]:
        out.setdefault(m, {"standard": [], "body_parts": {}})
        out[m].setdefault("standard", [])
        out[m].setdefault("body_parts", {})

    return PrepContent(data=out)


PREP = load_prep_json(PREP_PATH)

# -------------------- Styling --------------------
def css() -> None:
    st.markdown(
        f"""
        <style>
          .stApp {{ background: {SLATE_50}; }}
          section.main > div {{
            padding-top: 2.25rem !important;
            padding-bottom: 2.0rem !important;
            }}

          .block-container {{
            max-width: 1100px;
            padding-top: 1.75rem !important;
            padding-bottom: 2.5rem !important;
            }}


          html, body, [class*="css"] {{
            font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI",
                         Roboto, Helvetica, Arial, "Apple Color Emoji","Segoe UI Emoji";
            color: {SLATE_900};
          }}
          .card {{
            border: 1px solid rgba(2,6,23,0.10);
            border-radius: 16px;
            background: #fff;
            padding: 1.1rem 1.1rem;
            box-shadow: 0 8px 22px rgba(2,6,23,0.05);
            margin-bottom: 1.0rem;
          }}
          .muted {{ color: {SLATE_500}; }}
          .small {{ font-size: 0.92rem; }}

          .muted.small {{
            margin-top: 0.2rem;
            margin-bottom: 1rem;
          }}

          div[data-baseweb="tab-list"] button {{
            font-weight: 800 !important;
            font-size: 0.98rem !important;
            color: {SLATE_600} !important;
            border-radius: 999px !important;
            padding: 0.55rem 0.9rem !important;
          }}

          button[kind="primary"] {{
            background: {CLINIC_BLUE} !important;
            border-color: {CLINIC_BLUE} !important;
            color: white !important;
            font-weight: 850 !important;
            border-radius: 12px !important;
            height: 46px !important;
          }}
          /* Streamlit form submit buttons sometimes use different wrappers/selectors */
          div[data-testid="stFormSubmitButton"] button {{
            background: {CLINIC_BLUE} !important;
            border-color: {CLINIC_BLUE} !important;
            color: white !important;
            font-weight: 850 !important;
            border-radius: 12px !important;
            height: 46px !important;
          }}
          div[data-testid="stFormSubmitButton"] button:hover {{
            background: {CLINIC_BLUE} !important;
            border-color: {CLINIC_BLUE} !important;
            color: white !important;
          }}
          button:not([kind="primary"]) {{
            border-radius: 12px !important;
            height: 42px !important;
            font-weight: 750 !important;
          }}
          .stAlert {{ border-radius: 14px !important; }}
          h1, h2, h3 {{ font-weight: 900 !important; letter-spacing: -0.2px; }}
          .success-banner {{
            border: 2px solid #16a34a;
            background: #ecfdf3;
            color: #166534;
            border-radius: 12px;
            padding: 0.8rem 0.95rem;
            font-weight: 800;
            margin: 0.5rem 0 0.85rem 0;
          }}
          .pill {{
            display: inline-block;
            padding: 0.25rem 0.55rem;
            border-radius: 999px;
            background: {SLATE_100};
            border: 1px solid rgba(2,6,23,0.10);
            color: {SLATE_600};
            font-size: 0.85rem;
            font-weight: 800;
          }}

          div[data-baseweb="select"] > div {{
            border: 1.5px solid #d1d5db !important;
            border-radius: 10px !important;
            transition: all 0.2s ease;
          }}

          div[data-baseweb="select"] > div:focus-within {{
            border-color: #1d4ed8 !important;
            box-shadow: 0 0 0 2px rgba(29, 78, 216, 0.12);
         }}

        </style>
        """,
        unsafe_allow_html=True,
    )


def emergency_banner() -> None:
    st.markdown(
        f"""
        <div class="card" style="border-left: 6px solid {DANGER};">
          <div style="font-weight:900; color:{DANGER}; margin-bottom:0.35rem;">Emergency</div>
          <div style="line-height:1.4;">
            If you are experiencing severe symptoms (e.g., chest pain or trouble breathing),
            call <strong>9-1-1</strong> immediately.
          </div>
          <div class="muted small" style="margin-top:0.35rem;">
            This portal does not provide medical advice.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def header() -> None:
    logo_path = next((p for p in LOGO_PATHS if p.exists()), None)
    cols = st.columns([0.12, 0.88]) if logo_path else st.columns([1.0])

    if logo_path:
        with cols[0]:
            st.image(str(logo_path), use_container_width=True)
        with cols[1]:
            header_html = textwrap.dedent(
                """
                <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:10px;">
                  <div>
                    <div style="font-size:2.0rem; font-weight:900; letter-spacing:-0.6px;">
                      City Imaging Clinic
                    </div>
                    <div class="muted" style="font-size:0.95rem;">
                      Secure patient self-service portal
                    </div>
                  </div>
                  <div class="pill">🔒 Secure session</div>
                </div>
                <hr style="margin: 0.9rem 0 1.25rem 0;"/>
                """
            ).strip()
            st.markdown(header_html, unsafe_allow_html=True)
    else:
        header_html = textwrap.dedent(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:flex-start;">
              <div style="display:flex; gap:14px; align-items:center;">
                <div style="
                  width:56px; height:56px; border-radius:14px;
                  background:{CLINIC_BLUE}; color:white;
                  display:flex; align-items:center; justify-content:center;
                  font-weight:900; font-size:1.15rem;
                  box-shadow: 0 10px 18px rgba(29,78,216,0.22);
                ">CL</div>
                <div>
                  <div style="font-size:2.0rem; font-weight:900; letter-spacing:-0.6px;">City Imaging Clinic</div>
                  <div class="muted" style="font-size:0.95rem;">Secure patient self-service portal</div>
                </div>
              </div>
              <div class="pill">🔒 Secure session</div>
            </div>
            <hr style="margin: 0.9rem 0 1.25rem 0;"/>
            """
        ).strip()
        st.markdown(header_html, unsafe_allow_html=True)


def card(title: str, subtitle: Optional[str] = None) -> None:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f"### {title}")
    if subtitle:
        st.markdown(f"<div class='muted small'>{subtitle}</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# -------------------- Backend wiring --------------------
cfg = RunConfig(max_turns=8)
graph = build_graph()


def invoke(user_message: str) -> Dict[str, Any]:
    """
    Calls your LangGraph flow and updates session state.
    Patient-facing: no staff reviewer step here.
    Persists conversation state across Streamlit reruns so YES/NO confirmations work.
    """
    # Emergency shortcut (no graph)
    if looks_like_emergency(user_message):
        result = {
            "terminal_status": "ESCALATE",
            "route_label": "EMERGENCY",
            "path_taken": ["safety_guard"],
            "draft_response": (
                "Medical Emergency\n"
                "If this may be a medical emergency, call 9-1-1 immediately or go to the nearest emergency department."
                "This assistant can’t help with emergencies. Once you’re safe, please contact the clinic to manage appointment changes."
            ),
        }
        # Save + flags
        result["final_response"] = result.get("draft_response", "")
        st.session_state.last_result = result
        st.session_state.pending_confirmation = False
        st.session_state.confirmation_text = ""
        return result

    # ---- Ensure we have a persistent conversation state ----
    if st.session_state.state is None:
        st.session_state.state = init_state(
            user_message=user_message,
            run_id=st.session_state.run_id,
            cfg=cfg,
        )
    else:
        s = st.session_state.state
        s["turn_count"] = int(s.get("turn_count", 0)) + 1
        s["user_message"] = user_message

        hist = s.get("history", [])
        hist.append({"role": "user", "content": user_message})
        s["history"] = hist

        st.session_state.state = s

    # ---- Invoke the graph using the persisted state ----
    updated_state = graph.invoke(st.session_state.state)

    # IMPORTANT: keep the updated_state as the persisted conversation state
    st.session_state.state = updated_state

    # Draft/final text for UI
    final_text = updated_state.get("draft_response", "") or ""
    updated_state["final_response"] = final_text

    # Save last result for rendering
    st.session_state.last_result = updated_state

    # Confirmation UI flags
    if updated_state.get("terminal_status") == "NEED_CONFIRMATION":
        st.session_state.pending_confirmation = True
        st.session_state.confirmation_text = final_text
    else:
        st.session_state.pending_confirmation = False
        st.session_state.confirmation_text = ""

    # Deterministic success handling (works for form submits and YES/NO confirmations)
    if updated_state.get("terminal_status") == "READY":
        route = updated_state.get("route_label")
        ent = updated_state.get("entities") or {}

        if route == "RESCHEDULE_SUCCESS":
            st.session_state.flash_success = "Appointment rescheduled successfully."
            set_receipt(
                status="RESCHEDULED",
                appointment_id=ent.get("appointment_id", ""),
                when_date=ent.get("new_date"),
                when_time=ent.get("new_time"),
            )
        elif route == "CANCEL_SUCCESS":
            st.session_state.flash_success = "Appointment cancelled successfully."
            set_receipt(
                status="CANCELLED",
                appointment_id=ent.get("appointment_id", ""),
            )
        elif route == "CANCEL_ALREADY_CANCELLED":
            st.session_state.flash_success = "Appointment is already cancelled."
            set_receipt(
                status="CANCELLED",
                appointment_id=ent.get("appointment_id", ""),
            )

    return updated_state


# -------------------- Confirmation receipt --------------------
def make_confirmation_number() -> str:
    return "CONF-" + datetime.now().strftime("%H%M%S")


def set_receipt(
    *,
    status: str,
    appointment_id: str,
    when_date: Optional[str] = None,
    when_time: Optional[str] = None,
) -> None:
    st.session_state.last_receipt = {
        "status": status,
        "confirmation_number": make_confirmation_number(),
        "appointment_id_masked": mask_appointment_id(appointment_id),
        "date": when_date,
        "time": when_time,
        "clinic": "City Imaging Clinic",
    }


def render_receipt(receipt: Dict[str, Any]) -> None:
    status = receipt.get("status", "")
    title = "Appointment rescheduled" if status == "RESCHEDULED" else "Appointment cancelled"
    pill_color = SUCCESS

    st.markdown(
        f"""
        <div class="card" style="border-left: 6px solid {pill_color};">
          <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:12px;">
            <div>
              <div style="font-size:1.25rem; font-weight:900; margin-bottom:0.2rem;">
                ✅ {title}
              </div>
              <div class="muted small">Please review the details below.</div>
            </div>
            <div class="pill">{receipt.get("confirmation_number","")}</div>
          </div>

          <hr style="margin: 0.85rem 0;" />

          <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 0.6rem 1.2rem;">
            <div><span class="muted small">Clinic</span><div style="font-weight:900;">{receipt.get("clinic","")}</div></div>
            <div><span class="muted small">Appointment ID</span><div style="font-weight:900;">{receipt.get("appointment_id_masked","")}</div></div>
            <div><span class="muted small">Date / time</span><div style="font-weight:900;">{(receipt.get("date") or "—")} {(receipt.get("time") or "")}</div></div>
          </div>

          <hr style="margin: 0.85rem 0;" />

          <div style="font-weight:900; margin-bottom:0.35rem;">Next steps</div>
          <ul style="margin: 0.2rem 0 0 1.1rem; line-height:1.45;">
            <li>Bring your health card and referral paperwork.</li>
            <li>Arrive early for check-in (see the Arrival / Check-in tab).</li>
            <li>Review preparation instructions if needed.</li>
          </ul>

          <div class="muted small" style="margin-top:0.7rem;">
            This portal uses simulated appointment data for course purposes.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===================== Render page =====================
ensure_session()
css()
header()

with st.container():
    st.error(
        "If you are experiencing severe symptoms (e.g., chest pain or trouble breathing), "
        "call 9-1-1 immediately."
    )

# One-time success toast after rerun (shown near top so it is always visible)
if st.session_state.flash_success:
    st.markdown(
        f"<div class='success-banner'>✅ {st.session_state.flash_success}</div>",
        unsafe_allow_html=True,
    )
    st.session_state.flash_success = None

# -------------------- Sidebar --------------------
with st.sidebar:
    st.markdown("### Session")
    st.markdown(f"<span class='pill'>Run ID: {st.session_state.run_id}</span>", unsafe_allow_html=True)
    st.markdown("<div class='muted small'>If this is a medical emergency, call 9-1-1.</div>", unsafe_allow_html=True)

    with st.expander("Run evidence", expanded=False):
        r = st.session_state.last_result or {}
        st.markdown(f"- **Terminal status:** `{r.get('terminal_status','—')}`")
        st.markdown(f"- **Route label:** `{r.get('route_label','—')}`")
        path = r.get("node_path") or r.get("path_taken") or []
        path_str = " → ".join(str(x) for x in path) if isinstance(path, list) and path else "—"
        st.markdown(f"- **Path taken:** `{path_str}`")

    if st.button("Reset session", use_container_width=True):
        reset_session()
        st.rerun()


# -------------------- Tabs --------------------
tabs = st.tabs(["Reschedule", "Cancel", "Preparation", "Arrival / Check-in"])

# -------------------- Reschedule --------------------
with tabs[0]:
    with st.container(border=True):
        st.markdown("### Reschedule your appointment")
        st.markdown(
            "<div class='muted small'>"
            "Enter your appointment details and select a new available time below."
            "</div>",
            unsafe_allow_html=True,
        )

        with st.form("reschedule_form", clear_on_submit=False):
            c1, c2 = st.columns(2)
            with c1:
                apt_id = st.text_input("Appointment ID", placeholder="APT-10483")
            with c2:
                dob = st.text_input("Date of birth (YYYY-MM-DD)", placeholder="2001-05-12")

            st.markdown("#### Choose a new date and time")

            selected_date_str = st.selectbox(
                "New date",
                sorted(AVAILABLE_SLOTS.keys()),
                key="rs_new_date",
            )

            times = AVAILABLE_SLOTS[selected_date_str]

            if not times:
                st.info("No available times on this date. Please choose another date.")
                selected_time = None
            else:
                selected_time = st.selectbox(
                    "New time",
                    times,
                    key="rs_new_time",
                )

            confirm = st.checkbox("I confirm that I would like to change this appointment.", value=False)

            apt_ok = bool(_APT_PAT.match((apt_id or "").strip()))
            dob_ok = bool(_DOB_PAT.match((dob or "").strip()))
            ready = apt_ok and dob_ok and bool(times) and bool(selected_time) and confirm

            submitted = st.form_submit_button(
                "Submit request",
                type="primary",
                use_container_width=True,
            )

            st.markdown(
                "<div class='muted small' style='margin-top:0.6rem;'>"
                "If you require special accommodations (e.g., interpreter, mobility assistance, sedation), "
                "please contact the clinic directly.\n"
                "</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                "<div class='muted small'>"
                "Your appointment will not be changed until you receive confirmation."
                "</div>",
                unsafe_allow_html=True,
            )

            if submitted and not ready:
                st.warning("Please complete all required fields before continuing.")

            if submitted and ready:
                st.session_state.last_receipt = None
                # Store pending request for receipt after confirmation
                st.session_state.pending_request = {
                    "type": "RESCHEDULE",
                    "appointment_id": apt_id.strip(),
                    "new_date": selected_date_str,
                    "new_time": selected_time,
                }

                msg = f"{apt_id.strip()} {dob.strip()} reschedule to {selected_date_str} {selected_time}"

                with st.spinner("Processing..."):
                    result = invoke(msg)

                # Patient-facing feedback
                if result.get("terminal_status") == "NEED_INFO":
                    missing = result.get("missing_fields") or []
                    if "needs_accommodation" not in missing:
                        st.warning(result.get("draft_response", "Please provide the requested information."))
                elif result.get("terminal_status") == "ESCALATE":
                    st.error(result.get("draft_response", "Please contact the clinic directly for assistance."))
                elif result.get("terminal_status") == "READY":
                    # success only after tools
                    if result.get("route_label") == "RESCHEDULE_SUCCESS":
                        set_receipt(status="RESCHEDULED", appointment_id=apt_id, when_date=selected_date_str, when_time=selected_time)
                        st.markdown(
                            "<div class='success-banner'>✅ Appointment rescheduled successfully.</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        # READY but not success (rare) -> show response
                        st.info(result.get("draft_response", "Done."))

# -------------------- Cancel --------------------
with tabs[1]:
    with st.container(border=True):

        st.markdown("### Cancel your appointment")
        st.markdown(
            "<div class='muted small'>"
            "Enter your appointment details to submit a cancellation request."
            "</div>",
            unsafe_allow_html=True,
        )

        with st.form("cancel_form", clear_on_submit=False):
            c1, c2 = st.columns(2)
            with c1:
                apt_id_c = st.text_input("Appointment ID", placeholder="APT-10483", key="c_apt")
            with c2:
                dob_c = st.text_input("Date of birth (YYYY-MM-DD)", placeholder="2001-05-12", key="c_dob")

            confirm_c = st.checkbox("I confirm that I would like to cancel this appointment.", value=False)

            apt_ok = bool(_APT_PAT.match((apt_id_c or "").strip()))
            dob_ok = bool(_DOB_PAT.match((dob_c or "").strip()))
            ready = apt_ok and dob_ok and confirm_c

            submitted = st.form_submit_button("Submit request", type="primary", use_container_width=True)

            st.markdown(
                "<div class='muted small'>"
                "You will receive confirmation once your cancellation has been processed."
                "</div>",
                unsafe_allow_html=True,
            )
            
            if submitted and not ready:
                st.warning("Please enter your Appointment ID, Date of birth, and confirm the checkbox.")

            if submitted and ready:
                st.session_state.last_receipt = None
                st.session_state.pending_request = {
                    "type": "CANCEL",
                    "appointment_id": apt_id_c.strip(),
                }
                msg = f"{apt_id_c.strip()} {dob_c.strip()} cancel"
                with st.spinner("Processing..."):
                    result = invoke(msg)

                if result.get("terminal_status") == "NEED_INFO":
                    st.warning(result.get("draft_response", "Please provide the requested information."))
                elif result.get("terminal_status") == "ESCALATE":
                    st.error(result.get("draft_response", "Please contact the clinic directly for assistance."))
                elif result.get("terminal_status") == "READY":
                    if result.get("route_label") in {"CANCEL_SUCCESS", "CANCEL_ALREADY_CANCELLED"}:
                        set_receipt(status="CANCELLED", appointment_id=apt_id_c)
                        if result.get("route_label") == "CANCEL_ALREADY_CANCELLED":
                            st.markdown(
                                "<div class='success-banner'>✅ Appointment is already cancelled.</div>",
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                "<div class='success-banner'>✅ Appointment cancelled successfully.</div>",
                                unsafe_allow_html=True,
                            )
                    else:
                        st.info(result.get("draft_response", "Done."))

# -------------------- Preparation --------------------
with tabs[2]:
    with st.container(border=True):
        st.markdown("### Preparation")
        st.markdown("<div class='muted small'>General guidance only. Always follow your clinic or referral paperwork.</div>", unsafe_allow_html=True)
        st.markdown("")

        modality = st.selectbox("Exam type", ["MRI", "CT", "Ultrasound", "X-ray"])
        body_parts = PREP.data.get(modality, {}).get("body_parts", {}) or {}

        body_choice = None
        if body_parts:
            options = sorted(body_parts.keys())
            body_choice = st.selectbox("Body area (optional)", ["(Not selected)"] + options)
            if body_choice == "(Not selected)":
                body_choice = None

        show = st.button("View preparation instructions", type="primary", use_container_width=True)

        if show:
            standard = PREP.data.get(modality, {}).get("standard", []) or []
            add_on = (body_parts.get(body_choice, []) if body_choice else []) or []

            # Filter out duplicated disclaimer lines if present in JSON
            def _filter(lines: List[str]) -> List[str]:
                return [x for x in lines if "always follow" not in x.lower()]

            standard = _filter(standard)
            add_on = _filter(add_on)

            st.markdown("### Before your appointment")
            st.markdown(f"**Exam type:** {modality}")
            if body_choice:
                st.markdown(f"**Body area:** {str(body_choice).replace('_',' ').title()}")

            if standard:
                for item in standard:
                    st.markdown(f"- {item}")
            else:
                st.info("No standard instructions available.")

            if body_choice and add_on:
                st.markdown("#### Additional instructions for this exam")
                for item in add_on:
                    st.markdown(f"- {item}")

            st.markdown("<div class='muted small' style='margin-top:0.6rem;'>If your clinic instructions differ, follow your clinic instructions.</div>", unsafe_allow_html=True)

# -------------------- Arrival --------------------
with tabs[3]:
    with st.container(border=True):
        st.markdown("### Arrival / Check-in")
        st.markdown("<div class='muted small'>General guidance only. Always follow your clinic instructions.</div>", unsafe_allow_html=True)
        st.markdown("")

        modality_a = st.selectbox("Exam type", ["MRI", "CT", "Ultrasound", "X-ray"], key="a_mod")
        show = st.button("View arrival guidance", type="primary", use_container_width=True)

        if show:
            arrival_defaults = {
                "MRI": [
                    "Arrive at least 30 minutes early for check-in and safety screenings.",
                    "Bring your health card and referral paperwork.",
                    "Remove all metal objects before imaging.",
                    "Secure lockers are provided for personal belongings.",
                ],
                "CT": [
                    "Arrive 15–30 minutes early for check-in and preparation.",
                    "Bring your health card and referral paperwork.",
                    "You may be asked questions about allergies if contrast is used.",
                ],
                "Ultrasound": [
                    "Arrive 15–20 minutes early for check-in and preparation.",
                    "Bring your health card and referral paperwork.",
                ],
                "X-ray": [
                    "Arrive 10–15 minutes early for check-in and preparation.",
                    "Bring your health card.",
                    "Avoid clothing with metal (zippers/snaps) if possible.",
                ],
            }
            tips = arrival_defaults.get(modality_a, ["Arrive early for check-in.", "Bring your health card."])

            st.markdown("### What to expect")
            st.markdown(f"**Exam type:** {modality_a}")
            for t in tips:
                st.markdown(f"- {t}")
            st.markdown("<div class='muted small' style='margin-top:0.6rem;'>If you are unsure, contact the clinic directly.</div>", unsafe_allow_html=True)

# -------------------- Accommodations prompt (reschedule path) --------------------
lr = st.session_state.last_result or {}
if lr.get("terminal_status") == "NEED_INFO" and "needs_accommodation" in (lr.get("missing_fields") or []):
    with st.container(border=True):
        st.markdown("**Do you need any accommodations for this appointment?**")
        st.caption("Examples: interpreter, wheelchair access, sedation, implants/pacemaker.")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Yes", type="primary", use_container_width=True, key="accom_yes"):
                with st.spinner("Submitting..."):
                    invoke("YES")
                st.rerun()
        with b2:
            if st.button("No", use_container_width=True, key="accom_no"):
                with st.spinner("Continuing..."):
                    invoke("NO")
                st.rerun()

# -------------------- Confirmation (patient YES/NO) --------------------
if st.session_state.pending_confirmation and st.session_state.confirmation_text:
    st.markdown("### Confirm your request")
    safe_render_text(st.session_state.confirmation_text)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Yes, confirm", type="primary", use_container_width=True):
            with st.spinner("Confirming..."):
                result = invoke("YES")

            pending = st.session_state.get("pending_request") or {}

            if (
                pending.get("type") == "RESCHEDULE"
                and result.get("terminal_status") == "READY"
                and result.get("route_label") == "RESCHEDULE_SUCCESS"
            ):
                set_receipt(
                    status="RESCHEDULED",
                    appointment_id=pending.get("appointment_id", ""),
                    when_date=pending.get("new_date"),
                    when_time=pending.get("new_time"),
                )
                st.session_state.pending_request = None  # clear after success
                st.session_state.flash_success = "Appointment rescheduled successfully."
            elif (
                pending.get("type") == "CANCEL"
                and result.get("terminal_status") == "READY"
                and result.get("route_label") in {"CANCEL_SUCCESS", "CANCEL_ALREADY_CANCELLED"}
            ):
                set_receipt(
                    status="CANCELLED",
                    appointment_id=pending.get("appointment_id", ""),
                )
                st.session_state.pending_request = None
                if result.get("route_label") == "CANCEL_ALREADY_CANCELLED":
                    st.session_state.flash_success = "Appointment is already cancelled."
                else:
                    st.session_state.flash_success = "Appointment cancelled successfully."
            st.rerun()


    with c2:
        if st.button("No, cancel", use_container_width=True):
            st.session_state.pending_request = None
            with st.spinner("Cancelling..."):
                invoke("NO")
            st.rerun()
# -------------------- Success receipt --------------------
if st.session_state.last_receipt:
    receipt_status = st.session_state.last_receipt.get("status")
    if receipt_status == "RESCHEDULED":
        st.markdown(
            "<div class='success-banner'>✅ Appointment rescheduled successfully.</div>",
            unsafe_allow_html=True,
        )
    elif receipt_status == "CANCELLED":
        st.markdown(
            "<div class='success-banner'>✅ Appointment cancelled successfully.</div>",
            unsafe_allow_html=True,
        )
    render_receipt(st.session_state.last_receipt)

# -------------------- Footer --------------------
st.markdown(
    """
    <div class="muted small" style="margin-top:18px;">
      <hr style="border:none; border-top:1px solid rgba(2,6,23,0.12); margin:14px 0;" />
      <div><b>Privacy notice:</b> Please do not enter medical symptoms or sensitive details beyond what this form requests.</div>
      <div>This portal is for course purposes and uses simulated appointment data.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
