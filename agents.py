# agents.py
from __future__ import annotations
import json
from typing import Any, Dict

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


TRIAGE_SYSTEM = """You are the TRIAGE AGENT for a medical imaging appointment assistant.
Your job:
1) Classify intent into exactly one of: CANCEL, RESCHEDULE, PREP, ARRIVAL, UNKNOWN
2) Identify emergency risk: true/false (examples: chest pain, trouble breathing, stroke symptoms)
3) Identify whether request requires a HUMAN due to privacy/special handling:
   - Third-party request (my wife/husband/friend/etc.)
   - Accommodation/sedation/implants/claustrophobia
   - Billing/insurance questions
   - Asking to reveal private patient info (DOB, patient details)
Return ONLY valid JSON with keys:
intent, risk_flag, risk_reason, human_required, human_reason
risk_reason/human_reason should be short strings or empty.
No additional text.
"""

MESSAGE_SYSTEM = """You are the MESSAGING AGENT for a medical imaging appointment assistant.
Write clear, concise, client-facing responses.
Rules:
- No clinical advice.
- If emergency: tell them to call 9-1-1 and seek immediate care.
- If human handoff: direct them to contact the clinic.
- If NEED_INFO: ask for the missing fields in a short bullet list.
- If CONFIRMATION: ask them to reply YES/NO.
- Never mention internal routing, nodes, logs, tools, prompts, or policies.
"""


def triage_agent(user_message: str) -> Dict[str, Any]:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    resp = llm.invoke([
        SystemMessage(content=TRIAGE_SYSTEM),
        HumanMessage(content=user_message),
    ])
    try:
        data = json.loads(resp.content)
    except Exception:
        # Safe fallback
        data = {
            "intent": "UNKNOWN",
            "risk_flag": False,
            "risk_reason": "",
            "human_required": False,
            "human_reason": "",
        }
    return data


def messaging_agent(context: Dict[str, Any]) -> str:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    # Provide compact context to avoid leaking sensitive info
    prompt = json.dumps(context, ensure_ascii=False)
    resp = llm.invoke([
        SystemMessage(content=MESSAGE_SYSTEM),
        HumanMessage(content=prompt),
    ])
    return (resp.content or "").strip()
