# logging_utils.py
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

# Keep logs in a dedicated folder (gitignored)
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,2}\s?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b")
_DOB_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")  # YYYY-MM-DD


def now_iso() -> str:
    """Local timestamp with timezone offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def mask_text(text: str) -> str:
    """Mask common PII patterns in free text (emails, phones, DOBs)."""
    text = _EMAIL_RE.sub("[email_redacted]", text)
    text = _PHONE_RE.sub("[phone_redacted]", text)
    text = _DOB_RE.sub(lambda m: f"{m.group(1)}-**-**", text)
    return text


def mask_identifier(value: Optional[str]) -> Optional[str]:
    """Mask IDs/names lightly for logs (keep it partially verifiable)."""
    if not value:
        return value
    v = value.strip()
    if len(v) <= 2:
        return "*" * len(v)
    return v[:4] + "*" * max(0, len(v) - 4)


def write_log_line(run_id: str, payload: Dict[str, Any]) -> None:
    """Append one JSON line per event to logs/<run_id>.jsonl."""
    logfile = LOG_DIR / f"{run_id}.jsonl"
    record = dict(payload)
    record.setdefault("ts", now_iso())
    record.setdefault("run_id", run_id)
    with logfile.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
