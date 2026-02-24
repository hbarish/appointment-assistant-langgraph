from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime


APPT_FILE = Path("data/appointments.json")
PREP_FILE = Path("data/prep_instructions.json")


def load_appointments() -> List[Dict[str, Any]]:
    with APPT_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_appointments(appts: List[Dict[str, Any]]) -> None:
    with APPT_FILE.open("w", encoding="utf-8") as f:
        json.dump(appts, f, indent=2)


def find_appointment(
    appointment_id: Optional[str] = None,
    full_name: Optional[str] = None,
    dob: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    appts = load_appointments()

    for a in appts:
        if appointment_id and a["appointment_id"].upper() != appointment_id.upper():
            continue
        if full_name and a["full_name"].lower() != full_name.lower():
            continue
        if dob and a["dob"] != dob:
            continue
        return a

    return None


def cancel_appointment(
    appointment_id: str,
    dob: str,
) -> Dict[str, Any]:
    appointment_id = appointment_id.strip().upper()
    dob = dob.strip()
    appts = load_appointments()

    for a in appts:
        if a["appointment_id"].upper() == appointment_id.upper() and a["dob"] == dob:
            if a["status"] == "CANCELLED":
                return {
                    "success": True,
                    "message": "Appointment was already cancelled.",
                    "appointment": a,
                }

            a["status"] = "CANCELLED"
            save_appointments(appts)

            return {
                "success": True,
                "message": "Appointment cancelled successfully.",
                "appointment": a,
            }

    return {
        "success": False,
        "error": "Appointment not found or DOB mismatch.",
    }


def reschedule_appointment(
    appointment_id: str,
    dob: str,
    new_date: str,
    new_time: str,
) -> Dict[str, Any]:
    # Normalize inputs
    appointment_id = appointment_id.strip().upper()
    dob = dob.strip()
    new_date = new_date.strip()
    new_time = new_time.strip()

    appts = load_appointments()
    new_datetime = f"{new_date}T{new_time}"

    # Validate datetime format (prevents corrupt data)
    try:
        datetime.fromisoformat(new_datetime)
    except ValueError:
        return {
            "success": False,
            "error": "Invalid date or time format.",
        }

    for a in appts:
        if a["appointment_id"].upper() == appointment_id and a["dob"] == dob:
            if a.get("status") == "CANCELLED":
                return {
                    "success": False,
                    "error": "Appointment is cancelled and cannot be rescheduled.",
                }

            # Prevent double-booking (another active appointment already has this slot)
            for other in appts:
                if (
                    other["appointment_id"].upper() != appointment_id
                    and other.get("status") != "CANCELLED"
                    and other.get("datetime") == new_datetime
                ):
                    return {
                        "success": False,
                        "error": "That appointment time is no longer available.",
                    }

            a["datetime"] = new_datetime
            save_appointments(appts)

            return {
                "success": True,
                "message": "Appointment rescheduled successfully.",
                "appointment": a,
            }

    return {
        "success": False,
        "error": "Appointment not found or DOB mismatch.",
    }


def get_prep_instructions(
    modality: str,
    body_part: Optional[str] = None,
) -> Dict[str, Any]:
    with PREP_FILE.open("r", encoding="utf-8") as f:
        prep_data = json.load(f)

    modality = modality.upper().strip()

    if modality not in prep_data:
        return {
            "success": False,
            "error": f"No preparation instructions found for modality: {modality}",
        }

    modality_data = prep_data[modality]

    # Support both schemas:
    # - new: {"standard": [...], "body_parts": {...}}
    # - old: {"default": [...], "<body_part>": [...]}
    instructions = list(modality_data.get("standard", modality_data.get("default", [])))

    if body_part:
        body_part = body_part.lower().strip()
        body_part_map = modality_data.get("body_parts")

        if isinstance(body_part_map, dict):
            if body_part in body_part_map:
                instructions.extend(body_part_map[body_part])
        else:
            if body_part in modality_data:
                instructions.extend(modality_data[body_part])

    return {
        "success": True,
        "modality": modality,
        "body_part": body_part,
        "instructions": instructions,
    }
