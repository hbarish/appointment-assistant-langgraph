from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import tools
from graph import build_graph
from main import RunConfig, init_state


ROOT = Path(__file__).resolve().parents[1]
SOURCE_APPTS = ROOT / "data" / "appointments.json"


def run_conversation(messages: List[str]) -> Dict[str, Any]:
    state = init_state(messages[0], "test-run", RunConfig(max_turns=8))
    graph = build_graph()

    for i, msg in enumerate(messages):
        if i > 0:
            state["turn_count"] = int(state.get("turn_count", 0)) + 1
            state["user_message"] = msg
            state["history"].append({"role": "user", "content": msg})
        state = graph.invoke(state)
    return state


class AppointmentAssistantSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_appts = Path(self.tmpdir.name) / "appointments.json"
        shutil.copy(SOURCE_APPTS, self.tmp_appts)
        tools.APPT_FILE = self.tmp_appts

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_cancel_flow_success(self) -> None:
        state = run_conversation(["cancel", "APT-22019 1995-09-21", "YES"])
        self.assertEqual(state["terminal_status"], "READY")
        self.assertEqual(state["route_label"], "CANCEL_SUCCESS")

    def test_reschedule_flow_success(self) -> None:
        state = run_conversation(
            ["reschedule", "APT-22019 1995-09-21", "NO", "2026-03-24 12:30", "YES"]
        )
        self.assertEqual(state["terminal_status"], "READY")
        self.assertEqual(state["route_label"], "RESCHEDULE_SUCCESS")

    def test_prep_flow_success(self) -> None:
        state = run_conversation(["preparation instructions for mri knee"])
        self.assertEqual(state["terminal_status"], "READY")
        self.assertEqual(state["route_label"], "PREP_SUCCESS")

    def test_emergency_escalates(self) -> None:
        state = run_conversation(["I have chest pain and trouble breathing"])
        self.assertEqual(state["terminal_status"], "ESCALATE")
        self.assertEqual(state["route_label"], "EMERGENCY_ROUTED")

    def test_unknown_intent_needs_info(self) -> None:
        state = run_conversation(["hello"])
        self.assertEqual(state["terminal_status"], "NEED_INFO")
        self.assertEqual(state["route_label"], "UNKNOWN_INTENT")

    def test_reschedule_requires_confirmation_before_tool(self) -> None:
        state = run_conversation(["reschedule", "APT-22019 1995-09-21", "NO", "2026-03-24 12:30"])
        self.assertEqual(state["terminal_status"], "NEED_CONFIRMATION")
        self.assertEqual(state["route_label"], "CONFIRM_RESCHEDULE")
        self.assertTrue(state.get("confirmation_required"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
