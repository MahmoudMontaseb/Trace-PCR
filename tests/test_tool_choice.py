"""Drive the real SDK and MCP with controlled provider responses."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from agents import OpenAIChatCompletionsModel
from test_intake import MATRIX
from tracepcr.agent import run_with_model
from tracepcr.demo import simulated_client

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/inputs/fifth.txt"
FIELD = "ch1/pathological complete response"


class ToolChoiceTests(unittest.TestCase):
    def run_script(self, source, actions):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "study.txt"
                path.write_text(source, encoding="utf8")
                steps = iter(actions)

                def respond(messages):
                    task = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
                    self.assertNotIn("inspect_input", task)
                    self.assertNotIn("study_metadata", task)
                    return next(steps, None)

                async with simulated_client(respond) as client:
                    model = OpenAIChatCompletionsModel("fixture", client)
                    return await run_with_model(path, Path(tmp)/"out", model, "fixture")
        return asyncio.run(run())

    def test_metadata_first_and_separate_code_requests(self):
        actions = [
            ("study_metadata", {"detailed": True}),
            ("inspect_input", {}),
            ("lookup_evidence", {"field": FIELD}),
            ("request_field_description", {"field": FIELD, "question": "Which cohort?"}),
            ("request_field_description", {"field": FIELD, "code": "1", "question": "Define 1"}),
            ("request_field_description", {"field": FIELD, "code": "2", "question": "Define 2"}),
        ]
        report = self.run_script(EXAMPLE.read_text(), actions)
        record = report["agent"]
        self.assertEqual(record["tool_calls"], [name for name, args in actions])
        self.assertEqual(record["usage"]["requests"], 6)
        self.assertTrue(all(row["actor"] == "agent" for row in record["tool_log"]))
        self.assertEqual(record["stop_reason"], "missing_dictionary_evidence_requested")
        self.assertFalse(report["applied_mappings"])
        self.assertEqual(report["status"], "REVIEW")

    def test_generic_question_does_not_close_undocumented_codes(self):
        report = self.run_script(EXAMPLE.read_text(), [
            ("inspect_input", {}), ("study_metadata", {}),
            ("request_field_description", {"field": FIELD, "question": "Which cohort?"}),
        ])
        record = report["agent"]
        self.assertEqual(record["stop_reason"], "model_finished")
        self.assertEqual(len(record["evidence_requests"]), 1)
        for code in ("1", "2"):
            self.assertIn(f"code {code!r}", str(record["run_issues"]))

    def test_evidence_first_on_reviewed_matrix(self):
        actions = [
            ("lookup_evidence", {"field": "ch1/pcr", "code": "0"}),
            ("study_metadata", {}), ("inspect_input", {}),
            ("request_field_description", {"field":"ch1/pcr", "code":"0", "question":"Define 0"}),
            ("submit_mapping", {"links":["pcr_binary=ch1/pcr"]}),
        ]
        report = self.run_script(MATRIX, actions)
        self.assertEqual(report["agent"]["tool_calls"], [name for name,args in actions])
        self.assertEqual(report["agent"]["stop_reason"], "reviewed_links_submitted")
        self.assertIn("pcr_binary", report["applied_mappings"])
        self.assertEqual(report["decision_summary"]["unresolved_outcome_samples"], 3)

    def test_missing_dictionary_check_never_authorizes(self):
        report = self.run_script(MATRIX, [("inspect_input", {})])
        self.assertFalse(report["applied_mappings"])
        self.assertIn("No mapping authorized", str(report["agent"]["run_issues"]))

    def test_invalid_file_never_contacts_model(self):
        report = self.run_script("invalid", [])
        self.assertEqual(report["status"], "BLOCK")
        self.assertEqual(report["agent"]["usage"]["requests"], 0)

    def test_repeated_identical_calls_stop_but_distinct_codes_are_allowed(self):
        actions = [("lookup_evidence", {"field": FIELD, "code": code})
                   for code in ("1", "2", "2", "2", "2")]
        record = self.run_script(EXAMPLE.read_text(), actions)["agent"]
        self.assertEqual(record["stop_reason"], "repeated_tool_call")
        self.assertEqual(record["usage"]["requests"], 4)
        self.assertFalse(record["proposed_mappings"])

    def test_bad_code_can_be_corrected_without_fabricating_a_question(self):
        actions = [("inspect_input", {}), ("study_metadata", {})]
        for value in (FIELD, "1", "1", "2"):
            actions.append(("request_field_description", {
                "field": FIELD, "code": value, "question": f"Define {value}"}))
        record = self.run_script(EXAMPLE.read_text(), actions)["agent"]
        self.assertEqual([q["code"] for q in record["evidence_requests"]], ["1", "2"])
        self.assertEqual([row["status"] for row in record["tool_log"][2:]],
                         ["rejected", "recorded", "rejected", "recorded"])
        self.assertEqual(record["stop_reason"], "missing_dictionary_evidence_requested")
