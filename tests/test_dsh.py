import json
import unittest
from pathlib import Path

from sievol.dsh import analyze


class SessionTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "tests/fixtures/synthetic.jsonl"
        self.events = [json.loads(line) for line in path.read_text().splitlines()]

    def report(self):
        return analyze(map(json.dumps, self.events))

    def test_reverse_completion(self):
        report = self.report()
        self.assertEqual(report["task_outcome"], "unknown")
        first, second, last = report["calls"]
        self.assertEqual(first["observation"], {"seq": 5, "status": "tool_error"})
        self.assertEqual(
            second["observation"], {"seq": 4, "status": "no_error_reported"}
        )
        self.assertEqual(last["observation"], {"seq": None, "status": "missing"})
        self.assertFalse(last["action"]["arguments_valid_json"])
        self.assertEqual(report["counts"]["invalid_arguments"], 1)

    def test_payloads_not_exported(self):
        self.events[4]["data"]["message"]["content"] = "private-result"
        output = json.dumps(self.report())
        self.assertNotIn("private-result", output)
        self.assertNotIn("a.txt", output)

    def test_duplicate_call(self):
        self.events[2]["data"]["callId"] = "a"
        with self.assertRaisesRegex(ValueError, "duplicate call"):
            self.report()

    def test_duplicate_result(self):
        self.events[4]["data"]["message"]["toolCallId"] = "b"
        with self.assertRaisesRegex(ValueError, "duplicate result"):
            self.report()

    def test_wrong_step(self):
        self.events[3]["data"]["step"] = 2
        with self.assertRaisesRegex(ValueError, "unmatched result"):
            self.report()

    def test_reused_id_in_new_step(self):
        self.events[-1]["data"]["callId"] = "a"
        self.assertEqual(self.report()["counts"]["missing"], 1)

    def test_order(self):
        self.events[1]["seq"] = 1
        with self.assertRaisesRegex(ValueError, "line 2"):
            self.report()

    def test_inconsistent_error(self):
        self.events[3]["data"]["error"] = {}
        with self.assertRaisesRegex(ValueError, "error flag"):
            self.report()

    def test_optional_flag(self):
        del self.events[3]["data"]["message"]["isError"]
        self.assertEqual(self.report()["counts"]["no_error_reported"], 1)

    def test_no_tools(self):
        self.events = self.events[:1]
        self.assertEqual(self.report()["calls"], [])

    def test_invalid_stream(self):
        for lines in ([], ["broken"], ['{"type":"tool/call","seq":true}']):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                analyze(lines)

    def test_recovery_does_not_label_tool_failure(self):
        self.events[4]["data"]["error"] = {"code": "TOOL_OUTCOME_UNKNOWN"}
        report = self.report()
        self.assertEqual(report["counts"]["outcome_unknown"], 1)
        self.assertNotIn("tool_error", report["counts"])

    def test_not_started_without_call(self):
        self.events[4]["data"]["error"] = {"code": "TOOL_NOT_STARTED"}
        del self.events[1]
        report = self.report()
        self.assertEqual(report["counts"]["calls"], 2)
        self.assertEqual(
            report["unstarted_requests"], [{"turn": 1, "step": 1, "seq": 5}]
        )

    def test_conflicting_recovery(self):
        self.events[4]["data"]["error"] = {"code": "TOOL_NOT_STARTED"}
        with self.assertRaisesRegex(ValueError, "already started"):
            self.report()

    def test_inconsistent_source(self):
        self.events[4]["data"]["message"]["source"] = {"callId": "b"}
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.report()

    def test_rewrite_preserves_original_evidence(self):
        original = self.report()
        for seq in (6, 7):
            self.events.insert(
                seq - 1,
                {
                    **self.events[4],
                    "seq": seq,
                    "surfaceOp": {
                        "op": "replace",
                        "startSeq": seq - 1,
                        "endSeq": seq - 1,
                    },
                },
            )
        self.events = self.events[:7]
        report = self.report()
        self.assertEqual(report["calls"], original["calls"][:2])
        self.assertEqual(report["counts"]["result_rewrites"], 2)
        self.assertEqual(report["counts"]["tool_error"], 1)

    def test_wrong_replacement_target(self):
        self.events[4]["surfaceOp"] = {"op": "replace", "startSeq": 4, "endSeq": 4}
        with self.assertRaisesRegex(ValueError, "invalid result replacement"):
            self.report()
