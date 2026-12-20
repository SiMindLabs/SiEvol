import json
import unittest
from pathlib import Path

from sievol.dsh import analyze_decisions


class DecisionTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "tests/fixtures/decisions.jsonl"
        self.events = [json.loads(line) for line in path.read_text().splitlines()]

    def report(self):
        return analyze_decisions(map(json.dumps, self.events))

    def test_parallel_requests_and_text(self):
        first, second = self.report()["transitions"]
        self.assertEqual(first["state"]["before_seq"], 1)
        self.assertEqual(first["state"]["step_start_seq"], 0)
        self.assertEqual(first["state"]["visibility"], "unverified")
        self.assertEqual(second["state"]["before_seq"], 8)
        self.assertEqual(second["state"]["step_start_seq"], 7)
        self.assertEqual(second["action"]["requests"], [])
        self.assertEqual(second["done"], "unknown")
        self.assertEqual(first["next_state"], {"decision_seq": 8})
        self.assertEqual(first["done"], "continuing")
        self.assertIsNone(first["reward"])
        self.assertEqual(
            [(a["block"], a["start_seq"], a["seq"]) for a in first["observation"]],
            [(1, 2, 5), (2, 3, 4)],
        )

    def test_state_excludes_labels_and_response(self):
        before = self.report()
        self.events[1]["data"]["message"]["content"][1]["name"] = "selected_marker"
        self.events[2]["data"]["name"] = "selected_marker"
        self.events[5]["data"].update(reward=0.95, verdict="future_label")
        self.events[5]["data"]["message"].update(content="future_output", isError=False)
        after = self.report()
        self.assertNotEqual(before["trace_id"], after["trace_id"])
        self.assertNotEqual(
            before["transitions"][0]["action"]["requests"],
            after["transitions"][0]["action"]["requests"],
        )
        state = after["transitions"][0]["state"]
        self.assertEqual(before["transitions"][0]["state"], state)
        self.assertEqual(
            set(state),
            {
                "before_seq",
                "visibility",
                "snapshot_ref",
                "tools_ref",
                "step_start_seq",
                "messages",
                "header_seq",
                "tool_count",
                "tool_scope",
                "training_eligible",
            },
        )
        self.assertNotIn("selected_marker", json.dumps(state))
        for marker in (
            "future_output",
            "future_label",
            "a.txt",
            "Checking two files",
            "0.95",
        ):
            self.assertNotIn(marker, json.dumps(after))

    def test_rewrite_cannot_change_original_decision(self):
        before = self.report()
        self.events.append(
            {
                **self.events[4],
                "seq": 9,
                "surfaceOp": {"op": "replace", "startSeq": 4, "endSeq": 4},
            }
        )
        self.assertEqual(before["transitions"], self.report()["transitions"])

    def test_no_output_no_invented_request(self):
        del self.events[1]
        report = self.report()
        self.assertEqual(report["counts"]["decisions"], 1)
        self.assertEqual(report["counts"]["requests"], 0)
        self.assertEqual(
            [e["result_seq"] for e in report["unmatched_execution"]], [5, 4]
        )

    def test_partial_session(self):
        self.events = self.events[1:3]
        (first,) = self.report()["transitions"]
        self.assertEqual(first["state"]["visibility"], "unknown")
        self.assertIsNone(first["state"]["step_start_seq"])
        self.assertEqual(first["state"]["before_seq"], 1)
        self.assertEqual(
            [a["status"] for a in first["observation"]],
            ["missing", "no_start_record"],
        )

    def test_duplicate_request(self):
        self.events[1]["data"]["message"]["content"][2]["id"] = "a"
        with self.assertRaisesRegex(ValueError, "duplicate tool request"):
            self.report()

    def test_name_conflict(self):
        self.events[2]["data"]["name"] = "write"
        with self.assertRaisesRegex(ValueError, "name differs"):
            self.report()

    def test_execution_before_output(self):
        self.events[1], self.events[2] = self.events[2], self.events[1]
        self.events[1]["seq"], self.events[2]["seq"] = 1, 2
        with self.assertRaisesRegex(ValueError, "precedes request"):
            self.report()

    def test_interrupted_output_and_bad_arguments(self):
        self.events[1]["data"]["interrupted"] = True
        self.events[1]["data"]["message"]["content"][1]["arguments"] = "{"
        first = self.report()["transitions"][0]
        self.assertTrue(first["quality"]["interrupted"])
        self.assertFalse(first["action"]["requests"][0]["arguments_valid_json"])

    def test_source_identity_line_endings(self):
        self.assertEqual(
            self.report(),
            analyze_decisions(json.dumps(e) + "\r\n" for e in self.events),
        )
