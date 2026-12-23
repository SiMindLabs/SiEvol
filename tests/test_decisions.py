import hashlib
import json
from dataclasses import replace
import unittest
from pathlib import Path

from sievol.checks import check_execution
from sievol.decision import (
    Decision,
    Request,
    StateRef,
    build_trajectory,
    project_decisions,
)
from sievol.dsh import analyze_decisions
from sievol.paths import HistoryBoundary
from sievol.semantics import Intent
from sievol.trace import ToolAction, ToolObservation
from sievol.trajectory import TurnEnd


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


class ExecutionContractTests(unittest.TestCase):
    def setUp(self):
        intent = Intent("read", "explore", "read_only", "example.inspect")
        self.request = Request(0, "a", "inspect", True, intent, None)
        self.first = Decision(1, 1, 1, StateRef(0), (self.request,), False)
        self.start = ToolAction(2, 1, 1, "a", "inspect", True)
        self.result = ToolObservation(3, 1, 1, "a", "no_error_reported")
        self.last = Decision(8, 1, 2, StateRef(7), (), False)

    def test_single_pass_source_and_parallel_results(self):
        second = replace(self.request, block=2, call_id="b")
        events = [
            replace(self.first, requests=(self.request, second)),
            self.start,
            replace(self.start, seq=3, call_id="b"),
            replace(self.result, seq=4, call_id="b"),
            replace(self.result, seq=5),
            self.last,
            HistoryBoundary(9),
            TurnEnd(9, 1, 2, "completed", "finished", True),
        ]
        lines = (f"{i}\r\n" for i in range(len(events)))
        report = build_trajectory(
            lines,
            source="demo",
            decode=lambda stream: (events[int(line)] for line in stream),
        )
        self.assertEqual(report["source"], "demo")
        digest = hashlib.sha256(b"0\n1\n2\n3\n4\n5\n6\n7\n").hexdigest()
        self.assertEqual(report["trace_id"], "sha256:" + digest)
        first, last = report["transitions"]
        self.assertEqual([o["seq"] for o in first["observation"]], [5, 4])
        self.assertEqual(first["next_state"], {"decision_seq": 8})
        self.assertEqual(last["done"], "completed")
        self.assertFalse(report["context_replayed"])
        self.assertIsNone(first["reward"])

    def test_no_invented_start_or_training_permission(self):
        observed = replace(self.result, status="result_only")
        report = project_decisions([self.first, observed, self.last])
        row = report["transitions"][0]
        self.assertEqual(
            row["observation"],
            [dict(block=0, start_seq=None, seq=3, status="result_only")],
        )
        self.assertFalse(row["quality"]["execution_complete"])
        self.assertFalse(row["state"]["training_eligible"])
        self.assertIsNone(row["next_state"])
        self.assertEqual(check_execution(row), ["incomplete_execution"])
        with self.assertRaisesRegex(ValueError, "already started"):
            project_decisions([self.first, self.start, observed])
        with self.assertRaisesRegex(ValueError, "unmatched result"):
            project_decisions([self.first, self.result])

    def test_history_cut_or_unknown_boundary_prevents_link(self):
        for tail in (
            [HistoryBoundary(8), self.last],
            [replace(self.last, state=StateRef(None))],
        ):
            report = project_decisions([self.first, self.start, self.result, *tail])
            self.assertIsNone(report["transitions"][0]["next_state"])

    def test_invalid_coordinates(self):
        for events in (
            [self.first, self.first],
            [self.last, self.first],
            [replace(self.first, state=StateRef(1))],
            [
                replace(
                    self.first,
                    requests=(self.request, replace(self.request, call_id="b")),
                )
            ],
            [replace(self.start, call_id="")],
            [TurnEnd(6, 1, 1, "completed", "finished", True), self.last],
            [object()],
        ):
            with self.subTest(events=events), self.assertRaises(ValueError):
                project_decisions(events)

    def test_unmapped_request_retains_identity_without_inferred_intent(self):
        request = Request(0, "a", "custom_read", True)
        report = project_decisions([replace(self.first, requests=(request,))])
        action = report["transitions"][0]["action"]["requests"][0]
        self.assertEqual(action["name"], "custom_read")
        self.assertEqual(action["semantics"]["operation"], "unknown")

    def test_reject_partial_digest(self):
        with self.assertRaisesRegex(ValueError, "unread"):
            build_trajectory(
                ["one", "two"],
                source="demo",
                decode=lambda lines: [self.first] if next(lines) else [],
            )
