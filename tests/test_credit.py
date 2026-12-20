import json
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.credit import review_packet
from sievol.dsh import analyze_decisions
from sievol.evaluation import evaluate
from sievol.feedback import with_feedback

EXAMPLES = Path(__file__).resolve().parents[1] / "tests/fixtures"


def load(events):
    return analyze_decisions(map(json.dumps, events))


def change(events, seq, name, args):
    for block in (
        events[seq]["data"]["message"]["content"][0],
        events[seq + 1]["data"],
    ):
        block.update(name=name, arguments=json.dumps(args))


class CreditTests(unittest.TestCase):
    def setUp(self):
        self.events = list(
            map(
                json.loads,
                (Path(__file__).resolve().parents[1] / "examples/recovery.jsonl")
                .read_text()
                .splitlines(),
            )
        )
        self.report = analyze_decisions(
            (Path(__file__).resolve().parents[1] / "examples/recovery.jsonl")
            .read_text()
            .splitlines()
        )
        self.review = json.loads((EXAMPLES / "recovery-review.json").read_text())

    def test_only_reviewed_modification_gets_credit(self):
        original = deepcopy(self.report)
        result = evaluate(with_feedback(self.report, self.review))
        self.assertEqual(self.report, original)
        (window,) = result["credit"]["windows"]
        self.assertEqual(window["test_match"], "exact")
        self.assertEqual(window["anchor"]["result_seq"], 6)
        self.assertEqual([s["decision_seq"] for s in window["steps"]], [9, 14, 19])
        self.assertEqual([s["value"] for s in window["steps"]], [None, 1, None])
        self.assertEqual(result["credit"]["credited_process_indices"], [0])
        self.assertEqual(result["counts"]["process_scores"], 1)
        self.assertIsNone(result["outcome"]["value"])

    def test_no_outcome_propagation(self):
        self.events.append(
            dict(
                seq=23,
                type="turn/end",
                data=dict(turn=1, reason=dict(kind="completed")),
            )
        )
        report = load(self.events)
        for status, expected in [("passed", 1), ("failed", -1)]:
            feedback = dict(
                self.review,
                trace_id=report["trace_id"],
                task_checks=[dict(kind="test_suite", status=status)],
                decision_checks=[],
            )
            result = evaluate(with_feedback(report, feedback))
            self.assertEqual(result["outcome"]["value"], expected)
            self.assertFalse(result["credit"]["credited_process_indices"])
            self.assertTrue(
                all(s["value"] is None for s in result["credit"]["windows"][0]["steps"])
            )

    def test_conflict_retraction_and_wrong_aspect(self):
        item = self.review["decision_checks"][0]
        for checks in [
            [],
            [dict(item, aspect="arguments")],
            [item, dict(item, verdict="contradicted")],
        ]:
            result = evaluate(
                with_feedback(self.report, dict(self.review, decision_checks=checks))
            )
            self.assertEqual(result["credit"]["credited_process_indices"], [])
        result = evaluate(
            with_feedback(
                self.report,
                dict(self.review, decision_checks=[dict(item, verdict="contradicted")]),
            )
        )
        self.assertEqual(result["credit"]["windows"][0]["steps"][1]["value"], -1)

    def test_approved_wrapper_and_intermediate_editor(self):
        for seq, count in [(4, 10), (19, 20)]:
            change(
                self.events,
                seq,
                "bash",
                dict(
                    command=f"cd /app && python -m pytest test_a.py 2>&1 | tail -{count}"
                ),
            )
        change(
            self.events,
            14,
            "str_replace_editor",
            dict(command="str_replace", path="/app/private.py"),
        )
        (window,) = evaluate(load(self.events))["credit"]["windows"]
        self.assertEqual(window["test_match"], "display_only")
        self.assertEqual(window["pattern"], "recheck_passed")
        self.assertNotIn("private", json.dumps(window))
        self.events[15]["data"]["arguments"] = "{}"
        self.assertEqual(evaluate(load(self.events))["local_checks"], [])

    def test_reject_noncomparable_checks(self):
        cmd = "cd /app && pytest test_a.py | tail -10"
        for start, end in [
            (cmd, cmd.replace("/app", "/other")),
            (cmd, cmd.replace("test_a", "test_b")),
            (cmd, cmd.replace("&&", "||")),
            (cmd + "; echo done", cmd + "; echo done"),
            ("pytest | tail /tmp/data", "pytest | tail /tmp/data"),
            ("pytest $TEST", "pytest $TEST"),
        ]:
            with self.subTest(end=end):
                change(self.events, 4, "bash", dict(command=start))
                change(self.events, 19, "bash", dict(command=end))
                self.assertEqual(evaluate(load(self.events))["local_checks"], [])

    def test_blind_packet_roundtrip_deduplicates_without_labels(self):
        result = evaluate(with_feedback(self.report, self.review))
        result["credit"]["windows"] *= 2
        packet = review_packet(result)
        self.assertEqual(packet["task_checks"], [])
        self.assertEqual(
            [x["verdict"] for x in packet["decision_checks"]], ["unknown"] * 3
        )
        self.assertNotIn("passed", json.dumps(packet))
        self.assertEqual(
            evaluate(with_feedback(self.report, packet))["counts"]["process_scores"], 0
        )

    def test_structured_recovery_has_distinct_attempt_and_readback(self):
        r = analyze_decisions((EXAMPLES / "semantics.jsonl").read_text().splitlines())
        windows = evaluate(r)["credit"]["windows"]
        self.assertEqual(
            [w["pattern"] for w in windows], ["attempt_failed", "text_match"]
        )
        self.assertEqual([s["result_seq"] for s in windows[-1]["steps"]], [15, 20])
        self.assertEqual([s["value"] for s in windows[-1]["steps"]], [None, None])
