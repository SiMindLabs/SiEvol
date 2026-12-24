import json
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.dsh import analyze_decisions

EXAMPLES = Path(__file__).resolve().parents[1] / "tests/fixtures"
TEST = "python -m pytest -q"
FAIL = "1 failed, 8 passed in 0.1s\n[exit code: 1]"
PASS = "9 passed in 0.1s"
ERROR = "[exit code: 1]"


def events(*steps):
    template = list(
        map(json.loads, (EXAMPLES / "observations.jsonl").read_text().splitlines())
    )
    rows = template[:4]
    for i, (cmd, output) in enumerate(steps, 1):
        if i > 1:
            rows.append(deepcopy(template[8]))
        rows.extend(deepcopy(template[4:8]))
        action, start, result, _ = [e["data"] for e in rows[-4:]]
        for event in rows[-5:]:
            if "step" in event["data"]:
                event["data"]["step"] = i
        args = json.dumps({"command": cmd})
        call = f"c{i}"
        action["message"]["id"] = f"a{i}"
        action["message"]["content"][0].update(id=call, arguments=args)
        start.update(callId=call, arguments=args)
        result["message"].update(id=f"r{i}", toolCallId=call)
        result["message"]["source"]["callId"] = call
        result["message"]["content"][0]["text"] = output
    for seq, event in enumerate(rows):
        event.update(seq=seq, time=100 + seq)
    return rows


def chains(rows):
    return analyze_decisions(map(json.dumps, rows))["path_analysis"]["shell_chains"]


class RecoveryTests(unittest.TestCase):
    def test_exact_execution_requires_unchanged_raw_arguments(self):
        rows = events((TEST, FAIL), (TEST, PASS), (TEST, PASS))
        # Both parse to the same object, but only the first and last executions
        # agree with their respective model requests byte for byte.
        rows[10]["data"]["arguments"] += " "
        rows[14]["data"]["message"]["content"][0]["arguments"] += " "
        rows[15]["data"]["arguments"] += " "
        trace = analyze_decisions(map(json.dumps, rows))
        facts = trace["path_analysis"]["executed_requests"]
        self.assertEqual([item["result_seq"] for item in facts], [6, 16])
        self.assertNotEqual(facts[0]["request_ref"], facts[1]["request_ref"])
        self.assertNotIn(TEST, json.dumps(facts))

    def test_modification_then_recheck_is_local_evidence(self):
        report = analyze_decisions(
            (Path(__file__).resolve().parents[1] / "examples/recovery.jsonl")
            .read_text()
            .splitlines()
        )
        (chain,) = report["path_analysis"]["shell_chains"]
        self.assertEqual(chain["anchor_result_seq"], 6)
        self.assertEqual(chain["signals"], ["nonzero_exit", "test_failed"])
        self.assertEqual(
            [(s["result_seq"], s["kind"]) for s in chain["followups"]],
            [(11, "inspection"), (16, "modification"), (21, "test_recheck")],
        )
        self.assertEqual(chain["outcome"], "recheck_passed")
        self.assertEqual(report["task_outcome"], "unknown")
        self.assertEqual(report["path_analysis"]["reported_failure_origins"], [])
        self.assertNotIn("private", json.dumps(report))
        for row in report["transitions"]:
            self.assertIsNone(row["reward"])
            self.assertNotIn("recheck", json.dumps(row))

    def test_recheck_requires_same_command_and_unambiguous_pass(self):
        for cmd, out, expected in [
            (TEST, FAIL, "recheck_failed"),
            (TEST, "ok", "unverified"),
            (TEST, PASS + "\n" + ERROR, "unverified"),
            (TEST + " other", PASS, "unverified"),
        ]:
            with self.subTest(cmd=cmd, out=out):
                self.assertEqual(
                    chains(events((TEST, FAIL), (cmd, out)))[0]["outcome"], expected
                )
        multi = TEST + "; echo ok"
        self.assertEqual(
            chains(events((multi, FAIL), (multi, PASS)))[0]["outcome"], "unverified"
        )

    def test_file_scope_and_diagnosis(self):
        for cmd, kind in [
            ("head -n 2 /example", "adjustment_candidate"),
            ("cat /example", "strategy_switch_candidate"),
            ("head /other", "inspection"),
            ("ps aux", "diagnosis_candidate"),
        ]:
            (chain,) = chains(events(("head /example", ERROR), (cmd, "text")))
            self.assertEqual(chain["followups"][0]["kind"], kind)
            self.assertEqual(chain["outcome"], "unverified")

    def test_loop_threshold_and_signal_change(self):
        repeated = ("cat /example", ERROR)
        result = chains(
            events(repeated, repeated, repeated, ("cat /example", "[exit code: 2]"))
        )
        self.assertEqual([c["consecutive_count"] for c in result], [1, 2, 3, 1])
        self.assertEqual(
            [c["loop_candidate"] for c in result], [False, False, True, False]
        )
        self.assertEqual(result[0]["outcome"], "retry_with_signal")
        self.assertEqual(result[-1]["followups"], [])

    def test_barriers_stop_linkage(self):
        for reason in (
            "header",
            "missing",
            "mismatch",
            "gap_before_result",
            "interruption",
            "parallel",
        ):
            rows = events((TEST, FAIL), (TEST, PASS))
            if reason == "header":
                rows[7]["type"] = "request/header"
            if reason == "missing":
                rows[11]["type"] = "other"
            if reason == "gap_before_result":
                for row in rows[11:]:
                    row["seq"] += 1
            if reason == "mismatch":
                rows[10]["data"]["arguments"] = "{}"
            if reason == "interruption":
                rows[9]["data"]["interrupted"] = True
            if reason == "parallel":
                items = rows[9]["data"]["message"]["content"]
                items.append(dict(items[0], id="other"))
            with self.subTest(reason=reason):
                self.assertEqual(chains(rows)[0]["followups"], [])

    def test_timeout_and_tool_error(self):
        rows = events(
            ("make", "Your command timed out after 5 seconds"), ("ls", "oops")
        )
        rows[11]["data"]["message"]["isError"] = True
        self.assertEqual(
            [c["signals"] for c in chains(rows)], [["timeout"], ["tool_error"]]
        )

    def test_bounded_search(self):
        rows = events((TEST, FAIL), *([("ls", "ok")] * 6), (TEST, PASS))
        (chain,) = chains(rows)
        self.assertEqual(len(chain["followups"]), 6)
        self.assertEqual(chain["outcome"], "unverified")


class SignalComparisonTests(unittest.TestCase):
    def test_changes_are_per_signal_and_never_task_success(self):
        for output, changes, new in [
            (PASS, {"test_failed": "cleared", "nonzero_exit": "unknown"}, []),
            (ERROR, {"test_failed": "unknown", "nonzero_exit": "repeated"}, []),
            (
                "Your command timed out after 12 seconds",
                {"test_failed": "unknown", "nonzero_exit": "unknown"},
                ["timeout"],
            ),
        ]:
            with self.subTest(output=output):
                t = analyze_decisions(
                    map(json.dumps, events((TEST, FAIL), ("pwd", "ok"), (TEST, output)))
                )
                (link,) = t["path_analysis"]["anomaly_rechecks"]
                self.assertEqual(link["signal_changes"], changes)
                self.assertEqual(link["new_signals"], new)
                self.assertEqual(link["intervening_outputs"], 1)
                self.assertEqual(t["task_outcome"], "unknown")
                self.assertTrue(all(row["reward"] is None for row in t["transitions"]))
