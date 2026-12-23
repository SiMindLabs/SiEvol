"""Use synthetic events only. Never read the user's Codex directory in tests."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from sievol.codex import CODEX
from sievol.credit import assign_credit
from sievol.checks import check_execution
from sievol.evaluation import evaluate
from sievol.report import session_report


def event(category, kind, **fields):
    return json.dumps(dict(type=category, payload=dict(type=kind, **fields)))


def msg(kind, **fields):
    return event("event_msg", kind, **fields)


def call(key="a", name="exec_command", **args):
    return event(
        "response_item",
        "function_call",
        call_id=key,
        name=name,
        arguments=json.dumps(args or {"cmd": "cat private.txt"}),
    )


def result(key="a"):
    return event(
        "response_item",
        "function_call_output",
        call_id=key,
        output="private result [exit code: 5]",
    )


def completion(key, code):
    return msg(
        "item_completed", item=dict(type="CommandExecution", id=key, exit_code=code)
    )


class CodexTests(unittest.TestCase):
    def test_parallel_returns_and_mirrors(self):
        trace = CODEX.analyze_decisions(
            [
                msg("task_started", turn_id="t"),
                event("response_item", "message", role="user", content="private"),
                event("response_item", "reasoning"),
                call(),
                call("b", cmd="pytest -q"),
                completion("unrelated", 5),
                completion("b", 1),
                result("b"),
                result(),
                msg("agent_message"),
                event("response_item", "message", role="assistant"),
                msg("task_complete", turn_id="t"),
            ]
        )
        a, b, final = trace["transitions"]
        self.assertEqual([a["seq"], b["seq"], final["seq"]], [3, 4, 10])
        self.assertEqual(
            [a["observation"][0]["seq"], b["observation"][0]["seq"]], [8, 7]
        )
        self.assertNotIn("shell", a["observation"][0])
        self.assertEqual(b["observation"][0]["shell"]["exit_code"], 1)
        self.assertEqual(evaluate(trace)["counts"]["anomalies"], 1)
        self.assertEqual(final["done"], "completed")
        self.assertEqual(trace["task_outcome"], "unknown")
        self.assertNotIn("private", json.dumps(trace))
        self.assertNotIn("private", session_report(trace))
        self.assertIn("已匹配 2 条返回", session_report(trace))
        self.assertIn("可核对 1 个命令退出码", session_report(trace))
        self.assertEqual(
            a["action"]["requests"][0]["semantics"]["action_types"], ["inspect"]
        )
        self.assertEqual(
            b["action"]["requests"][0]["semantics"]["action_types"], ["verify"]
        )
        for row in (a, b):
            self.assertIsNone(row["next_state"])
            self.assertIsNone(row["reward"])
            self.assertEqual(check_execution(row), ["incomplete_execution"])
            self.assertFalse(row["state"]["training_eligible"])

    def test_custom_code_is_opaque(self):
        trace = CODEX.analyze_decisions(
            [
                event(
                    "response_item",
                    "custom_tool_call",
                    call_id="a",
                    name="exec",
                    input="pytest private",
                ),
                completion("a", 1),
                event(
                    "response_item", "custom_tool_call_output", call_id="a", output=[]
                ),
            ]
        )
        row = trace["transitions"][0]
        self.assertEqual(
            row["action"]["requests"][0]["semantics"]["operation"], "unknown"
        )
        self.assertIsNone(row["action"]["requests"][0]["arguments_valid_json"])
        self.assertEqual(evaluate(trace)["process"], [])
        self.assertNotIn("shell", row["observation"][0])
        self.assertEqual(row["observation"][0]["status"], "result_only")
        self.assertNotIn("private", str(trace))

    def test_reused_ids_and_aborted_turn(self):
        trace = CODEX.analyze_decisions(
            [
                msg("task_started"),
                call(),
                msg("turn_aborted"),
                msg("task_started"),
                call(),
                result(),
                call(),
                result(),
            ]
        )
        first, second, third = trace["transitions"]
        self.assertEqual(first["done"], "truncated")
        self.assertEqual(first["observation"][0]["status"], "no_start_record")
        self.assertEqual(
            [r["metadata"]["turn"] for r in (first, second, third)], [1, 2, 2]
        )
        self.assertEqual([r["observation"][0]["seq"] for r in (second, third)], [5, 7])

    def test_no_pairing_across_a_cut(self):
        for boundary in (
            event("compacted", "summary"),
            msg("thread_rolled_back"),
            msg("task_started"),
        ):
            trace = CODEX.analyze_decisions([call(), boundary, result()])
            self.assertEqual(trace["counts"]["unmatched"], 1)
            self.assertIsNone(trace["transitions"][0]["observation"][0]["seq"])

    def test_invalid_records_fail_closed(self):
        for lines in (
            [],
            ["{}"],
            ["{bad json"],
            [call(), call()],
            [
                call(),
                event(
                    "response_item", "custom_tool_call_output", call_id="a", output=""
                ),
            ],
            [
                msg("task_started", turn_id="a"),
                call(),
                msg("task_complete", turn_id="b"),
            ],
        ):
            with self.assertRaises(ValueError):
                CODEX.analyze_decisions(lines)

    def test_exit_evidence_is_bound_to_the_envelope(self):
        header = (
            "Chunk ID: ab0123\nWall time: 0.1001 seconds\n"
            "Process exited with code 2\nOriginal token count: 12\nOutput:\n"
        )

        def view(name, text, *extra):
            trace = CODEX.analyze_decisions(
                [
                    call(name=name),
                    *extra,
                    event(
                        "response_item",
                        "function_call_output",
                        call_id="a",
                        output=text,
                    ),
                ]
            )
            self.assertEqual(evaluate(trace)["process"], [])
            return trace["transitions"][0]["observation"][0].get("shell")

        self.assertEqual(view("exec_command", header)["exit_code"], 2)
        self.assertEqual(view("write_stdin", header)["source"], "codex_output_header")
        self.assertEqual(
            view("exec_command", header, completion("a", 2))["source"], "codex_command"
        )
        self.assertIsNone(view("exec_command", header, completion("a", 0)))
        self.assertIsNone(view("exec_command", "stdout\n" + header))
        self.assertIsNone(
            view(
                "exec_command",
                header.replace("exited with code", "running with session ID"),
            )
        )
        self.assertIsNone(view("other", header))

    def test_late_end_cannot_close_new_turn(self):
        report = CODEX.analyze_decisions(
            [
                msg("task_started", turn_id="old"),
                msg("task_started", turn_id="new"),
                call(),
                msg("task_complete", turn_id="old"),
                result(),
                msg("turn_aborted", turn_id="new"),
            ]
        )
        row = report["transitions"][0]
        self.assertEqual(row["done"], "truncated")
        self.assertEqual(row["observation"][0]["seq"], 4)

    def test_missing_id_cannot_claim_pending_request(self):
        report = CODEX.analyze_decisions([call(), result(""), result()])
        self.assertEqual(report["counts"]["unmatched"], 1)
        self.assertEqual(report["transitions"][0]["observation"][0]["seq"], 2)

    def test_invalid_function_json_still_counts(self):
        trace = CODEX.analyze_decisions(
            [
                event(
                    "response_item",
                    "function_call",
                    call_id="a",
                    name="exec_command",
                    arguments="{",
                ),
                result(),
            ]
        )
        self.assertEqual(evaluate(trace)["process"][0]["value"], -1)

    def test_review_order_is_not_model_visibility(self):
        trace = CODEX.analyze_decisions(
            [
                call(),
                call("b"),
                result("b"),
                result(),
                call("c", cmd="pwd"),
                result("c"),
                call("d"),
                result("d"),
            ]
        )
        review = trace["path_analysis"]["review"]
        self.assertEqual(
            [
                (e["request_seq"], e["result_seq"], e["first_later_output_seq"])
                for e in review["observed_order"]
            ],
            [(0, 3, 4), (1, 2, 4), (4, 5, 6)],
        )
        self.assertEqual(len(review["hypotheses"]), 1)
        candidate = review["hypotheses"][0]
        self.assertEqual(
            (candidate["from_result_seq"], candidate["to_decision_seq"]), (2, 6)
        )
        self.assertTrue(
            all(
                r["next_state"] is None
                and r["reward"] is None
                and not r["state"]["training_eligible"]
                for r in trace["transitions"]
            )
        )
        self.assertEqual(assign_credit(trace, [])["windows"], [])
        self.assertEqual(evaluate(trace)["process"], [])
        self.assertNotIn("private", json.dumps(trace))

    def test_review_breaks_at_gaps(self):
        for cut in [
            msg("task_started"),
            msg("thread_rolled_back"),
            event("compacted", "summary"),
            event("response_item", "web_search_call"),
            event("response_item", "message", role="user"),
            event("response_item", "message", role="assistant", status="interrupted"),
            result("orphan"),
        ]:
            with self.subTest(cut=cut):
                trace = CODEX.analyze_decisions(
                    [call(), result(), cut, call(), result()]
                )
                self.assertEqual(
                    trace["path_analysis"]["review"],
                    {"observed_order": [], "hypotheses": []},
                )

    def test_review_after_error_distinguishes_repeat_and_order(self):
        for args, expected in [
            ({}, "是否为重试待核对"),
            ({"cmd": "cat private.txt", "workdir": "other"}, "是否相关未知"),
        ]:
            trace = CODEX.analyze_decisions(
                [
                    call(),
                    completion("a", 1),
                    result(),
                    event("response_item", "message", role="assistant"),
                    call("b", **args),
                    result("b"),
                ]
            )
            report = session_report(trace)
            self.assertIn(expected, report)
            self.assertNotIn("private", report)
            self.assertEqual(evaluate(trace)["process"], [])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.jsonl"
            path.write_text(call() + "\n" + result() + "\n", encoding="utf-8")

            def run(module, *args):
                return subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        module,
                        "--runtime",
                        "codex",
                        str(path),
                        *args,
                    ],
                    capture_output=True,
                )

            self.assertIn("Codex", run("sievol.report").stdout.decode())
            for flag in ("--decisions", "--evaluate", "--bad-cases"):
                response = run("sievol", flag)
                self.assertEqual(response.returncode, 0, response.stderr)
                self.assertNotIn(b"private", response.stdout)
                self.assertTrue(json.loads(response.stdout))
            for flag in ("--context", "--sft-candidates", "--sft-split", "--audit"):
                self.assertEqual(run("sievol", flag).returncode, 2)
