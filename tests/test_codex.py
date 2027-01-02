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
from sievol.report import session_report, single_report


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
    def test_path_pages_use_event_numbers_including_zero(self):
        lines = [line for i in range(41) for line in (call(str(i)), result(str(i)))]
        pages = [
            single_report(lines, adapter=CODEX, path=True, page=p) for p in (1, 2, 3)
        ]
        numbers = [
            int(line.split()[1])
            for text in pages
            for line in text.splitlines()
            if line.startswith("- ")
        ]
        self.assertEqual(numbers, list(range(0, 82, 2)))
        self.assertIn("--path --page 3", pages[1])
        self.assertIn(
            "--path --page 2", single_report(lines, adapter=CODEX, decision=40)
        )
        self.assertNotIn("private", "".join(pages))

    def test_proposal_identity_precedes_execution(self):
        lines = [
            call(cmd="head /tmp/private.txt"),
            result(),
            call("b", cmd="tail /tmp/private.txt"),
        ]
        trace = CODEX.analyze_decisions(lines)

        def refs(t):
            return [r["evidence"]["request_refs"][0] for r in t["transitions"]]

        before, after = refs(trace)
        self.assertIsNotNone(before["target_ref"])
        self.assertEqual(before["target_ref"], after["target_ref"])
        self.assertNotEqual(before["method_ref"], after["method_ref"])
        self.assertNotEqual(before["input_ref"], after["input_ref"])
        self.assertEqual(
            refs(trace), refs(CODEX.analyze_decisions(lines + [result("b")]))
        )
        self.assertEqual(trace["path_analysis"]["executed_requests"], [])
        self.assertNotIn("private", json.dumps(refs(trace)))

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


class DelayedFeedbackTests(unittest.TestCase):
    @staticmethod
    def output(key, handle=None):
        status = f"running with session ID {handle}" if handle else "exited with code 1"
        return event(
            "response_item",
            "function_call_output",
            call_id=key,
            output=f"Chunk ID: abcdef\nWall time: 1 seconds\nProcess {status}\nOriginal token count: 1\nOutput:\nprivate",
        )

    def test_delayed_return_is_review_only(self):
        from sievol.bad_cases import bad_cases

        trace = CODEX.analyze_decisions(
            [
                call(),
                self.output("a", 987654),
                call("b", "write_stdin", session_id=987654, chars=""),
                self.output("b", 987654),
                call("c", "write_stdin", session_id=987654, chars=""),
                self.output("c"),
                event("response_item", "message", role="assistant"),
            ]
        )
        (case,) = bad_cases(trace)["cases"]
        self.assertEqual(case["scope"], "delayed_result")
        self.assertEqual(
            (
                case["pending_result_seq"],
                case["result_seq"],
                case["first_later_output_seq"],
            ),
            (1, 5, 6),
        )
        self.assertEqual(case["reported_cause"], "unknown")
        self.assertEqual(case["followup_result_seqs"], [])
        self.assertIn("0 发起 → 4 查询", session_report(trace))
        from sievol.decision_view import decision_view

        detail = decision_view(trace, 0, None)
        self.assertIn("决策 4 查询到最终返回", detail)
        self.assertIn("非零退出", detail)
        self.assertNotIn("987654", detail)
        self.assertNotIn("987654", json.dumps(trace))
        self.assertEqual(assign_credit(trace, [])["windows"], [])
        self.assertEqual(evaluate(trace)["process"], [])

    def test_ambiguous_lifecycles_are_not_joined(self):
        poll = call("b", "write_stdin", session_id=12, chars="")
        for middle in (
            [call("i", "write_stdin", session_id=12, chars="x"), self.output("i", 12)],
            [call("i", "write_stdin", session_id=12, chars=""), self.output("i", 13)],
            [call("i", "write_stdin", session_id=12, chars="")],
            [call("i"), self.output("i", 12)],
            [msg("task_started", turn_id="new")],
            [event("response_item", "message", role="user")],
            [call("i", "write_stdin", session_id=12, chars=""), result("i")],
            [call("i", "write_stdin", session_id=12, chars=""), self.output("i")],
        ):
            with self.subTest(middle=middle):
                trace = CODEX.analyze_decisions(
                    [call(), self.output("a", 12), *middle, poll, self.output("b")]
                )
                self.assertEqual(trace["path_analysis"]["delayed_results"], [])


class GoalProgressTests(unittest.TestCase):
    @staticmethod
    def plan(key, a, b, names=("private-one", "private-two")):
        return [
            call(
                key,
                "update_plan",
                plan=[
                    dict(step=name, status=status)
                    for name, status in zip(names, (a, b))
                ],
            ),
            result(key),
        ]

    def test_comparable_declarations_are_not_acceptance(self):
        trace = CODEX.analyze_decisions(
            [
                *self.plan("a", "pending", "pending"),
                *self.plan("b", "in_progress", "pending"),
                *self.plan("c", "completed", "pending"),
                *self.plan("d", "pending", "completed"),
                *self.plan("e", "pending", "pending"),
            ]
        )
        records = trace["path_analysis"]["goal_progress"]
        self.assertEqual(
            [r["direction"] for r in records],
            ["unchanged", "progress", "mixed", "regression"],
        )
        self.assertEqual(
            records[2],
            dict(
                source="agent",
                from_seq=4,
                to_seq=6,
                direction="mixed",
                newly_completed=1,
                reopened=1,
            ),
        )
        self.assertEqual(trace["task_outcome"], "unknown")
        self.assertNotIn("private", json.dumps(trace))
        self.assertIn("Agent 自报", session_report(trace))
        from sievol.decision_view import decision_view

        detail = decision_view(trace, 6, None)
        self.assertIn("新增完成 1 项，重新打开 1 项", detail)
        self.assertNotIn("private", detail)
        self.assertFalse(
            any(
                r["reward"] or r["state"]["training_eligible"]
                for r in trace["transitions"]
            )
        )
        self.assertEqual(assign_credit(trace, [])["windows"], [])

    def test_no_comparison_across_scope_change_gap_or_invalid_update(self):
        for middle in (
            self.plan("b", "pending", "pending", ("private-two", "private-one")),
            self.plan("b", "completed", "pending", ("x", "x")),
            self.plan("b", "bad", "completed"),
            [event("response_item", "message", role="user")],
            [msg("task_started", turn_id="t")],
            [call("b", "update_plan", plan=[]), result("b")],
            [
                event(
                    "response_item",
                    "function_call",
                    call_id="b",
                    name="update_plan",
                    arguments="{",
                ),
                result("b"),
            ],
        ):
            with self.subTest(middle=middle):
                trace = CODEX.analyze_decisions(
                    [
                        *self.plan("a", "pending", "pending"),
                        *middle,
                        *self.plan("c", "completed", "completed"),
                    ]
                )
                self.assertEqual(trace["path_analysis"]["goal_progress"], [])


class AnomalyRecheckTests(unittest.TestCase):
    def test_delayed_outcomes_bind_to_original_requests(self):
        from sievol.bad_cases import bad_cases

        output = DelayedFeedbackTests.output
        trace = CODEX.analyze_decisions(
            [
                call(),
                output("a", 123456),
                call("p", "write_stdin", session_id=123456, chars=""),
                output("p"),
                call("inspect", cmd="pwd"),
                result("inspect"),
                call("b"),
                output("b", 654321),
                call("q", "write_stdin", session_id=654321, chars=""),
                output("q").replace("exited with code 1", "exited with code 0"),
            ]
        )
        (check,) = trace["path_analysis"]["anomaly_rechecks"]
        self.assertEqual(
            check,
            dict(
                from_decision_seq=0,
                from_result_seq=3,
                to_decision_seq=6,
                to_result_seq=9,
                intervening_outputs=1,
                signal_changes={"nonzero_exit": "cleared"},
                new_signals=[],
            ),
        )
        (case,) = bad_cases(trace)["cases"]
        self.assertEqual(case["anomaly_recheck"], check)
        self.assertEqual(case["reported_cause"], "unknown")
        self.assertEqual(case["recovery_attempts"], [])
        self.assertIn("非零退出未再出现", session_report(trace))
        from sievol.decision_view import decision_view

        for seq in (0, 2, 6, 8):
            detail = decision_view(trace, seq, None, plugin=True)
            self.assertIn("决策 0 → 6 同参复查（返回 3、9）", detail)
            self.assertNotIn("654321", detail)
            self.assertNotIn("private", detail)
        self.assertNotIn("123456", json.dumps(trace))
        self.assertNotIn("private", json.dumps(trace))
        self.assertEqual(assign_credit(trace, [])["windows"], [])
        self.assertEqual(evaluate(trace)["process"], [])

    def test_optional_inspection_uses_only_normalized_trace(self):
        from unittest.mock import patch

        lines = [
            call(),
            completion("a", 1),
            result(),
            call("edit", cmd="touch marker"),
            result("edit"),
            call("b"),
            completion("b", 0),
            result("b"),
        ]
        with (
            patch("sievol.report._load_engine") as load,
            patch("sievol.report.analyze_context") as replay,
        ):
            engine = load.return_value
            engine.API_VERSION = 2
            engine.inspect_requests.return_value = [(2, 4, 7)]
            report = single_report(iter(lines), adapter=CODEX, plugin=True)
            self.assertIn("请复核决策 3 的修改请求（块 0，返回 4）", report)
            self.assertIn("不支持样本准入", report)
            self.assertNotIn("private", str(engine.inspect_requests.call_args))
            replay.assert_not_called()
            engine.analyze.assert_not_called()
            engine.inspect_requests.return_value = [(2, "private", 7)]
            report = single_report(iter(lines), adapter=CODEX)
            self.assertIn("增强分析不可用", report)
            self.assertNotIn("private", report)
            engine.API_VERSION = 1
            self.assertEqual(
                single_report(iter(lines), adapter=CODEX),
                session_report(CODEX.analyze_decisions(lines)),
            )

    def test_never_skip_uncertain_repeat(self):
        trace = CODEX.analyze_decisions(
            [
                call(),
                completion("a", 2),
                result(),
                call("b"),
                result("b"),
                call("c"),
                completion("c", 0),
                result("c"),
            ]
        )
        (item,) = trace["path_analysis"]["anomaly_rechecks"]
        self.assertEqual(item["signal_changes"], {"nonzero_exit": "unknown"})
        self.assertEqual(item["to_decision_seq"], 3)
        summary = session_report(trace)
        self.assertIn("0 → 3 相同请求，复查缺少退出码", summary)
        self.assertNotIn("非零退出未再出现", summary)

    def test_no_recheck_across_gaps_or_overlaps(self):
        for gap in (
            [call("missing")],
            [event("response_item", "message", role="user")],
            [event("response_item", "message", role="assistant", status="interrupted")],
            [msg("task_started", turn_id="other")],
            [
                event(
                    "response_item",
                    "function_call",
                    call_id="bad",
                    name="exec_command",
                    arguments="{",
                ),
                result("bad"),
            ],
            [result("orphan")],
        ):
            with self.subTest(gap=gap):
                t = CODEX.analyze_decisions(
                    [
                        call(),
                        completion("a", 2),
                        result(),
                        *gap,
                        call("b"),
                        completion("b", 0),
                        result("b"),
                    ]
                )
                self.assertEqual(t["path_analysis"]["anomaly_rechecks"], [])
        t = CODEX.analyze_decisions(
            [
                call(),
                call("b"),
                completion("a", 1),
                result(),
                completion("b", 0),
                result("b"),
            ]
        )
        self.assertEqual(t["path_analysis"]["anomaly_rechecks"], [])


class RecheckTests(unittest.TestCase):
    def rechecks(
        self,
        cmd="uv run pytest -q",
        *,
        path="app/private.py",
        status="completed",
        summary="2 passed",
        code=0,
        late=False,
    ):
        from sievol.codex_rechecks import read_rechecks

        def report(key, text):
            return event(
                "response_item",
                "function_call_output",
                call_id=key,
                output=text + " in 0.1s",
            )

        change = msg(
            "item_completed",
            item=dict(
                type="FileChange",
                id="p",
                status=status,
                changes={
                    path: dict(
                        type="update",
                        unified_diff="-return private\n+if private: return 2",
                    )
                },
            ),
        )
        lines = [
            call("a", cmd=cmd),
            completion("a", 1),
            report("a", "E   KeyError: private\n1 failed, 1 passed"),
            event(
                "response_item",
                "custom_tool_call",
                call_id="p",
                name="apply_patch",
                input="private",
            ),
            event("response_item", "custom_tool_call_output", call_id="p", output="ok"),
            call("b", cmd=cmd),
            completion("b", code),
            report("b", summary),
        ]
        lines.insert(len(lines) if late else 4, change)
        report = read_rechecks(iter(lines))
        self.assertEqual(CODEX.analyze_decisions(lines)["trace_id"], report.trace_id)
        self.assertNotIn("private", repr(report))
        return report

    def test_recheck_keeps_inputs_separate_from_future_outcome(self):
        for cmd in [
            "uv run pytest -q",
            ".venv/bin/python -m pytest",
            "cd private && pytest",
        ]:
            (good,) = self.rechecks(cmd).observations
            (bad,) = self.rechecks(cmd, code=1, summary="2 failed").observations
            self.assertEqual(good["previous_error"], "keyerror")
            self.assertEqual(good["change_cues"], ["branch", "return"])
            self.assertEqual(good["observed"], "pass")
            self.assertEqual(bad, dict(good, observed="fail"))

    def test_unrelated_or_incomplete_rechecks(self):
        for case in [
            dict(path="tests/test_private.py"),
            dict(status="failed"),
            dict(late=True),
            dict(summary="1 passed"),
            dict(code=1),
            dict(summary="1 failed in 0.2s\n2 passed"),
            dict(cmd="echo pytest"),
            dict(cmd="pytest | tail"),
        ]:
            with self.subTest(case=case):
                self.assertFalse(self.rechecks(**case).observations)
