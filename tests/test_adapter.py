"""Runtime-independent reconstruction with a synthetic, non-DSH event stream."""

import hashlib
import io
import unittest
from unittest.mock import patch

from sievol.adapter import TraceAdapter
from sievol.decision import Decision, Request, StateRef
from sievol.report import _review_lines, session_report, single_report
from sievol.analysis import interval_findings
from sievol.shell import bash_intent, bash_match
from sievol.shell_result import ShellResult
from sievol.trace import ToolAction, ToolObservation


def decode(lines):
    for i, line in enumerate(lines):
        command, outcome = line.strip().split("|")
        key = bash_match({"cmd": command}, command_field="cmd")
        req = Request(
            0,
            "call",
            "run_command",
            True,
            bash_intent(command),
            key,
            input_key=key.arguments,
        )
        seq = 4 * i + 1
        yield Decision(seq, 1, i, StateRef(seq - 1), (req,), False)
        yield ToolAction(
            seq + 1, 1, i, req.call_id, req.name, True, key, input_key=key.arguments
        )
        evidence = dict(
            source="demo",
            exit_code=int(outcome == "failed"),
            test_summary=outcome,
            timeout_hint=False,
            clipped_hint=False,
        )
        yield ToolObservation(
            seq + 2,
            1,
            i,
            req.call_id,
            "no_error_reported",
            shell=ShellResult(evidence, None),
        )


def snapshot():
    return dict(
        before_seq=1,
        messages=[dict(seq=0, role="user")],
        header_seq=None,
        tools_ref=None,
        tool_scope="unknown",
        tool_count=None,
        snapshot_ref="demo",
        declared_tool_indices=[None],
    )


class AdapterTests(unittest.TestCase):
    def test_recovery_uses_shell_evidence_not_tool_name(self):
        adapter = TraceAdapter("demo", decode)
        lines = ["pytest -q|failed", "cat file|unknown", "pytest -q|passed"]
        trace = adapter.analyze_decisions(lines)
        self.assertEqual(trace["source"], "demo")
        (chain,) = trace["path_analysis"]["shell_chains"]
        self.assertEqual(
            [f["kind"] for f in chain["followups"]], ["inspection", "test_recheck"]
        )
        self.assertEqual(chain["outcome"], "recheck_passed")
        self.assertNotIn("dsh.", str(trace))
        self.assertEqual(
            trace["transitions"][0]["action"]["requests"][0]["name"], "run_command"
        )
        with patch("sievol.report._load_engine") as engine:
            engine.return_value.API_VERSION = 1
            self.assertEqual(
                session_report(trace), single_report(lines, adapter=adapter)
            )
            engine.return_value.analyze.assert_not_called()
            engine.return_value.inspect_requests.assert_not_called()

    @staticmethod
    def _review_adapter():
        def replay(text, **options):
            assert options["verify_source"]
            return [
                dict(
                    snapshot(),
                    before_seq=4 * i + 1,
                    header_seq=0,
                    tools_ref="demo",
                    tool_count=1,
                    tool_scope="static",
                    declared_tool_indices=[0],
                    messages=[dict(seq=0, role="user")]
                    + [dict(seq=4 * j + 3, role="tool") for j in range(i)],
                )
                for i in range(3)
            ]

        return TraceAdapter("demo", decode, replay=replay)

    def test_interval_goals_keep_source_and_window(self):
        lines = ["pytest -q|failed", "cat private_path|unknown", "pytest -q|passed"]
        trace = self._review_adapter().analyze_context(lines, verify_source=True)
        trace["path_analysis"]["goal_progress"] = [
            dict(source="runtime", from_seq=3, to_seq=7, newly_completed=1, reopened=0),
            dict(source="agent", from_seq=5, to_seq=9, newly_completed=0, reopened=2),
            dict(source="agent", from_seq=1, to_seq=13, newly_completed=3, reopened=0),
        ]
        items = interval_findings(trace, [(3, 11, None)])["findings"]
        text = _review_lines(trace, items, [])[3, 11]
        self.assertIn("决策 1 → 5，运行时记录的目标标记新增完成 1 项", text)
        self.assertIn(
            "决策 5 → 9，Agent 自报的目标标记新增完成 0 项，重新打开 2 项", text
        )
        self.assertNotIn("新增完成 3 项", text)
        self.assertIn("独立验收", text)

    def test_interval_review_checks_the_pair_and_never_echoes_diagnostics(self):
        lines = ["pytest -q|failed", "cat private_path|unknown", "pytest -q|passed"]
        adapter = self._review_adapter()
        with patch("sievol.report._load_engine") as load:
            engine = load.return_value
            engine.API_VERSION = 4
            engine.inspect_requests.return_value = []
            engine.review_intervals.return_value = [(3, 11, None)]
            text = single_report(iter(lines), adapter=adapter)
            self.assertIn("1 → 9 同参复查。测试摘要由失败转为通过", text)
            self.assertIn("仅比较返回 3 和 11。中间经过 5（检查）", text)
            self.assertNotIn("private_path", text)
            engine.analyze.assert_not_called()
            engine.review_intervals.return_value = [(3, 11, "ambiguous_siblings")]
            text = single_report(iter(lines), adapter=adapter)
            self.assertIn("返回 3 和 11 暂不能核实。同一步中有无法区分的相同请求", text)
            self.assertNotIn("测试摘要由失败转为通过", text)
            for invalid in (
                [],
                [(3, 11, "private")],
                [(3, 7, None)],
                [(3, 11, None)] * 2,
                [(True, 11, None)],
            ):
                engine.review_intervals.return_value = invalid
                text = single_report(iter(lines), adapter=adapter)
                self.assertIn("增强分析不可用", text)
                self.assertNotIn("private", text)
            engine.review_intervals.reset_mock()
            text = single_report(iter(lines), adapter=TraceAdapter("demo", decode))
            engine.review_intervals.assert_not_called()
            self.assertIn("缺少上下文回放", text)

    def test_combined_review_preserves_gaps_and_never_accepts_private_text(self):
        lines = ["pytest -q|failed", "touch private_path|unknown", "pytest -q|passed"]
        adapter = self._review_adapter()
        with patch("sievol.report._load_engine") as load:
            engine = load.return_value
            engine.API_VERSION = 5
            engine.review_intervals.return_value = [(3, 11, None)]
            engine.review_changes.return_value = [(3, 7, 11)]
            text = single_report(lines, adapter=adapter)
            self.assertEqual(text.count("1 → 9 同参复查"), 1)
            self.assertEqual(text.count("由失败转为通过"), 1)
            self.assertNotIn("复测摘要显示通过", text)
            self.assertNotIn("1 → 9 相同请求", text)
            self.assertNotIn("private", text)
            self.assertIn("复查时的上下文包含原异常", text)
            self.assertIn("决策 5 的修改请求（块 0，返回 7）", text)
            engine.review_intervals.return_value = [(3, 11, "hidden_anchor")]
            text = single_report(lines, adapter=adapter)
            self.assertIn("后续上下文中缺少最初的异常返回", text)
            self.assertNotIn("复查时的上下文包含原异常", text)
            self.assertNotIn("请复核决策", text)
            self.assertNotIn("复测摘要显示通过", text)
            engine.review_intervals.return_value = [(3, 11, None)]
            for bad in (
                [(3, "private", 11)],
                [(3, "multiple_changes", 99)],
                [(3, 7, 11), (3, "uncertain_execution", 11)],
            ):
                engine.review_changes.return_value = bad
                text = single_report(lines, adapter=adapter)
                self.assertIn("增强分析不可用", text)
                self.assertNotIn("private", text)
                self.assertNotIn("复查时的上下文包含原异常", text)

    def test_normalized_review_passes_only_the_replayed_trajectory(self):
        adapter = self._review_adapter()
        lines = ["pytest -q|failed", "cat private_path|unknown", "pytest -q|passed"]
        with patch("sievol.report._load_engine") as load:
            engine = load.return_value
            engine.API_VERSION = 3
            engine.analyze.return_value = [(3, 11, "test_failed_to_passed")]
            engine.inspect_requests.return_value = []
            text = single_report(iter(lines), adapter=adapter)
            self.assertIn("1 → 9 同参复查", text)
            engine.analyze.assert_called_once()
            (trace,) = engine.analyze.call_args.args
            self.assertTrue(trace["context_replayed"])
            facts = trace["path_analysis"]["executed_requests"]
            self.assertEqual([f["request_ref"] for f in facts], [0, 1, 0])
            self.assertEqual([f["test_comparable"] for f in facts], [True, False, True])
            self.assertNotIn("private_path", str(trace))
            self.assertNotIn("input_key", str(trace))
            engine.analyze.reset_mock()
            single_report(iter(lines), adapter=TraceAdapter("demo", decode))
            engine.analyze.assert_not_called()

    def test_retry_and_test_scope(self):
        trace = TraceAdapter("demo", decode).analyze_decisions(
            ["cat file|failed", "cat file|unknown"]
        )
        self.assertEqual(
            trace["path_analysis"]["shell_chains"][0]["followups"][0]["kind"], "retry"
        )

        def key(folder, count):
            return bash_match(
                {"cmd": f"pytest -q | tail -{count}", "cwd": folder},
                command_field="cmd",
            ).test_key

        self.assertIsNotNone(key("a", 5))
        self.assertEqual(key("a", 5), key("a", 10))
        self.assertNotEqual(key("a", 5), key("b", 5))

    def test_replay_uses_prepared_stream_but_id_binds_original(self):
        view = snapshot()
        seen = io.StringIO()

        def replay(text, **options):
            self.assertEqual(text, "cat file|unknown\n")
            self.assertTrue(options["verify_source"])
            return [dict(view, reward=1, training_eligible=True, completion="future")]

        adapter = TraceAdapter(
            "demo",
            decode,
            prepare=lambda lines: (line.lower() for line in lines),
            replay=replay,
        )
        trace = adapter.analyze_context(
            iter(["CAT FILE|unknown\r\n"]), verify_source=True, replay_input=seen
        )
        self.assertEqual(seen.getvalue(), "cat file|unknown\n")
        self.assertEqual(
            trace["trace_id"],
            "sha256:" + hashlib.sha256(b"CAT FILE|unknown\n").hexdigest(),
        )
        row = trace["transitions"][0]
        self.assertEqual(row["state"]["visibility"], "replayed")
        self.assertFalse(row["state"]["training_eligible"])
        for key in ("completion", "reward", "declared_tool_indices"):
            self.assertNotIn(key, row["state"])

    def test_no_replay_is_explicit(self):
        adapter = TraceAdapter("demo", decode)
        lines = ["cat file|unknown"]
        with self.assertRaisesRegex(ValueError, "unavailable"):
            adapter.analyze_context(lines)
        report = adapter.analyze_for_policy(
            lines, {"rules": [{"evaluator": "objective_alignment"}]}
        )
        self.assertFalse(report["context_replayed"])
        self.assertFalse(report["transitions"][0]["state"]["training_eligible"])

    def test_invalid_snapshots_cannot_fall_back_to_verified(self):
        for views in (
            [],
            [{}],
            [dict(snapshot(), messages=[dict(seq=1, role="user")])],
            [dict(snapshot(), declared_tool_indices=[])],
            [dict(snapshot(), declared_tool_indices=[1], tool_count=1)],
        ):
            with self.subTest(views=views), self.assertRaises(ValueError):
                TraceAdapter(
                    "demo", decode, replay=lambda *a, **kw: views
                ).analyze_context(["cat file|unknown"], report_unavailable=True)


class DelayedFeedbackTests(unittest.TestCase):
    def test_export_with_passive_progress_query(self):
        def export(lines):
            for i, name in enumerate(lines):
                req = Request(
                    0,
                    str(i),
                    name,
                    True,
                    operation_ref="private-job" if i else None,
                    passive_query=i > 0,
                )
                yield Decision(i * 3, 1, i, StateRef(None), (req,), False)
                yield ToolAction(i * 3 + 1, 1, i, str(i), name, True)
                yield ToolObservation(
                    i * 3 + 2,
                    1,
                    i,
                    str(i),
                    "no_error_reported",
                    pending_ref="private-job" if i < 2 else None,
                    terminal=i == 2,
                )

        trace = TraceAdapter("demo", export).analyze_decisions(
            ["export", "progress", "download_status"]
        )
        self.assertEqual(
            trace["path_analysis"]["delayed_results"],
            [dict(pending_result_seq=2, query_result_seqs=[5], terminal_result_seq=8)],
        )
        self.assertNotIn("private-job", str(trace))
        self.assertIn("1 条延迟返回", session_report(trace))
        self.assertTrue(all(row["reward"] is None for row in trace["transitions"]))


class RecallToolTests(unittest.TestCase):
    def test_unavailable_is_not_a_negative_and_scope_is_not_model_input(self):
        from sievol.recall import ExperienceTool
        from sievol.evidence import document_id

        def timeout(*args):
            raise TimeoutError

        log = []
        tool = ExperienceTool(
            lookup=timeout,
            source="model",
            context_id=document_id("context"),
            record=log.append,
        )
        with self.assertRaises(TypeError):
            tool.recall_experience("resource", "change", source="manual")
        with self.assertRaises(ValueError):
            tool.recall_experience("resource", "raw command text")
        self.assertFalse(log)
        result = tool.recall_experience("resource", "change")
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(log[0]["source"], "model")
        self.assertFalse(log[0]["training_eligible"])
