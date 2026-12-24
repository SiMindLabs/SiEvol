import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from sievol.analysis import delayed_rechecks, inspection_findings
from sievol.dsh import analyze_decisions
from sievol.report import batch_report, session_report, single_report

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests/fixtures"


def events(name):
    folder = {"recovery": ROOT / "examples", "context": ROOT / "examples/sft"}.get(
        name, EXAMPLES
    )
    return (folder / (name + ".jsonl")).read_text().splitlines()


class ReportTests(unittest.TestCase):
    def test_basic_report_does_not_require_context_replay(self):
        lines = events("recovery")
        with (
            patch("sievol.report._load_engine", return_value=None),
            patch("sievol.report.analyze_context") as replay,
        ):
            self.assertEqual(
                single_report(iter(lines)), session_report(analyze_decisions(lines))
            )
            replay.assert_not_called()

    def test_optional_failure_uses_same_input_without_diagnostics(self):
        lines = events("recovery")
        with patch("sievol.report._load_engine", side_effect=ImportError("secret")):
            fallback = single_report(iter(lines))
        self.assertIn("增强分析不可用", fallback)
        self.assertNotIn("secret", fallback)
        with (
            patch("sievol.report._load_engine") as load,
            patch("sievol.report.analyze_context") as replay,
        ):
            replay.return_value = dict(analyze_decisions(lines), context_replayed=True)
            load.return_value.analyze.return_value = [(6, 21, "secret")]
            self.assertEqual(single_report(iter(lines)), fallback)
            replay.side_effect = ValueError("secret")
            self.assertEqual(single_report(iter(lines)), fallback)
            with self.assertRaises(ValueError):
                single_report(["bad input"])

    def test_both_review_paths_are_independent(self):
        lines = events("recovery")
        trace = analyze_decisions(lines)
        with (
            patch("sievol.report._load_engine") as load,
            patch("sievol.report.analyze_context", side_effect=ValueError("private")),
        ):
            engine = load.return_value
            engine.API_VERSION = 2
            engine.inspect_requests.return_value = [(6, 16, 21)]
            text = single_report(iter(lines))
            self.assertIn("4 → 14 → 19", text)
            self.assertNotIn("private", text)
            engine.analyze.assert_not_called()
        data = inspection_findings(trace, [(6, 16, 21)])
        self.assertFalse(data["training_eligible"])
        self.assertEqual(data["trace_id"], trace["trace_id"])
        for bad in (
            [(6, 16, 21)] * 2,
            [(6, 16, 22)],
            [(6, 21, 21)],
            [(6, True, 21)],
            [(6, "private", 21)],
        ):
            with self.assertRaises(ValueError):
                inspection_findings(trace, bad)

    def test_delayed_recheck_contract_rejects_invalid_coordinates_and_labels(self):
        report = analyze_decisions(events("recovery"))
        record = (6, 21, "test_failed_to_passed")
        with self.assertRaises(ValueError):
            delayed_rechecks(report, [record])
        report["context_replayed"] = True
        output = delayed_rechecks(report, [record])
        self.assertFalse(output["training_eligible"])
        self.assertEqual(
            output["findings"],
            [
                dict(
                    kind="delayed_recheck",
                    decision_seq=4,
                    recheck_seq=19,
                    evidence=[6, 21],
                    outcome="test_failed_to_passed",
                )
            ],
        )
        for bad in (
            [record, record],
            [(6, 11, "unknown")],
            [(6, 21, "anomaly_observed")],
            [(6, 99, "unknown")],
            [(6, 21, "secret")],
        ):
            with self.assertRaises(ValueError):
                delayed_rechecks(report, bad)
        report["transitions"][1]["next_state"] = None
        with self.assertRaises(ValueError):
            delayed_rechecks(report, [record])

    def test_cli_recheck_uses_decision_seqs_without_body_or_assumed_success(self):
        result = subprocess.run(
            [sys.executable, "-m", "sievol.report", "examples/recovery.jsonl"],
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
        text = result.stdout
        self.assertIn("1 次决策出现异常信号", text)
        self.assertIn("4 非零退出、测试失败 → 9 检查 → 14 修改 → 19 复测", text)
        self.assertIn("复测摘要显示通过", text)
        for token in (
            "pytest",
            "Inspect",
            "任务成功",
            "sha256:",
            "private",
            "/example",
        ):
            self.assertNotIn(token, text)

    def test_repeated_error_and_readback_are_distinct(self):
        text = session_report(analyze_decisions(events("semantics")))
        self.assertIn("3 → 8 重试", text)
        self.assertIn("8 工具报错 → 13 尝试恢复 → 18 回读", text)
        self.assertEqual(text.count("回读文本一致"), 1)

    def test_plugin_distinguishes_parallel_requests_from_decisions(self):
        report = single_report(events("decisions"), plugin=True)
        self.assertIn("共 2 次决策，其中 1 次请求工具", report)
        self.assertIn("2 个工具请求，已匹配 2 条返回", report)
        self.assertIn("/sievol check", report)
        self.assertNotIn("/sievol check", single_report(events("decisions")))

    def test_parallel_failures_count_once_and_no_link_over_gap(self):
        rows = [json.loads(line) for line in events("decisions")]
        rows[4]["data"]["message"]["isError"] = True
        rows[-1]["seq"] += 1
        text = session_report(analyze_decisions(map(json.dumps, rows)))
        self.assertIn("1 次决策出现异常信号，其中 0 次可定位", text)
        self.assertIn("未关联到连续的下一步", text)
        self.assertNotIn("→", text)

    def test_no_decision_for_unmatched_execution(self):
        text = session_report(analyze_decisions(events("synthetic")))
        self.assertIn("共 0 次决策", text)
        self.assertIn("3 次执行未配对", text)
        self.assertNotIn("## 决策路径", text)


class BatchReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.batch = Path(tmp.name) / "sessions"
        self.snapshot = Path(tmp.name) / "snapshot"
        self.batch.mkdir()
        self.snapshot.mkdir()

    def add(self, name, outcome, source):
        raw = ("\n".join(events(source)) + "\n").encode()
        for folder in (self.batch, self.snapshot):
            (folder / (name + ".jsonl")).write_bytes(raw)
        (self.snapshot / (name + ".txt")).write_text(str(outcome))

    def test_anomalies_and_outcomes_are_independent(self):
        self.add("secret-positive", 1, "trajectory")
        self.add("secret-negative", 0, "context")
        self.add("secret-recovery", 1, "recovery")
        text = batch_report(self.batch, self.snapshot)
        self.assertIn("| 出现异常 | 0 | 0 | 1 |", text)
        self.assertIn("| 未观察到异常 | 1 | 0 | 1 |", text)
        self.assertIn("复测摘要显示通过 · 1", text)
        self.assertNotIn("secret", text)
        self.assertNotIn("private", text)
        self.assertIn("任务结局未知", batch_report(self.batch))

    def test_verified_success_despite_tool_error(self):
        self.add("one", 1, "trajectory")
        for folder in (self.batch, self.snapshot):
            path = folder / "one.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[6]["data"]["message"]["isError"] = True
            path.write_text("\n".join(map(json.dumps, rows)))
        self.assertIn(
            "| 出现异常 | 1 | 0 | 0 |", batch_report(self.batch, self.snapshot)
        )

    def test_empty_duplicate_and_mismatched_sources(self):
        with self.assertRaisesRegex(ValueError, "no JSONL"):
            batch_report(self.batch)
        self.add("one", 0, "trajectory")
        (self.snapshot / "one.jsonl").write_text("unrelated")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            batch_report(self.batch, self.snapshot)
        self.add("two", 0, "trajectory")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            batch_report(self.batch)
