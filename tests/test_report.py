import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from sievol.dsh import analyze_decisions
from sievol.report import batch_report, session_report

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests/fixtures"


def events(name):
    folder = {"recovery": ROOT / "examples", "context": ROOT / "examples/sft"}.get(
        name, EXAMPLES
    )
    return (folder / (name + ".jsonl")).read_text().splitlines()


class ReportTests(unittest.TestCase):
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
