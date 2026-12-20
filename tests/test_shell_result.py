import json
import unittest
from pathlib import Path

from sievol.dsh import analyze_decisions
from sievol.shell_result import shell_result
from sievol.shell import requests_pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "tests/fixtures/observations.jsonl"


def read(text):
    return shell_result([{"type": "text", "text": text}], test_requested=True)


class ShellResultTests(unittest.TestCase):
    def test_tool_status_and_test_result_are_independent(self):
        report = analyze_decisions(EXAMPLE.read_text().splitlines())
        first, last = report["transitions"]
        obs = first["observation"][0]
        self.assertEqual(obs["status"], "no_error_reported")
        self.assertEqual(obs["shell"]["exit_code"], 1)
        self.assertEqual(obs["shell"]["test_summary"], "failed")
        self.assertEqual(last["observation"][0]["shell"]["test_summary"], "unknown")
        self.assertNotIn("1 failed", json.dumps(report))
        self.assertNotIn("shell", first["state"])
        self.assertIsNone(first["reward"])
        self.assertEqual(report["task_outcome"], "unknown")

    def test_unique_terminal_marker(self):
        for code in [0, 1, 127, 255]:
            self.assertEqual(
                read(f"output\r\n[exit code: {code}]\r\n").evidence["exit_code"], code
            )
        for text in [
            "",
            "ok",
            "[exit code: 1]\nnext",
            "[exit code: 256]",
            "[exit code: 1]\n[exit code: 2]",
            "prefix [exit code: 1]",
        ]:
            self.assertIsNone(read(text).evidence["exit_code"])

    def test_test_summaries(self):
        for text, expected in [
            ("=== 13 passed in 0.03s ===", "passed"),
            ("1 error, 1 passed in 1s", "failed"),
            ("2 skipped in 1s", "unknown"),
            ("2 passed in 1s\n1 failed in 1s", "unknown"),
            ("1 failed in 1s\n[exit code: 0]", "failed"),
            ("<response clipped>\n1 passed in 1s", "unknown"),
            ("Your command timed out after 5 seconds\n1 passed in 1s", "unknown"),
        ]:
            self.assertEqual(read(text).evidence["test_summary"], expected)

    def test_unsupported_results_and_clipping(self):
        for content in (
            None,
            [],
            [{}, {}],
            [{"type": "image", "text": "a"}],
            [{"type": "text", "text": "x" * 1000001}],
        ):
            self.assertIsNone(shell_result(content))
        self.assertTrue(read("<response clipped>...").evidence["clipped_hint"])
        self.assertTrue(
            read("Your command timed out after 10 seconds").evidence["timeout_hint"]
        )

    def test_argv_required(self):
        for text in ["pytest -q", "cd x && python3 -m pytest", "timeout 30 pytest"]:
            self.assertTrue(requests_pytest(text))
        for text in [
            "echo pytest",
            "cat pytest.log",
            "pytest && $(unknown)",
            "python -c 'print(1)'",
        ]:
            self.assertFalse(requests_pytest(text))

    def test_compare_only_matching_unclipped_displays(self):
        events = list(map(json.loads, EXAMPLE.read_text().splitlines()))
        for d in [events[4]["data"]["message"]["content"][0], events[5]["data"]]:
            d["arguments"] = events[10]["data"]["arguments"]
        for text, expected in [
            ("9 passed in 0.12s", "identical"),
            ("private", "different"),
            ("", None),
            ("x\n[exit code: 1]", None),
            ("<response clipped>", None),
        ]:
            events[6]["data"]["message"]["content"][0]["text"] = text
            report = analyze_decisions(map(json.dumps, events))
            (link,) = report["path_analysis"]["file_hint_links"]
            self.assertEqual(link.get("same_request_display"), expected)
            self.assertNotIn("private", json.dumps(report))
            self.assertEqual(report["path_analysis"]["state_changes"], [])
