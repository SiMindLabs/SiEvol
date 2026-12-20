import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.dsh import analyze, analyze_decisions
from sievol.feedback import with_feedback
from sievol.paths import with_dependencies

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests/fixtures"


def fixture(name):
    return (EXAMPLES / name).read_text(encoding="utf-8")


def review(seq, block, verdict, aspect="tool_selection", source="human_review"):
    return dict(
        decision_seq=seq, block=block, aspect=aspect, source=source, verdict=verdict
    )


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.lines = fixture("semantics.jsonl").splitlines()
        self.report = analyze_decisions(self.lines)
        self.document = json.loads(fixture("feedback.json"))

    def test_no_implicit_acceptance_or_blame(self):
        self.assertEqual(self.report["task_outcome"], "unknown")
        self.assertEqual(self.report["feedback"]["task_rule"], "no_checks")
        self.assertEqual(self.report["feedback"]["decision_feedback"], [])
        self.assertIsNone(self.report["feedback"]["feedback_id"])
        self.assertNotIn("feedback", analyze(self.lines))
        with self.assertRaises(ValueError):
            with_feedback(analyze(self.lines), self.document)

    def test_readback_matches_but_acceptance_fails(self):
        original = deepcopy(self.report)
        document = deepcopy(self.document)
        result = with_feedback(self.report, self.document)
        self.assertEqual(original, self.report)
        self.assertEqual(document, self.document)
        self.assertEqual(result["transitions"], original["transitions"])
        self.assertEqual(result["path_analysis"], original["path_analysis"])
        self.assertEqual(
            result["path_analysis"]["recoveries"][-1]["status"], "text_match"
        )
        write = result["transitions"][2]["observation"][0]
        self.assertEqual(write["status"], "no_error_reported")
        self.assertEqual(result["task_outcome"], "failed")
        self.assertEqual(result["feedback"]["task_rule"], "required_check_failed")
        check = document["task_checks"][0]
        for digest in (check["expected"], check["actual"]):
            self.assertNotIn(digest, json.dumps(result))
        (item,) = result["feedback"]["decision_feedback"]
        self.assertEqual((item["decision_seq"], item["verdict"]), (18, "supported"))
        self.assertTrue(all(row["reward"] is None for row in result["transitions"]))

    def test_required_checks_and_unknowns(self):
        for statuses, outcome in [
            ([], "unknown"),
            (["unknown"], "unknown"),
            (["passed", "unknown"], "unknown"),
            (["failed", "unknown"], "failed"),
            (["passed", "failed"], "failed"),
            (["passed", "passed"], "passed"),
        ]:
            with self.subTest(statuses=statuses):
                checks = [
                    {"kind": kind, "status": status}
                    for kind, status in zip(("test_suite", "human_review"), statuses)
                ]
                document = dict(self.document, task_checks=checks, decision_checks=[])
                result = with_feedback(self.report, document)
                self.assertEqual(result["task_outcome"], outcome)
                self.assertEqual(result["feedback"]["decision_feedback"], [])

    def test_missing_artifact_keeps_required_check_open(self):
        self.document["task_checks"][0]["actual"] = None
        self.document["task_checks"].append({"kind": "test_suite", "status": "passed"})
        result = with_feedback(self.report, self.document)
        self.assertEqual(result["task_outcome"], "unknown")
        self.assertEqual(result["feedback"]["task_rule"], "incomplete_checks")

    def test_replacement_and_reproducibility(self):
        first = with_feedback(self.report, self.document)
        reordered = dict(reversed(list(self.document.items())))
        self.assertEqual(first, with_feedback(first, reordered))
        artifact = self.document["task_checks"][0]
        artifact["actual"] = artifact["expected"]
        self.document["decision_checks"].clear()
        second = with_feedback(first, self.document)
        self.assertEqual(first["task_outcome"], "failed")
        self.assertEqual(second["task_outcome"], "passed")
        self.assertNotEqual(
            first["feedback"]["feedback_id"], second["feedback"]["feedback_id"]
        )
        self.assertEqual(second["feedback"]["decision_feedback"], [])
        self.assertEqual(second["transitions"], first["transitions"])

    def test_reviews_target_blocks_not_parallel_result_order(self):
        report = analyze_decisions(fixture("decisions.jsonl").splitlines())
        checks = [
            review(1, 1, "supported"),
            review(1, 2, "contradicted"),
            review(1, 1, "contradicted", "arguments"),
            review(8, None, "supported", "decision"),
        ]
        document = dict(
            self.document,
            trace_id=report["trace_id"],
            task_checks=[],
            decision_checks=checks,
        )
        result = with_feedback(report, document)
        self.assertEqual(result["task_outcome"], "unknown")
        items = result["feedback"]["decision_feedback"]
        self.assertEqual(len(items), len(checks))
        for i, (item, check) in enumerate(zip(items, checks)):
            self.assertEqual(item["evidence"][0]["index"], i)
            for key in ("decision_seq", "block", "aspect", "verdict"):
                self.assertEqual(item[key], check[key])
            self.assertFalse(item["conflict"])

    def test_conflict_is_unknown_even_if_outvoted(self):
        self.document["decision_checks"].extend(
            [
                review(18, 0, "supported"),
                review(18, 0, "contradicted", source="rule"),
                review(13, 0, "unknown", "recovery"),
            ]
        )
        result = with_feedback(self.report, self.document)
        conflict, uncertain = result["feedback"]["decision_feedback"]
        self.assertTrue(conflict["conflict"])
        self.assertEqual(len(conflict["evidence"]), 3)
        self.assertEqual(conflict["verdict"], "unknown")
        self.assertFalse(uncertain["conflict"])
        self.assertEqual(uncertain["verdict"], "unknown")

    def test_dependency_causes_do_not_assign_decision_blame(self):
        dependencies = json.loads(fixture("dependencies.json"))
        dependencies["links"][0]["kind"] = "reported_failure_cause"
        document = dict(self.document, decision_checks=[])
        result = with_feedback(with_dependencies(self.report, dependencies), document)
        self.assertEqual(
            result,
            with_dependencies(with_feedback(self.report, document), dependencies),
        )
        self.assertTrue(result["path_analysis"]["reported_failure_origins"])
        self.assertEqual(result["feedback"]["decision_feedback"], [])

    def test_reject_wrong_trace_and_invalid_evidence(self):
        check = self.document["decision_checks"][0]
        artifact = self.document["task_checks"][0]
        for changes in [
            {"schema": "other"},
            {"trace_id": "other"},
            {"extra": True},
            {"task_checks": None},
            {"decision_checks": {}},
            {"task_checks": [dict(artifact, actual="")]},
            {"task_checks": [dict(artifact, expected=12)]},
            {"task_checks": [{"kind": "test_suite", "status": True}]},
            {
                "task_checks": [
                    {"kind": "human_review", "status": "passed", "text": "private"}
                ]
            },
            {"task_checks": [{"kind": "tool_result", "status": "passed"}]},
            *(
                {"decision_checks": [dict(check, **patch)]}
                for patch in [
                    {"decision_seq": 20},
                    {"decision_seq": 18.0},
                    {"block": 1},
                    {"block": False},
                    {"block": None},
                    {"aspect": "decision"},
                    {"aspect": "other"},
                    {"source": "tool_error"},
                    {"verdict": "positive"},
                    {"text": "private"},
                ]
            ),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                with_feedback(self.report, dict(self.document, **changes))

    def test_interrupted_decision_rejected(self):
        events = list(map(json.loads, self.lines))
        events[18]["data"]["interrupted"] = True
        report = analyze_decisions(map(json.dumps, events))
        with self.assertRaisesRegex(ValueError, "interrupted"):
            with_feedback(report, dict(self.document, trace_id=report["trace_id"]))

    def test_cli_modes_and_duplicate_keys(self):
        def run(path, *options):
            return subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sievol",
                    "tests/fixtures/semantics.jsonl",
                    "--feedback",
                    path,
                    *options,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )

        path = EXAMPLES / "feedback.json"
        self.assertIn("--feedback requires", run(path).stderr)
        result = run(
            path, "--decisions", "--dependencies", "tests/fixtures/dependencies.json"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["task_outcome"], "failed")
        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory) / "bad.json"
            invalid.write_text(
                '{"task_checks": [], "task_checks": []}', encoding="utf-8"
            )
            error = run(invalid, "--decisions")
            self.assertEqual(error.returncode, 2)
            self.assertIn("duplicate JSON field", error.stderr)
            self.assertEqual(error.stdout, "")
