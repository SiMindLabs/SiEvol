import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.bad_cases import bad_cases
from sievol.dsh import analyze_decisions
from sievol.feedback import with_feedback
from sievol.paths import with_dependencies

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests/fixtures"


def load(name):
    return json.loads((EXAMPLES / name).read_text())


def trajectory(name):
    folder = ROOT / "examples" if name == "recovery.jsonl" else EXAMPLES
    return analyze_decisions((folder / name).read_text().splitlines())


class BadCaseTests(unittest.TestCase):
    def setUp(self):
        self.report = trajectory("semantics.jsonl")
        self.claims = load("attributions.json")
        self.feedback = load("bad-case-feedback.json")
        self.links = load("bad-case-links.json")

    def test_independent_evidence_and_no_mutation(self):
        r = with_feedback(with_dependencies(self.report, self.links), self.feedback)
        original = deepcopy(r)
        result = bad_cases(r, self.claims)
        self.assertEqual(r, original)
        first, second = result["cases"]
        self.assertEqual(first["reported_cause"], "model_decision")
        self.assertEqual(second["reported_cause"], "unknown")
        self.assertEqual(
            second["reported_origins"], [dict(decision_seq=3, block=0, result_seq=5)]
        )
        self.assertEqual(first["recovery_attempts"][0]["status"], "attempt_failed")
        self.assertEqual(second["recovery_attempts"][0]["status"], "text_match")
        self.assertEqual(result["counts"]["negative_review_candidates"], 1)
        self.assertFalse(result["training_eligible"])
        self.assertNotIn("reward", json.dumps(result))
        self.assertNotIn("note.txt", json.dumps(result))
        self.assertEqual(bad_cases(r)["cases"][0]["reported_cause"], "unknown")

    def test_no_blame_from_acceptance_or_dependency(self):
        r = with_feedback(
            with_dependencies(self.report, load("dependencies.json")),
            load("feedback.json"),
        )
        result = bad_cases(r)
        self.assertEqual(result["failed_task_check_indices"], [0])
        self.assertEqual(result["counts"]["with_reported_origins"], 0)
        self.assertEqual(result["counts"]["reported_causes"], {"unknown": 2})
        self.assertEqual(result["decision_reviews"], [])

    def test_parallel_blocks_use_call_identity(self):
        report = trajectory("decisions.jsonl")
        row = report["transitions"][0]
        row["observation"].reverse()
        (case,) = bad_cases(report)["cases"]
        self.assertEqual((case["block"], case["result_seq"]), (1, 5))

    def test_one_case_per_result_recheck_kept_separate(self):
        result = bad_cases(trajectory("recovery.jsonl"))
        (case,) = result["cases"]
        self.assertEqual(case["signals"], ["nonzero_exit", "test_failed"])
        self.assertEqual(case["chain_outcome"], "recheck_passed")
        self.assertEqual(case["followup_result_seqs"], [11, 16, 21])
        self.assertEqual(case["reported_cause"], "unknown")
        self.assertEqual(result["task_outcome"], "unknown")

    def test_display_hints_do_not_imply_causes(self):
        for code, hint in [
            (126, "cannot_execute_candidate"),
            (127, "command_not_found_candidate"),
            (124, "timeout_candidate"),
        ]:
            rows = list(
                map(
                    json.loads,
                    (EXAMPLES / "observations.jsonl").read_text().splitlines(),
                )
            )
            rows[6]["data"]["message"]["content"][0]["text"] = f"[exit code: {code}]"
            (case,) = bad_cases(analyze_decisions(map(json.dumps, rows)))["cases"]
            self.assertEqual(case["hints"], [hint])
            self.assertEqual(case["reported_cause"], "unknown")

    def test_declared_cause_can_point_to_command_anomaly(self):
        rows = list(
            map(json.loads, (EXAMPLES / "observations.jsonl").read_text().splitlines())
        )
        rows[11]["data"]["message"]["content"][0]["text"] = "[exit code: 1]"
        r = analyze_decisions(map(json.dumps, rows))
        doc = dict(
            self.links,
            trace_id=r["trace_id"],
            links=[
                dict(from_result_seq=6, to_result_seq=11, kind="reported_failure_cause")
            ],
        )
        linked = with_dependencies(r, doc)
        self.assertEqual(
            bad_cases(linked)["cases"][1]["reported_origins"][0]["result_seq"], 6
        )
        self.assertEqual(with_dependencies(linked, dict(doc, links=[])), r)

    def test_conflicting_claims_and_review_abstention(self):
        self.claims["claims"].append(
            dict(result_seq=5, source="runtime", cause="environment")
        )
        r = with_feedback(self.report, self.feedback)
        result = bad_cases(r, self.claims)
        self.assertTrue(result["cases"][0]["cause_conflict"])
        self.assertEqual(result["cases"][0]["reported_cause"], "unknown")
        self.assertEqual(result["counts"]["negative_review_candidates"], 0)
        self.feedback["decision_checks"].append(
            dict(self.feedback["decision_checks"][0], verdict="supported")
        )
        reviewed = bad_cases(with_feedback(self.report, self.feedback))
        self.assertTrue(reviewed["decision_reviews"][0]["conflict"])
        self.assertEqual(reviewed["counts"]["negative_review_candidates"], 0)

    def test_claims_exclude_block_and_whole_decision_negatives(self):
        for cause in ("environment", "tool", "expected"):
            self.claims["claims"][0]["cause"] = cause
            for aspect, block in [("decision", None), ("arguments", 0)]:
                self.feedback["decision_checks"][0].update(aspect=aspect, block=block)
                r = with_feedback(self.report, self.feedback)
                self.assertEqual(
                    bad_cases(r, self.claims)["counts"]["negative_review_candidates"], 0
                )

    def test_rejected_decision_without_tool_error_is_reviewable(self):
        self.feedback["decision_checks"][0].update(decision_seq=13)
        result = bad_cases(with_feedback(self.report, self.feedback))
        self.assertEqual(result["counts"]["cases"], 2)
        self.assertTrue(result["decision_reviews"][0]["negative_review_candidate"])

    def test_invalid_claims_are_rejected(self):
        for change in [
            dict(result_seq=15),
            dict(result_seq=True),
            dict(cause="guess"),
            dict(source="fake"),
            dict(text="raw"),
        ]:
            with self.assertRaises(ValueError):
                bad_cases(
                    self.report,
                    dict(
                        self.claims, claims=[dict(self.claims["claims"][0], **change)]
                    ),
                )
        with self.assertRaisesRegex(ValueError, "trace_id"):
            bad_cases(trajectory("decisions.jsonl"), self.claims)

    def test_cli(self):
        cmd = [
            sys.executable,
            "-m",
            "sievol",
            "tests/fixtures/semantics.jsonl",
            "--attributions",
            "tests/fixtures/attributions.json",
        ]
        self.assertNotEqual(
            subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 0
        )
        result = json.loads(
            subprocess.check_output(
                cmd
                + [
                    "--bad-cases",
                    "--feedback",
                    "tests/fixtures/bad-case-feedback.json",
                    "--dependencies",
                    "tests/fixtures/bad-case-links.json",
                ],
                cwd=ROOT,
            )
        )
        self.assertEqual(result["counts"]["with_reported_origins"], 1)
        self.assertEqual(result["counts"]["negative_review_candidates"], 1)
