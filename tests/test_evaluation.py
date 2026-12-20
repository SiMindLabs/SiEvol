import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.dsh import analyze_decisions
from sievol.evaluation import Metric, evaluate
from sievol.feedback import with_feedback
from sievol.paths import with_dependencies

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests/fixtures"


def trajectory(name):
    folder = ROOT / "examples" if name == "recovery.jsonl" else EXAMPLES
    return analyze_decisions((folder / name).read_text().splitlines())


def load(name):
    return json.loads((EXAMPLES / name).read_text())


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.report = trajectory("trajectory.jsonl")
        self.feedback = load("evaluation-feedback.json")
        self.judge = load("judge.json")

    def score(self):
        return evaluate(with_feedback(self.report, self.feedback), judge=self.judge)

    def test_separate_sources_and_no_mutation(self):
        reviewed = with_feedback(self.report, self.feedback)
        original = deepcopy(reviewed)
        result = evaluate(reviewed, judge=self.judge)
        self.assertEqual(reviewed, original)
        self.assertEqual(result, self.score())
        selection, args = result["process"]
        self.assertEqual((selection["value"], selection["confidence"]), (1, "reviewed"))
        self.assertEqual(
            [item["source"] for item in selection["evidence"]],
            ["human_review", "judge"],
        )
        self.assertEqual((args["value"], args["reason"]), (None, "judge_only"))
        self.assertEqual(result["outcome"]["decision_seq"], 9)
        self.assertEqual(result["outcome"]["value"], 1)
        self.assertFalse(result["training_eligible"])
        for raw in (
            "private result",
            "synthetic-judge",
            "fixture-tool-selection",
            "example.txt",
        ):
            self.assertNotIn(raw, json.dumps(result))

    def test_conflict_cannot_be_voted_away(self):
        self.feedback["decision_checks"] *= 3
        self.judge["checks"][0]["verdict"] = "contradicted"
        vote = self.score()["process"][0]
        self.assertEqual(vote["reason"], "conflict")
        self.assertIsNone(vote["value"])

    def test_outcome_is_whole_task_only(self):
        self.feedback["task_checks"].append(dict(kind="test_suite", status="unknown"))
        self.assertIsNone(self.score()["outcome"]["value"])
        self.feedback["task_checks"].append(dict(kind="test_suite", status="failed"))
        result = self.score()
        self.assertEqual(result["outcome"]["value"], -1)
        self.assertEqual(result["process"][0]["value"], 1)
        self.assertEqual(
            evaluate(self.report)["outcome"]["reason"], "incomplete_checks"
        )

    def test_unknown_or_ambiguous_terminal(self):
        for done in ("truncated", "continuing", "unknown"):
            self.report["transitions"][-1]["done"] = done
            self.assertIsNone(self.score()["outcome"]["value"])
        self.report["transitions"][-1]["done"] = "completed"
        self.report["transitions"][-1]["metadata"]["turn"] = 2
        self.assertEqual(self.score()["outcome"]["reason"], "ambiguous_terminal")

    def test_explicit_reward_retained(self):
        self.feedback["rewards"] = load("rewards.json")["rewards"]
        result = self.score()
        self.assertEqual(result["process"][0]["reason"], "explicit_reward")
        self.assertEqual(result["outcome"]["reason"], "explicit_reward")
        self.assertEqual(result["counts"]["outcome_scores"], 0)
        self.assertEqual(result["counts"]["process_scores"], 0)

    def test_invalid_json_scoped_to_request(self):
        row = self.report["transitions"][0]
        row["action"]["requests"][0]["arguments_valid_json"] = False
        (proposal,) = evaluate(self.report)["process"]
        self.assertEqual(
            (
                proposal["decision_seq"],
                proposal["block"],
                proposal["aspect"],
                proposal["value"],
            ),
            (4, 0, "arguments", -1),
        )
        self.judge["checks"][1]["verdict"] = "supported"
        self.assertEqual(self.score()["process"][0]["reason"], "conflict")
        row["quality"]["interrupted"] = True
        self.assertEqual(evaluate(self.report)["process"], [])

    def test_anomalies_and_local_rechecks_are_not_rewards(self):
        for name, status in [
            ("semantics.jsonl", "text_match"),
            ("recovery.jsonl", "recheck_passed"),
        ]:
            result = evaluate(trajectory(name))
            self.assertTrue(result["anomalies"])
            self.assertEqual(result["local_checks"][0]["status"], status)
            self.assertEqual(result["process"], [])
            self.assertIsNone(result["outcome"]["value"])

    def test_displayed_pass_and_failure_are_only_observations(self):
        result = evaluate(trajectory("recovery.jsonl"))
        self.assertEqual(
            [(r["result_seq"], r["status"]) for r in result["test_reports"]],
            [(6, "failed"), (21, "passed")],
        )
        self.assertEqual(result["counts"]["test_reports"], 2)
        self.assertEqual(result["counts"]["outcome_scores"], 0)

    def test_no_transitive_penalty(self):
        r = trajectory("semantics.jsonl")
        feedback = load("bad-case-feedback.json")
        feedback["decision_checks"].append(
            dict(feedback["decision_checks"][0], decision_seq=8)
        )
        r = with_dependencies(with_feedback(r, feedback), load("bad-case-links.json"))
        doc = load("attributions.json")
        a, b = evaluate(r, attributions=doc)["process"]
        self.assertEqual(a["value"], -1)
        self.assertEqual(b["reason"], "attribution_review")
        self.assertIsNone(b["value"])
        doc["claims"][0]["cause"] = "environment"
        self.assertEqual(evaluate(r, attributions=doc)["counts"]["process_scores"], 0)

    def test_judge_must_match_trace_and_valid_targets(self):
        with self.assertRaises(ValueError):
            evaluate(self.report, judge=dict(self.judge, trace_id="wrong"))
        item = self.judge["checks"][0]
        for change in (
            dict(block=False),
            dict(block=1),
            dict(decision_seq=9),
            dict(aspect="decision"),
            dict(verdict="strong"),
            dict(raw="private"),
        ):
            with self.assertRaises(ValueError):
                evaluate(
                    self.report, judge=dict(self.judge, checks=[dict(item, **change)])
                )
        with self.assertRaises(ValueError):
            evaluate(self.report, judge=dict(self.judge, checks=[item, item]))

    def test_custom_metrics_have_isolated_inputs(self):
        def rule(row):
            row["state"].clear()
            return "supported" if row["seq"] == 4 else None

        metric = Metric("example", rule)
        before = deepcopy(self.report)
        (proposal,) = evaluate(self.report, metrics=[metric])["process"]
        self.assertEqual(proposal["aspect"], "custom.example")
        self.assertEqual(self.report, before)
        for metrics in [
            [metric, metric],
            [Metric("bad name", rule)],
            [Metric("invalid", lambda row: 1)],
        ]:
            with self.assertRaises(ValueError):
                evaluate(self.report, metrics=metrics)

    def test_cli(self):
        cmd = [
            sys.executable,
            "-m",
            "sievol",
            "tests/fixtures/trajectory.jsonl",
            "--judge",
            "tests/fixtures/judge.json",
        ]
        self.assertNotEqual(
            subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 0
        )
        output = subprocess.check_output(
            cmd
            + ["--evaluate", "--feedback", "tests/fixtures/evaluation-feedback.json"],
            cwd=ROOT,
        )
        self.assertEqual(json.loads(output), self.score())
