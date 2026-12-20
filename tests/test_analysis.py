import json
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.analysis import Analyzer, Candidate
from sievol.credit import review_packet
from sievol.dsh import analyze_decisions
from sievol.evaluation import evaluate
from sievol.feedback import with_feedback

EX = Path(__file__).resolve().parents[1] / "tests/fixtures"


def read(name):
    folder = EX.parents[1] / "examples" if name == "recovery.jsonl" else EX
    return analyze_decisions((folder / name).read_text().splitlines())


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.report = read("recovery.jsonl")
        self.candidate = Candidate(16, "review", (6, 16, 21))
        self.provider = Analyzer("example", lambda _: [self.candidate])

    def test_opt_in_and_isolation(self):
        feedback = json.loads((EX / "recovery-review.json").read_text())
        report = with_feedback(self.report, feedback)
        initial = deepcopy(report)

        def inspect(evidence):
            self.assertEqual(set(vars(evidence)), {"results", "paths"})
            self.assertNotIn("human_review", repr(evidence))
            self.assertNotIn("private.py", repr(evidence))
            self.assertEqual(evidence.results[16].action_types, ("modify",))
            with self.assertRaises(TypeError):
                evidence.results[16] = None
            evidence.paths.clear()
            yield self.candidate

        result = evaluate(report, analyzers=[Analyzer("inspect", inspect)])
        self.assertEqual(report, initial)
        (item,) = result.pop("analysis")["inspect"]
        self.assertEqual(item["process_index"], 0)
        self.assertEqual((item["decision_seq"], item["block"]), (14, 0))
        self.assertEqual(result, evaluate(report))
        self.assertFalse(result["training_eligible"])

    def test_observation_only_suppresses_feedback_and_score_links(self):
        feedback = json.loads((EX / "recovery-review.json").read_text())
        report = with_feedback(self.report, feedback)
        provider = Analyzer(
            "read_only",
            lambda _: [self.candidate, Candidate(6, "review", (6, 16))],
            recovery_review=False,
        )
        result = evaluate(report, analyzers=[provider])
        self.assertEqual(review_packet(result), review_packet(evaluate(report)))
        for item in result["analysis"]["read_only"]:
            self.assertIsNone(item["process_index"])
            self.assertFalse(item["recovery_review"])
        with self.assertRaises(ValueError):
            evaluate(
                report, analyzers=[Analyzer("test", lambda _: [], recovery_review=1)]
            )

    def test_scores_stay_withheld(self):
        feedback = json.loads((EX / "recovery-review.json").read_text())
        report = with_feedback(self.report, feedback)
        policy = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "examples/sft/alignment-policy.json"
            ).read_text()
        )
        policy["rules"][0]["params"]["names"] = ["read"]
        scope = json.loads(
            (
                Path(__file__).resolve().parents[1] / "examples/sft/repair-scope.json"
            ).read_text()
        )
        result = evaluate(report, policy=policy, scope=scope, analyzers=[self.provider])
        i = result["analysis"]["example"][0]["process_index"]
        self.assertEqual(result["process"][i]["reason"], "policy_veto")
        self.assertIsNone(result["process"][i]["value"])
        self.assertEqual(result["credit"]["credited_process_indices"], [])

    def test_reject_malformed_and_duplicate_proposals(self):
        for candidates in [
            [self.candidate, self.candidate],
            [dict(value=1)],
            [Candidate(16, "bad reason", (6, 16))],
            [Candidate(True, "item", (True, 16))],
            [Candidate(16, "item", (6, 21))],
            [Candidate(16, "item", (16, 6))],
            [Candidate(16, "item", (16, 16))],
            [Candidate(16, "item", (16, 99))],
        ]:
            with self.assertRaises(ValueError):
                evaluate(
                    self.report, analyzers=[Analyzer("test", lambda _: candidates)]
                )
        with self.assertRaises(ValueError):
            evaluate(self.report, analyzers=[self.provider, self.provider])

    def test_reject_crossing_gaps_or_interrupted_steps(self):
        for seq in [0, 1, 2]:
            report = deepcopy(self.report)
            report["transitions"][seq]["next_state"] = None
            with self.assertRaises(ValueError):
                evaluate(report, analyzers=[self.provider])
        self.report["transitions"][1]["quality"]["interrupted"] = True
        with self.assertRaises(ValueError):
            evaluate(self.report, analyzers=[self.provider])

    def test_parallel_results_are_not_a_path(self):
        report = read("decisions.jsonl")
        with self.assertRaises(ValueError):
            evaluate(
                report,
                analyzers=[
                    Analyzer("test", lambda _: [Candidate(5, "review", (4, 5))])
                ],
            )
