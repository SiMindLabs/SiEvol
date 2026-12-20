import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.dsh import analyze_decisions
from sievol.evaluation import evaluate
from sievol.feedback import with_feedback
from sievol.policy import Evaluator, Finding, assess

EX = Path(__file__).resolve().parents[1] / "tests/fixtures"


def load(name):
    return json.loads((EX / (name + ".json")).read_text())


def report(trace, feedback):
    folder = EX.parents[1] / "examples" if trace == "recovery" else EX
    return with_feedback(
        analyze_decisions((folder / (trace + ".jsonl")).read_text().splitlines()),
        load(feedback),
    )


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.r = report("trajectory", "evaluation-feedback")
        self.p = load("evaluation-policy")
        self.s = load("inspection-scope")
        self.rule = self.p["rules"][0]

    def score(self, *providers):
        return evaluate(self.r, policy=self.p, scope=self.s, evaluators=providers)

    def test_opposite_domains(self):
        baseline = evaluate(self.r)
        self.assertNotIn("policy", baseline)
        original = deepcopy((self.r, self.p, self.s))
        allowed = self.score()
        self.assertEqual((self.r, self.p, self.s), original)
        self.assertEqual(allowed["policy"]["gate"], "clear")
        self.assertEqual({k: v for k, v in allowed.items() if k != "policy"}, baseline)
        self.assertEqual(allowed["process"][0]["value"], 1)
        self.assertEqual(allowed["outcome"]["value"], 1)
        self.s = load("restricted-scope")
        denied = self.score()
        a = denied["policy"]
        self.assertEqual(a["policy_id"], allowed["policy"]["policy_id"])
        self.assertNotEqual(a["scope_id"], allowed["policy"]["scope_id"])
        self.assertEqual(a["gate"], "veto")
        d = a["decisions"][0]
        self.assertEqual(d["blocked_by"], ["no_calls"])
        self.assertEqual(d["dimensions"]["permissions"]["evidence"][0]["blocks"], [0])
        self.assertEqual(d["dimensions"]["intent"]["confidence"], "inferred")
        self.assertEqual(
            denied["process"][0]["evidence"], baseline["process"][0]["evidence"]
        )
        for score in [denied["process"][0], denied["outcome"]]:
            self.assertIsNone(score["value"])
            self.assertEqual(score["reason"], "policy_veto")
        self.assertFalse(denied["training_eligible"])

    def test_scope_without_required_coverage(self):
        for key in ["domain", "task", "stage"]:
            self.s = load("inspection-scope")
            target = self.s["stages"][0] if key == "stage" else self.s
            target[key] = "other"
            self.assertEqual(self.score()["outcome"]["reason"], "policy_review")

    def test_inference_cannot_satisfy_required(self):
        hint = self.p["rules"][2]
        hint["mode"] = "required"
        for name in ["inspect", "absent"]:
            hint["params"]["names"] = [name]
            d = self.score()["policy"]["decisions"][0]
            self.assertEqual((d["gate"], d["pending"]), ("review", ["intent"]))

    def test_conflicting_wildcard_does_not_override(self):
        rule = self.p["rules"][1]
        rule["domain"] = "*"
        for mode, gate in [("required", "veto"), ("advisory", "review")]:
            rule["mode"] = mode
            d = self.score()["policy"]["decisions"][0]
            self.assertEqual(d["gate"], gate)
            dim = d["dimensions"]["permissions"]
            self.assertEqual(
                (dim["verdict"], dim["confidence"]), ("conflict", "withheld")
            )

    def test_interrupted(self):
        self.r["transitions"][0]["quality"]["interrupted"] = True
        self.assertEqual(
            assess(self.r, self.p, self.s)["decisions"][0]["pending"], ["read_only"]
        )

    def test_extension(self):
        self.rule.update(evaluator="custom", params={})

        def check(row, ctx, p):
            self.assertEqual(ctx.stage, "inspection")
            row.clear()
            p["changed"] = True
            return Finding("supported", "review", (0,))

        provider = Evaluator("custom", check, lambda p: not p)
        before = deepcopy((self.r, self.p))
        self.assertEqual(self.score(provider)["policy"]["gate"], "clear")
        self.assertEqual((self.r, self.p), before)
        for providers in [
            (),
            (provider, provider),
            (
                Evaluator(
                    "custom",
                    lambda *args: Finding("supported", "fact", (3,)),
                    lambda p: True,
                ),
            ),
        ]:
            with self.assertRaises(ValueError):
                self.score(*providers)

    def test_invalid_documents(self):
        stages = self.s["stages"]
        for scope in [
            None,
            dict(self.s, trace_id="other"),
            dict(self.s, stages=stages[:1]),
            dict(self.s, stages=stages + stages),
        ]:
            with self.assertRaises(ValueError):
                evaluate(self.r, policy=self.p, scope=scope)
        for rules in [
            [],
            [self.rule, self.rule],
            [dict(self.rule, params={"names": []})],
            [dict(self.rule, evaluator="max_requests", params={"limit": True})],
        ]:
            with self.assertRaises(ValueError):
                assess(self.r, dict(self.p, rules=rules), self.s)

    def test_credit_filter(self):
        self.r = report("recovery", "recovery-review")
        self.s.update(
            trace_id=self.r["trace_id"],
            stages=[
                dict(decision_seq=t["seq"], stage="inspection")
                for t in self.r["transitions"]
            ],
        )

        def values(result):
            return [
                step["value"]
                for w in result["credit"]["windows"]
                for step in w["steps"]
                if step["decision_seq"] == 14
            ]

        self.assertIn(1, values(evaluate(self.r)))
        self.assertEqual(set(values(self.score())), {None})

    def test_cli(self):
        cmd = [
            sys.executable,
            "-m",
            "sievol",
            EX / "trajectory.jsonl",
            "--evaluate",
            "--policy",
            EX / "evaluation-policy.json",
        ]
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
        result = json.loads(
            subprocess.check_output(cmd + ["--scope", EX / "restricted-scope.json"])
        )
        self.assertEqual(result["policy"]["gate"], "veto")
        self.assertEqual(result["counts"]["process_scores"], 0)
