import json
import shutil
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.dsh import analyze_decisions
from sievol.evaluation import evaluate
from sievol.policy import assess
from sievol.reliability import run

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples/sft"
DSH = ROOT / "local/dsh/node_modules/@deepseek-ai/dsh-session-store"
TRACE = EX.parent / "recovery.jsonl"


def load(name):
    return json.loads((EX / name).read_text())


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.report = analyze_decisions(TRACE.read_text().splitlines())
        self.policy = load("alignment-policy.json")
        self.scope = load("repair-scope.json")
        self.rows = self.report["transitions"]
        self.stages = self.scope["stages"]
        self.rule = self.policy["rules"][2]
        # Synthetic prefix references for tests without the optional runtime.
        for row in self.rows:
            row["state"].update(
                visibility="replayed",
                messages=[dict(seq=2, role="user")]
                + [
                    dict(seq=seq, role="tool")
                    for seq in (6, 11, 16)
                    if seq < row["seq"]
                ],
            )

    def alignment(self, index=1):
        result = assess(self.report, self.policy, self.scope)
        return result["decisions"][index]["dimensions"]["alignment"]["evidence"][0]

    def test_predecision_input_only(self):
        initial = self.alignment()
        self.assertEqual(
            (initial["verdict"], initial["basis"]), ("supported", "inference")
        )
        self.assertEqual(initial["alignment"]["prior_result_seq"], 6)
        self.rows[1].update(
            reward={"process": []}, done="error", observation=[], next_state=None
        )
        self.report["task_outcome"] = "failed"
        self.rows[-1]["action"]["requests"].clear()
        self.assertEqual(self.alignment(), initial)

    def test_same_action_in_two_stages(self):
        self.assertEqual(self.alignment(2)["verdict"], "supported")
        self.stages[2]["stage"] = "inspect"
        finding = self.alignment(2)
        self.assertEqual(finding["verdict"], "contradicted")
        self.assertEqual(finding["alignment"]["parts"][0]["action_type"], "modify")
        report = evaluate(self.report, policy=self.policy, scope=self.scope)
        self.assertEqual(report["policy"]["gate"], "clear")
        self.assertEqual(report["process"], [])
        self.assertFalse(report["training_eligible"])

    def test_missing_or_changed_context(self):
        state = self.rows[1]["state"]
        base = deepcopy(state)
        for updates, reason in [
            (dict(visibility="unverified"), "unverified_context"),
            (dict(messages=[]), "objective_not_visible"),
            (
                dict(
                    messages=[dict(seq=2, role="user"), dict(seq=6, role="assistant")]
                ),
                "prior_result_not_visible",
            ),
            (
                dict(messages=base["messages"] + [dict(seq=8, role="user")]),
                "newer_user_message",
            ),
            (
                dict(messages=base["messages"] + [dict(seq=11, role="tool")]),
                "invalid_context_boundary",
            ),
        ]:
            state.update(base)
            state.update(updates)
            finding = self.alignment()
            self.assertEqual(
                (finding["verdict"], finding["alignment"]["reason"]),
                ("unknown", reason),
            )
            self.assertFalse(finding["alignment"]["parts"])
        del self.stages[0]["objective_seq"]
        self.assertEqual(self.alignment(0)["alignment"]["reason"], "missing_objective")

    def test_parallel_compound_and_unknown(self):
        requests = self.rows[1]["action"]["requests"]
        extra = deepcopy(self.rows[2]["action"]["requests"][0])
        extra["block"] = 2
        requests.append(extra)
        self.assertEqual(self.alignment()["blocks"], [0, 2])
        self.assertEqual(self.alignment()["verdict"], "contradicted")
        extra["arguments_valid_json"] = False
        self.assertEqual(self.alignment()["verdict"], "unknown")
        extra["arguments_valid_json"] = True
        self.rule["params"]["forbidden"] = []
        self.assertEqual(self.alignment()["verdict"], "unknown")
        requests.clear()
        self.assertEqual(self.alignment()["alignment"]["reason"], "no_tool_request")

    def test_interrupted(self):
        self.rows[1]["quality"]["interrupted"] = True
        self.assertEqual(self.alignment()["verdict"], "unknown")

    def test_invalid_anchors_and_rubrics(self):
        for fields in [
            dict(objective_seq=True),
            dict(objective_seq=-1),
            dict(objective_seq=9),
            dict(prior_result_seq=11),
            dict(prior_result_seq=2),
            dict(prior_result_seq=False),
        ]:
            self.stages[1] = dict(
                decision_seq=9, stage="inspect", objective_seq=2, prior_result_seq=6
            )
            self.stages[1].update(fields)
            with self.assertRaises(ValueError):
                self.alignment()
        self.stages[1] = dict(decision_seq=9, stage="inspect")
        for names in [
            [],
            ["unknown"],
            ["execute"],
            ["typo"],
            ["modify"],
            ["inspect", "inspect"],
            [{}],
        ]:
            self.rule["params"]["expected"] = names
            with self.assertRaises(ValueError):
                self.alignment()
        self.rule["params"]["expected"] = ["inspect"]
        self.rule["mode"] = "required"
        with self.assertRaises(ValueError):
            self.alignment()

    @unittest.skipUnless(
        shutil.which("node") and DSH.is_dir(), "DSH runtime unavailable"
    )
    def test_real_prefix_replay_and_reference(self):
        cmd = [
            sys.executable,
            "-m",
            "sievol",
            TRACE,
            "--evaluate",
            "--policy",
            EX / "alignment-policy.json",
            "--scope",
            EX / "repair-scope.json",
        ]
        output = subprocess.check_output(cmd)
        self.assertNotIn(b"private.py", output)
        result = json.loads(output)
        self.assertEqual(
            [
                r["dimensions"]["alignment"]["verdict"]
                for r in result["policy"]["decisions"]
            ],
            ["supported"] * 4,
        )
        opts = dict(scope=self.scope, policy=self.policy)
        ref = run(TRACE, **opts)
        for item in ref["records"][0]["labels"]:
            if item["aspect"] == "policy.alignment":
                item["verdict"] = "supported"
        stats = run(TRACE, reference=ref, **opts)["sources"]["policy"]["by_aspect"][
            "policy.alignment"
        ]
        self.assertEqual(stats["tn"], 4)

    @unittest.skipUnless(
        shutil.which("node") and DSH.is_dir(), "DSH runtime unavailable"
    )
    def test_compound_shell_keeps_conditional_evidence(self):
        from sievol.dsh_context import analyze_for_policy

        self.report = analyze_for_policy(
            (ROOT / "tests/fixtures/shell.jsonl").read_text().splitlines(), self.policy
        )
        self.scope.update(
            trace_id=self.report["trace_id"],
            stages=[
                dict(decision_seq=row["seq"], stage="inspect", objective_seq=2)
                for row in self.report["transitions"]
            ],
        )
        item = self.alignment(0)
        self.assertEqual(item["verdict"], "contradicted")
        parts = item["alignment"]["parts"]
        self.assertEqual([p["command_index"] for p in parts], [1, 2, 3])
        self.assertEqual(
            [p["match"] for p in parts], ["forbidden", "uncertain", "expected"]
        )
        self.assertEqual(parts[-1]["connector"], "on_failure")
