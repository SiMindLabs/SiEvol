import json
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from sievol.policy import Evaluator, Finding
from sievol.reliability import run

EX = Path(__file__).resolve().parents[1] / "tests/fixtures"
TRACE = EX / "trajectory.jsonl"


def load(name):
    return json.loads((EX / (name + ".json")).read_text())


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.options = dict(
            policy=load("evaluation-policy"), scope=load("inspection-scope")
        )
        self.reference = load("step-reference")
        self.judge = load("judge")

    def score(self):
        return run(TRACE, reference=self.reference, judge=self.judge, **self.options)

    def test_blind_coordinates_do_not_call_checks(self):
        def fail(*args):
            self.fail("blind template executed evaluator")

        self.options["policy"]["rules"][0]["evaluator"] = "unseen"
        template = run(
            TRACE,
            evaluators=(Evaluator("unseen", fail, lambda params: True),),
            **self.options,
        )
        for row in self.reference["records"][0]["labels"]:
            row["verdict"] = None
        self.assertEqual(template, self.reference)
        self.assertNotIn("private result", json.dumps(template))
        with self.assertRaises(ValueError):
            run(TRACE, judge=self.judge)

    def test_reference_never_used_as_training_feedback(self):
        before = deepcopy((self.reference, self.judge, self.options))
        result = self.score()
        self.assertEqual((self.reference, self.judge, self.options), before)
        self.assertFalse(result["training_eligible"])
        self.assertEqual(result, self.score())
        sources = result["sources"]
        process = sources["process"]["overall"]
        self.assertEqual(
            (
                process["known"],
                process["abstained"],
                process["unknown"],
                process["unreviewed"],
            ),
            (2, 2, 2, 1),
        )
        self.assertIsNone(process["accuracy_when_decided"])
        self.assertEqual(sources["judge"]["overall"]["tp"], 1)
        self.assertEqual(sources["judge"]["overall"]["tn"], 1)
        self.assertEqual(sources["policy"]["overall"]["tn"], 3)
        self.assertEqual(
            sources["policy"]["by_aspect"]["policy.intent"]["unreviewed"], 1
        )
        self.assertEqual({r["source"] for r in result["review"]}, {"process"})

    def test_detect_false_alarm_and_miss(self):
        self.judge["checks"][0]["verdict"] = "contradicted"
        self.judge["checks"][1]["verdict"] = "supported"
        result = self.score()
        stats = result["sources"]["judge"]["overall"]
        for field in (
            "fn",
            "fp",
            "false_positive_rate_when_decided",
            "false_negative_rate_when_decided",
        ):
            self.assertEqual(stats[field], 1)
        self.assertEqual(stats["accuracy_when_decided"], 0)
        self.assertEqual(
            {r["aspect"] for r in result["review"] if r["source"] == "judge"},
            {"tool_selection", "arguments"},
        )

    def test_absent_prediction_and_unknown_vote(self):
        self.judge["checks"].pop()
        self.judge["checks"][0]["verdict"] = "unknown"
        result = self.score()
        stats = result["sources"]["judge"]["overall"]
        self.assertEqual(stats["abstain_contradicted"], 1)
        self.assertEqual(stats["abstain_supported"], 1)
        self.assertEqual(stats["detection_recall"], 0)
        self.assertIsNone(stats["false_negative_rate_when_decided"])
        self.assertEqual(stats["abstention_rate"], 1)

    def test_policy_missing_stage_and_conflict(self):
        rules = self.options["policy"]["rules"]
        rules[1]["domain"] = "*"
        rules[-1]["stage"] = "elsewhere"
        result = self.score()
        stats = result["sources"]["policy"]["overall"]
        self.assertEqual(stats["decided"], 1)
        self.assertEqual(stats["coverage"], 1 / 3)
        self.assertEqual(
            {r["predicted"] for r in result["review"] if r["source"] == "policy"},
            {None, "conflict"},
        )

    def test_unknown_reference_excluded(self):
        blank = run(TRACE)
        result = run(TRACE, reference=blank)["sources"]["process"]["overall"]
        self.assertEqual(result["unreviewed"], 5)
        self.assertIsNone(result["coverage"])
        self.assertIsNone(result["detection_recall"])

    def test_custom_evaluator_and_scope_mismatch(self):
        self.options["policy"]["rules"][0]["evaluator"] = "test"
        custom = Evaluator(
            "test", lambda *args: Finding("contradicted", "fact"), lambda p: True
        )
        result = run(
            TRACE, reference=self.reference, evaluators=[custom], **self.options
        )
        self.assertEqual(result["sources"]["policy"]["overall"]["fp"], 1)
        self.options["scope"] = load("restricted-scope")
        with self.assertRaisesRegex(ValueError, "scope mismatch"):
            run(TRACE, reference=self.reference, evaluators=[custom], **self.options)

    def test_reject_untrusted_labels(self):
        packet = self.reference["records"][0]
        labels = packet["labels"]
        for altered in [
            labels[:-1],
            labels + labels[:1],
            *[
                [dict(labels[1], **changes), *labels[:1], *labels[2:]]
                for changes in (
                    dict(block=False),
                    dict(decision_seq=4.0),
                    dict(aspect="other"),
                    dict(verdict="passed"),
                    dict(explanation="free text"),
                )
            ],
        ]:
            with self.assertRaises(ValueError):
                run(
                    TRACE,
                    reference=dict(
                        self.reference, records=[dict(packet, labels=altered)]
                    ),
                    **self.options,
                )
        for records in ([], [packet, packet], [dict(packet, trace_id="other")]):
            with self.assertRaises(ValueError):
                run(
                    TRACE,
                    reference=dict(self.reference, records=records),
                    **self.options,
                )
        with self.assertRaises(ValueError):
            run(TRACE, reference=load("evaluation-feedback"))

    def test_batch_and_parallel_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                run(folder)
            for file in (TRACE, EX / "decisions.jsonl"):
                (folder / file.name).write_bytes(file.read_bytes())
            ref = run(folder)
            ref["records"].reverse()
            for record in ref["records"]:
                for item in record["labels"]:
                    if item["aspect"] == "tool_selection":
                        item["verdict"] = "supported"
            result = run(folder, reference=ref)
            self.assertEqual(result["sessions"], 2)
            self.assertEqual(result["sources"]["process"]["overall"]["known"], 3)
            (folder / "dup.jsonl").write_bytes(TRACE.read_bytes())
            with self.assertRaisesRegex(ValueError, "duplicate trace"):
                run(folder)

    def test_batch_judge_and_policy_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for file in (TRACE, EX / "decisions.jsonl"):
                (folder / file.name).write_bytes(file.read_bytes())
            other = run(EX / "decisions.jsonl")["records"][0]
            stages = [
                dict(decision_seq=r["decision_seq"], stage="inspection")
                for r in other["labels"]
                if r["aspect"] == "decision"
            ]
            second = dict(
                self.options["scope"], trace_id=other["trace_id"], stages=stages
            )
            self.options["scope"] = dict(
                schema="sievol.scope-set", records=[second, self.options["scope"]]
            )
            ref = run(folder, **self.options)
            for record in ref["records"]:
                for item in record["labels"]:
                    if item["aspect"] == "tool_selection":
                        item["verdict"] = "supported"
            judges = dict(
                schema="sievol.judge-set",
                records=[
                    self.judge,
                    dict(self.judge, trace_id=other["trace_id"], checks=[]),
                ],
            )
            result = run(folder, reference=ref, judge=judges, **self.options)
            self.assertEqual(result["sources"]["judge"]["overall"]["coverage"], 1 / 3)
            judges["records"][1]["model"] = "different"
            with self.assertRaisesRegex(ValueError, "inconsistent judge"):
                run(folder, reference=ref, judge=judges, **self.options)
            with self.assertRaisesRegex(ValueError, "missing input"):
                run(folder, reference=ref, judge=self.judge, **self.options)
            second["domain"] = "different"
            with self.assertRaisesRegex(ValueError, "inconsistent scope"):
                run(folder, **self.options)

    def test_cli(self):
        cmd = [
            sys.executable,
            "-m",
            "sievol.reliability",
            TRACE,
            "--policy",
            EX / "evaluation-policy.json",
            "--scope",
            EX / "inspection-scope.json",
        ]
        output = subprocess.check_output(
            cmd
            + ["--reference", EX / "step-reference.json", "--judge", EX / "judge.json"]
        )
        self.assertEqual(json.loads(output), self.score())
        self.assertEqual(
            subprocess.run(
                cmd + ["--template", "--reference", EX / "step-reference.json"],
                capture_output=True,
            ).returncode,
            2,
        )
