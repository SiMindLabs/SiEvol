"""Only synthetic reviews. Never promote missing data or rewrite existing judgments."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from sievol.evidence import read_evidence
from sievol.sft_dataset import prepare
from sievol.sft_review import inspect, apply_review

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    shutil.which("node")
    and (ROOT / "local/dsh/node_modules/@deepseek-ai/dsh-session-store").is_dir(),
    "optional DSH packages unavailable",
)
class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "out"
        self.path = self.base / "batch.json"
        source = ROOT / "examples/sft/dataset.json"
        self.config = read_evidence(source)
        for entry in self.config["sessions"]:
            for key, value in entry.items():
                if key != "task_group":
                    entry[key] = str(source.parent / value)
        self.first = self.config["sessions"][0]
        self.original = deepcopy(self.first)
        del self.first["review"], self.first["feedback"]

    def queue(self):
        self.path.write_text(json.dumps(self.config))
        return inspect(self.path)[0]

    def test_only_human_gaps_and_no_bodies(self):
        form = self.queue()
        self.assertEqual(form["counts"], dict(ready=1, excluded=1, blocked=3, review=1))
        self.assertEqual(form["blocked_reasons"], dict(request_unverified=3))
        self.assertNotIn("example.txt", json.dumps(form))
        self.assertNotIn("private", json.dumps(form))
        (item,) = form["items"]
        self.assertEqual(item["decision_seq"], 4)
        self.assertEqual(
            item["blocks"][0]["answers"],
            dict(tool_selection="unknown", arguments="unknown"),
        )
        result = apply_review(self.path, form, self.out)
        self.assertEqual(result["counts"]["ready"], 1)
        self.assertNotIn(
            "review", read_evidence(self.out / "request.json")["sessions"][0]
        )
        with self.assertRaises(FileExistsError):
            apply_review(self.path, form, self.out)

    def test_completed_review_back_to_dataset(self):
        form = self.queue()
        item = form["items"][0]
        item["access"].update(permission="allowed", sensitivity="cleared")
        item["blocks"][0]["answers"].update(
            tool_selection="supported", arguments="supported"
        )
        result = apply_review(self.path, form, self.out)
        self.assertEqual(result["counts"]["ready"], 2)
        self.assertEqual(inspect(self.out / "request.json")[0]["counts"]["review"], 0)
        self.assertEqual(prepare(self.out / "request.json")[0]["counts"]["built"], 2)
        self.assertEqual(read_evidence(self.path), self.config)

    def test_rule_support_not_upgraded_and_known_fields_preserved(self):
        feedback = read_evidence(Path(self.original["feedback"]))
        feedback["decision_checks"][1]["source"] = "rule"
        self.first["feedback"] = "votes.json"
        (self.base / "votes.json").write_text(json.dumps(feedback))
        self.first["review"] = self.original["review"]
        form = self.queue()
        item = form["items"][0]
        self.assertEqual(item["access"], {})
        self.assertEqual(item["blocks"][0]["answers"], {"arguments": "unknown"})
        item["blocks"][0]["answers"]["arguments"] = "contradicted"
        result = apply_review(self.path, form, self.out)
        self.assertEqual(result["counts"]["ready"], 1)
        new = read_evidence(self.out / "0-feedback.json")["decision_checks"]
        self.assertEqual(new[:-1], feedback["decision_checks"])
        self.assertEqual(new[-1]["source"], "human_review")
        self.assertEqual(new[-1]["verdict"], "contradicted")
        self.assertEqual(
            inspect(self.out / "request.json")[0]["blocked_reasons"][
                "arguments_conflict"
            ],
            1,
        )

    def test_redirection_invalid_vote_and_stale_evidence_fail_closed(self):
        form = self.queue()
        for field, value in (
            ("session", False),
            ("decision_seq", 9),
            ("blocks", []),
            ("access", {"permission": "yes"}),
        ):
            changed = deepcopy(form)
            changed["items"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                apply_review(self.path, changed, self.out)
        self.first["review"] = self.original["review"]
        self.queue()
        with self.assertRaises(ValueError):
            apply_review(self.path, form, self.out)
        self.assertFalse(self.out.exists())

    def test_duplicate_session_rejected(self):
        self.config["sessions"].append(self.first)
        with self.assertRaisesRegex(ValueError, "duplicate trace"):
            self.queue()
