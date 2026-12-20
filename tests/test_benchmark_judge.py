import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sievol.benchmark import benchmark
from sievol.local_judge import judge
from sievol.dsh import analyze_decisions
from sievol.evaluation import evaluate

EXAMPLES = Path(__file__).resolve().parents[1] / "tests/fixtures"


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.traces = Path(tmp.name) / "traces"
        self.snapshot = Path(tmp.name) / "verifier"
        self.traces.mkdir()
        self.snapshot.mkdir()

    def add(self, name, score, session="trajectory.jsonl"):
        folder = (
            EXAMPLES.parents[1] / "examples"
            if session == "recovery.jsonl"
            else EXAMPLES
        )
        for target in (self.traces, self.snapshot):
            (target / (name + ".jsonl")).write_bytes((folder / session).read_bytes())
        (self.snapshot / (name + ".txt")).write_bytes(score)

    def test_verified_reward_not_spread(self):
        self.add("one", b"0\n")
        self.add("two", b"1", "recovery.jsonl")
        report = benchmark(self.traces, self.snapshot)
        self.assertEqual(
            report["counts"], dict(positive=0, negative=1, withheld=1, process_scores=0)
        )
        self.assertFalse(report["training_eligible"])
        self.assertEqual(report, benchmark(self.traces, self.snapshot))
        self.assertNotIn("private", json.dumps(report))

    def test_success_and_reject_wrong_snapshot(self):
        self.add("one", b"1")
        self.assertEqual(benchmark(self.traces, self.snapshot)["counts"]["positive"], 1)
        (self.snapshot / "one.jsonl").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            benchmark(self.traces, self.snapshot)

    def test_missing_ambiguous_and_nonbinary(self):
        self.add("one", b"0.5")
        for data in [b"0.5", b"1 0", b""]:
            (self.snapshot / "one.txt").write_bytes(data)
            with self.assertRaises(ValueError):
                benchmark(self.traces, self.snapshot)
        (self.snapshot / "one.txt").unlink()
        with self.assertRaises(ValueError):
            benchmark(self.traces, self.snapshot)
        self.add("one", b"1")
        self.add("two", b"0")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            benchmark(self.traces, self.snapshot)
        with self.assertRaises(ValueError):
            benchmark(self.snapshot, self.snapshot)


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.report = analyze_decisions(
            (EXAMPLES / "trajectory.jsonl").read_text().splitlines()
        )
        self.answer = dict(
            model="qwen3:1.7b",
            done=True,
            done_reason="stop",
            message=dict(content=json.dumps({"verdict": "supported"})),
        )

    @patch("sievol.local_judge._request")
    def test_only_objective_and_action_types(self, request):
        request.side_effect = [{"details": {"family": "qwen3"}}, self.answer]
        response = judge(self.report, 4, 0, "Read the note")
        card = json.loads(request.call_args.args[2]["messages"][-1]["content"])
        self.assertEqual(
            card, {"objective": "Read the note", "action_types": ["inspect"]}
        )
        self.assertNotIn("private", str(request.call_args_list))
        self.assertNotIn("Read the note", json.dumps(response))
        self.assertEqual(
            evaluate(self.report, judge=response)["process"][0]["reason"], "judge_only"
        )

    @patch("sievol.local_judge._request")
    def test_reject_cloud_and_invalid_target(self, request):
        for kwargs in (dict(model="model:cloud"), dict(port=65536)):
            with self.assertRaises(ValueError):
                judge(self.report, 4, 0, "read", **kwargs)
        with self.assertRaises(ValueError):
            judge(self.report, 4, 1, "read")
        request.assert_not_called()
        request.return_value = {
            "remote_host": "example",
            "details": {"family": "model"},
        }
        with self.assertRaises(ValueError):
            judge(self.report, 4, 0, "read")
        self.assertEqual(request.call_count, 1)

    @patch("sievol.local_judge._request")
    def test_bad_response_does_not_issue_verdict(self, request):
        for bad in [
            dict(done=False),
            dict(done_reason="length"),
            dict(model="wrong"),
            dict(message={"content": "{}"}),
            dict(message={"content": '{"verdict":"pass"}'}),
        ]:
            request.side_effect = [
                {"details": {"family": "qwen3"}},
                dict(self.answer, **bad),
            ]
            with self.assertRaises(ValueError):
                judge(self.report, 4, 0, "read")
