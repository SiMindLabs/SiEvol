"""Exercise the offline comparison against a synthetic session, without a model."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from sievol.next_tool_call import screen

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    shutil.which("node")
    and (ROOT / "local/dsh/node_modules/@deepseek-ai/dsh-session-store").is_dir(),
    "optional DSH packages unavailable",
)
class CaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.proof = self.directory / "requests.json"
        lines = (ROOT / "examples/sft/context.jsonl").read_text().splitlines()
        events = [json.loads(line) for line in lines]
        system = events[1]["data"]["message"]
        system["content"] = [dict(type="text", text="Test")]
        user = events[2]["data"]
        header = events[3]["data"]["header"]
        model = dict(provider="ollama", model="qwen3:latest")
        header["config"] = model
        for i in (4, 9):
            events[i]["data"]["message"]["source"].update(model)
        events.append(
            dict(seq=10, time=110, type="step/end", data=dict(turn=1, step=2))
        )
        events.append(
            dict(
                seq=11,
                time=111,
                type="turn/end",
                data=dict(turn=1, reason=dict(kind="completed")),
            )
        )
        tools = header["tools"]
        initial = [system, user]
        history = initial + [events[i]["data"]["message"] for i in (4, 6)]
        definitions = [dict(type="function", function=tools[0])]
        prefix = [
            dict(role="system", content="Test"),
            dict(role="user", content="Inspect example.txt"),
        ]
        call = dict(
            role="assistant",
            content="",
            tool_calls=[dict(function=dict(name="read", arguments={}))],
        )
        followup = prefix + [call, dict(role="tool", content="private result")]
        self.logs = dict(
            session=events,
            adapter=[
                dict(n=1, messages=initial, tools=tools),
                dict(n=2, messages=history, tools=tools),
            ],
            http=[
                dict(n=1, messages=prefix, tools=definitions),
                dict(n=2, messages=followup, tools=definitions),
            ],
            answer=[
                dict(n=1, message=call, done_reason="stop"),
                dict(
                    n=2,
                    message=dict(role="assistant", content="Done"),
                    done_reason="stop",
                ),
            ],
        )

    def compare(self):
        for name, rows in self.logs.items():
            (self.directory / (name + ".jsonl")).write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
        return subprocess.run(
            ["node", ROOT / "tests/dsh-live/compare.mjs", self.directory, "--write"],
            capture_output=True,
            text=True,
        )

    def test_binds_each_request_and_refuses_overwrite(self):
        result = self.compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        proof = json.loads(self.proof.read_text())
        self.assertEqual([r["decision_seq"] for r in proof["records"]], [4, 9])
        report = screen(
            (self.directory / "session.jsonl").read_text().splitlines(), requests=proof
        )
        self.assertEqual(report["counts"]["ready"], 0)
        self.assertNotIn("request_unverified", report["reason_counts"])
        self.assertNotEqual(self.compare().returncode, 0)

    def assert_rejected(self, reason):
        result = self.compare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertNotIn("private result", result.stderr + result.stdout)
        self.assertFalse(self.proof.exists())

    def test_future_result(self):
        self.logs["http"][0]["messages"].append(
            dict(role="tool", content="private result")
        )
        self.assert_rejected("HTTP history")

    def test_injected_adapter_message(self):
        self.logs["adapter"][1]["messages"].append(dict(role="system", content=[]))
        self.assert_rejected("DSH replay")

    def test_missing_tool(self):
        self.logs["http"][1]["tools"] = []
        self.assert_rejected("HTTP tools")

    def test_changed_answer(self):
        self.logs["answer"][1]["message"]["content"] = "different"
        self.assert_rejected("response")

    def test_incomplete_turn(self):
        self.logs["session"].pop()
        self.assert_rejected("incomplete session")

    def test_multiblock_system_and_explicit_tool_error(self):
        self.logs["session"][1]["data"]["message"]["content"].append(
            dict(type="text", text="Follow")
        )
        self.logs["session"][6]["data"]["message"]["isError"] = True
        self.logs["http"][0]["messages"][0]["content"] = "Test\n\nFollow"
        self.logs["http"][1]["messages"][-1]["content"] = "[tool_error] private result"
        result = self.compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(self.proof.read_text())["projection"], "dsh_ollama_local"
        )

    def test_error_flag_dropped(self):
        self.logs["session"][6]["data"]["message"]["isError"] = True
        self.assert_rejected("unsupported projection")

    def test_wrong_system_separator(self):
        self.logs["session"][1]["data"]["message"]["content"].append(
            dict(type="text", text="Follow")
        )
        self.logs["http"][0]["messages"][0]["content"] = "Test\nFollow"
        self.assert_rejected("HTTP message")

    def test_verify_sample_requires_review_and_keeps_body_private(self):
        result = self.compare()
        self.assertEqual(result.returncode, 0, result.stderr)
        trace_id = json.loads(self.proof.read_text())["trace_id"]

        def verify():
            return subprocess.run(
                [
                    "node",
                    ROOT / "tests/dsh-live/compare.mjs",
                    self.directory,
                    "--verify-sample",
                    "4",
                ],
                capture_output=True,
                text=True,
            )

        for key in ("policy", "feedback", "scope", "review"):
            name = "context-review" if key == "review" else "context-call-" + key
            doc = json.loads((ROOT / "examples/sft" / (name + ".json")).read_text())
            if "trace_id" in doc:
                doc["trace_id"] = trace_id
            path = self.directory / (key + ".json")
            if key == "review":
                withheld = json.loads(json.dumps(doc))
                withheld["reviews"][0]["permission"] = "unknown"
                path.write_text(json.dumps(withheld))
                self.assertNotEqual(verify().returncode, 0)
            path.write_text(json.dumps(doc))
        result = verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["verified_sample"], 4)
        self.assertNotIn("example.txt", result.stdout + result.stderr)
