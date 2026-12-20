import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sievol.dsh_context import analyze_context
from sievol.evidence import document_id, read_evidence
from sievol.feedback import with_feedback
from sievol.sft_split import build_split, split_from_file

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "tests/fixtures"


def session(trace, task, *choices, permission="allowed"):
    rows, checks, reviews = [], [], []
    for i, (history, tools, name) in enumerate(choices):
        seq = 10 + i * 5
        rows.append(
            {
                "seq": seq,
                "metadata": {"turn": 1, "step": i},
                "quality": {"interrupted": False},
                "state": {
                    "visibility": "replayed",
                    "messages": [{"seq": 0, "role": "user"}],
                    "before_seq": seq,
                    "step_start_seq": seq - 1,
                    "header_seq": 1,
                    "tool_scope": "static",
                    "tool_count": 2,
                    "snapshot_ref": document_id([trace, seq]),
                    "tools_ref": document_id(tools),
                    "history_key": history,
                    "tools_key": tools,
                },
                "evidence": {"declared_tool_indices": [int(name == "write")]},
                "action": {
                    "type": "tool_calls",
                    "requests": [{"block": 0, "name": name}],
                },
                "observation": [
                    {
                        "block": 0,
                        "start_seq": seq + 1,
                        "seq": seq + 2,
                        "status": "no_error_reported",
                    }
                ],
            }
        )
        checks.append(
            dict(
                decision_seq=seq,
                block=0,
                aspect="tool_selection",
                source="rule",
                verdict="supported",
            )
        )
        reviews.append(
            dict(decision_seq=seq, permission=permission, sensitivity="cleared")
        )
    report = dict(
        schema="sievol.trajectory",
        source="fixture",
        trace_id=trace,
        transitions=rows,
        unmatched_execution=[],
    )
    report = with_feedback(
        report,
        dict(
            schema="sievol.feedback",
            trace_id=trace,
            decision_checks=checks,
            task_checks=[],
        ),
    )
    return (
        task,
        report,
        dict(schema="sievol.candidate-review", trace_id=trace, reviews=reviews),
    )


class SplitTests(unittest.TestCase):
    def test_order_independent_grouping_and_provenance(self):
        sessions = [
            session(str(i), str(i // 2), (f"h{i}", "tools", "read")) for i in range(10)
        ]
        result = build_split(sessions, 42, 20)
        self.assertEqual(result, build_split(reversed(sessions), 42, 20))
        self.assertEqual(
            result["counts"],
            dict(
                sessions=10,
                decisions=10,
                active_groups=5,
                eval_groups=1,
                train=8,
                eval=2,
                excluded=0,
            ),
        )
        self.assertEqual(len({int(c["trace_id"]) // 2 for c in result["eval"]}), 1)
        self.assertTrue(
            all(not c["training_eligible"] for c in result["train"] + result["eval"])
        )
        self.assertFalse(result["training_eligible"])
        identity = result.pop("split_id")
        self.assertEqual(identity, document_id(result))

    def test_transitive_overlap_with_different_tool_declarations(self):
        sessions = [
            session("a", "one", ("h1", "x", "read")),
            session("b", "two", ("h1", "y", "read"), ("h2", "x", "read")),
            session("c", "three", ("h2", "y", "write")),
            session("d", "three", ("h3", "x", "write")),
            session("e", "other", ("h4", "x", "read")),
        ]
        result = build_split(sessions, 5, 50)
        self.assertEqual(result["counts"]["active_groups"], 2)
        self.assertEqual(result["counts"]["excluded"], 0)
        self.assertEqual(
            [
                {c["trace_id"] for c in result[side]}
                for side in ("train", "eval")
                if len(result[side]) > 1
            ],
            [{"a", "b", "c", "d"}],
        )
        self.assertEqual(result, build_split(reversed(sessions), 5, 50))

    def test_deduplicate_before_split_and_keep_stable_representative(self):
        choice = ("history", "tools", "read")
        sessions = [session("z", "z", choice), session("a", "a", choice, choice)]
        result = build_split(sessions, 1, 90)
        self.assertEqual(result["status"], "insufficient_groups")
        self.assertEqual(result["eval"], [])
        self.assertEqual(
            [(c["trace_id"], c["decision_seq"]) for c in result["train"]], [("a", 10)]
        )
        self.assertEqual(
            [e["reasons"] for e in result["excluded"]], [["duplicate_candidate"]] * 2
        )
        self.assertEqual(result, build_split(reversed(sessions), 1, 90))

    def test_conflict_not_hidden_by_local_exclusion(self):
        read = ("h", "t", "read")
        result = build_split(
            [session("a", "one", read, ("h", "t", "write")), session("b", "two", read)],
            1,
            20,
        )
        self.assertEqual(result["counts"]["active_groups"], 0)
        self.assertEqual(result["train"] + result["eval"], [])
        self.assertEqual(
            [e["reasons"] for e in result["excluded"]], [["conflicting_targets"]] * 3
        )

    def test_denied_bridge_neither_groups_nor_competes(self):
        sessions = [
            session("a", "one", ("h1", "t", "read")),
            session("b", "two", ("h2", "t", "read")),
            session(
                "c",
                "secret",
                ("h1", "t", "write"),
                ("h2", "t", "write"),
                permission="denied",
            ),
        ]
        result = build_split(sessions, 0, 50)
        self.assertEqual(result["status"], "split")
        self.assertEqual(
            [e["reasons"] for e in result["excluded"]], [["permission_denied"]] * 2
        )
        for marker in ("write", "secret", "history_key", "tools_key"):
            self.assertNotIn(marker, json.dumps(result))

    def test_second_check_rejects_broken_partition(self):
        sessions = [
            session("a", "one", ("shared", "x", "read")),
            session("b", "two", ("shared", "y", "read")),
        ]
        with patch("sievol.sft_split._components", return_value={"a": "a", "b": "b"}):
            with self.assertRaisesRegex(ValueError, "overlap"):
                build_split(sessions, 0, 50)

    def test_invalid_identity_or_parameters(self):
        entry = session("a", "group", ("h", "x", "read"))
        for sessions, seed, percent in [
            ([], 0, 10),
            ([entry, entry], 0, 10),
            ([entry], True, 10),
            ([entry], 0, 0),
            ([entry], 0, 100),
            ([session("a", " ")], 0, 50),
        ]:
            with self.assertRaises(ValueError):
                build_split(sessions, seed, percent)
        del entry[1]["transitions"][0]["state"]["history_key"]
        with self.assertRaisesRegex(ValueError, "normalized"):
            build_split([entry], 0, 10)

    def test_invalid_request(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            request = read_evidence(EXAMPLES / "sft-split.json")
            for entries in [
                [],
                [{"session": "x"}],
                [dict(request["sessions"][0], task_group="")],
            ]:
                path.write_text(json.dumps(dict(request, sessions=entries)))
                with self.assertRaises(ValueError):
                    split_from_file(path)


@unittest.skipUnless(
    shutil.which("node")
    and (ROOT / "local/dsh/node_modules/@deepseek-ai/dsh-session-store").is_dir(),
    "optional DSH packages unavailable",
)
class SplitRuntimeTests(unittest.TestCase):
    def test_example_cli_and_privacy(self):
        command = [
            sys.executable,
            "-m",
            "sievol",
            "tests/fixtures/sft-split.json",
            "--sft-split",
        ]
        output = subprocess.check_output(command, cwd=ROOT, text=True)
        result = json.loads(output)
        self.assertEqual(result, split_from_file(EXAMPLES / "sft-split.json"))
        self.assertEqual(
            result["counts"],
            dict(
                sessions=2,
                decisions=6,
                active_groups=2,
                eval_groups=1,
                train=1,
                eval=1,
                excluded=4,
            ),
        )
        for marker in (
            "inspect-file",
            "save-note",
            "private result",
            "example.txt",
            "jsonl",
            "Draft",
            "history_key",
        ):
            self.assertNotIn(marker, output)

    def test_new_message_and_call_ids_deduplicate_without_losing_content(self):
        lines = (EXAMPLES / "semantics.jsonl").read_text().splitlines()
        events = list(map(json.loads, lines))
        for event in events:
            data = event["data"]
            message = data.get("message", data)
            if "id" in message:
                message["id"] += "-copy"
            if event["type"] == "tool/call":
                data["callId"] += "-copy"
            elif event["type"] == "tool/result":
                message["toolCallId"] += "-copy"
                message["source"]["callId"] += "-copy"
            for block in message.get("content", []):
                if block["type"] == "tool-call":
                    block["id"] += "-copy"

        def prepared(group, events):
            report = analyze_context(events, split_keys=True)
            feedback = read_evidence(EXAMPLES / "feedback.json")
            review = read_evidence(EXAMPLES / "review.json")
            feedback["trace_id"] = review["trace_id"] = report["trace_id"]
            return group, with_feedback(report, feedback), review

        original = prepared("one", lines)
        copied = prepared("two", map(lambda x: json.dumps(x, sort_keys=True), events))
        result = build_split([original, copied], 42, 20)
        self.assertEqual(result["counts"]["train"], 1)
        self.assertEqual(result["counts"]["eval"], 0)
        self.assertEqual(
            sum("duplicate_candidate" in e["reasons"] for e in result["excluded"]), 1
        )
        events[10]["data"]["message"]["content"][0]["text"] = "different observation"
        changed = prepared("three", map(json.dumps, events))
        self.assertEqual(build_split([original, changed], 42, 20)["status"], "split")
