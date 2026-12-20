import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from sievol.audit import audit
from sievol.dsh import (
    DshConversionError,
    DshRuntimeUnavailable,
    analyze,
    analyze_decisions,
)
from sievol.dsh_context import analyze_context

ROOT = Path(__file__).resolve().parents[1]
DSH = ROOT / "local/dsh/node_modules/@deepseek-ai"
CONTEXT = ROOT / "examples/sft/context.jsonl"


def legacy_session():
    header = dict(
        type="session",
        version=3,
        id="example",
        createdAt=10,
        cwd="/tmp",
        isSeeded=False,
        delegationDepth=0,
    )
    events = list(map(json.loads, CONTEXT.read_text().splitlines()))
    events[1]["data"]["message"]["source"] = {
        "kind": "plugin",
        "plugin": "@deepseek-ai/dsh-system-prompt",
    }
    message = events[6]["data"]["message"]
    message["role"] = "user"
    message["content"] = [
        dict(
            type="tool-result",
            toolCallId=message.pop("toolCallId"),
            content=message["content"],
            isError=True,
        )
    ]
    events.insert(0, dict(type="turn/start", time=90, data=dict(turn=1)))
    for i, event in enumerate(events):
        event["seq"] = i
    return [header, *events]


class AuditTests(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which("node") and (DSH / "dsh-session-store").is_dir(),
        "DSH runtime unavailable",
    )
    def test_bash_audit_counts_requests_and_types_separately(self):
        result = audit(ROOT / "tests/fixtures/shell.jsonl")
        hints = result["bash_file_hints"]
        self.assertEqual(hints["requests"], 1)
        self.assertEqual(hints["requests_with_absolute"], 0)
        self.assertEqual(hints["operands"], {"read": 1, "write": 1})
        self.assertEqual(hints["adjacent_links"], {})
        profile = result["bash_actions"]
        self.assertEqual(profile["requests"], 1)
        self.assertEqual(profile["specific_only"], 1)
        self.assertEqual(profile["specific_rate"], 1)
        self.assertEqual(
            profile["type_counts"], {"modify": 1, "verify": 1, "inspect": 1}
        )
        for raw in ("pytest", "note.txt", "test.log", "Command finished"):
            self.assertNotIn(raw, json.dumps(result))

    def test_no_files_and_all_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaisesRegex(ValueError, "no JSONL"):
                audit(path)
            (path / "private.jsonl").write_text("invalid private text")
            (path / "unsupported.jsonl").write_text('{"type":"session","version":99}')
            result = audit(path)
            self.assertEqual(result["file_failures"], {"invalid_session": 2})
            self.assertTrue(all(v is None for v in result["rates"].values()))
            self.assertNotIn("private", json.dumps(result))

    def test_missing_dependency_is_not_a_bad_export(self):
        with patch(
            "sievol.audit.analyze_context", side_effect=DshRuntimeUnavailable("Node.js")
        ):
            with self.assertRaises(DshRuntimeUnavailable):
                audit(CONTEXT)

    @unittest.skipUnless(
        shutil.which("node") and (DSH / "dsh-session-store").is_dir(),
        "DSH runtime unavailable",
    )
    def test_mixed_folder_counts_once_and_does_not_print_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name in ("private-a", "private-b"):
                shutil.copyfile(CONTEXT, path / (name + ".jsonl"))
            (path / "broken.jsonl").write_text("invalid")
            shutil.copyfile(ROOT / "tests/fixtures/decisions.jsonl", path / "gap.jsonl")
            result = audit(path)
        counts = result["counts"]
        self.assertEqual(counts["files"], 4)
        self.assertEqual(counts["duplicate_files"], 1)
        self.assertEqual(counts["sessions"], 2)
        self.assertEqual(counts["replayed_sessions"], 1)
        self.assertEqual(counts["requests"], 3)
        self.assertEqual(counts["tool_decisions"], 2)
        self.assertEqual(counts["structural_matches"], 1)
        self.assertEqual(result["rates"]["context_replay"], 0.5)
        self.assertEqual(result["file_failures"], {"invalid_session": 1})
        self.assertEqual(result["exclusion_reasons"]["permission_unknown"], 2)
        self.assertFalse(result["training_eligible"])
        for sensitive in ("private", "example.txt", "a.txt", '"read"', '"target"'):
            self.assertNotIn(sensitive, json.dumps(result))


@unittest.skipUnless(
    shutil.which("node") and (DSH / "dsh-session-format-v3-to-v4").is_dir(),
    "V3 decoder unavailable",
)
class LegacyTests(unittest.TestCase):
    def test_lift_nested_error_with_original_coordinates_and_identity(self):
        lines = list(map(json.dumps, legacy_session()))
        expected = (
            "sha256:" + hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
        )
        basic = analyze(lines)
        self.assertEqual(basic["counts"]["events"], 11)
        self.assertEqual(basic["counts"]["tool_error"], 1)
        replay = analyze_context(lines, split_keys=True)
        self.assertEqual(replay["trace_id"], expected)
        self.assertEqual(analyze_decisions(lines)["trace_id"], expected)
        first, second = replay["transitions"]
        self.assertEqual(first["seq"], 5)
        self.assertEqual(
            first["observation"][0],
            {"block": 0, "start_seq": 6, "seq": 7, "status": "tool_error"},
        )
        self.assertEqual(second["state"]["messages"][-1], {"seq": 7, "role": "tool"})
        self.assertNotIn("private result", json.dumps(replay))

    def test_inconsistent_call_reference_rejected(self):
        events = legacy_session()
        events[8]["data"]["message"]["content"][0]["toolCallId"] = "wrong"
        with self.assertRaises(DshConversionError):
            analyze_decisions(map(json.dumps, events))

    def test_non_standalone_or_gapped_log_rejected(self):
        for change in ("seed", "gap"):
            events = legacy_session()
            if change == "seed":
                events[0]["isSeeded"] = True
            else:
                del events[2]
            with self.assertRaises(DshConversionError):
                analyze_context(map(json.dumps, events), report_unavailable=True)
