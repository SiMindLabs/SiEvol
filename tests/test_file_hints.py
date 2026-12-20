import hashlib
import json
import unittest
from pathlib import Path

from sievol.dsh import analyze_decisions
from sievol.dsh_tools import classify
from sievol.semantics import annotate

EXAMPLES = Path(__file__).resolve().parents[1] / "tests/fixtures"


def hints(command):
    intent = classify("bash", {"command": command})
    return annotate(intent, "bash", None, None)["file_hints"]


class FileHintTests(unittest.TestCase):
    def setUp(self):
        lines = (EXAMPLES / "semantics.jsonl").read_text().splitlines()
        self.events = list(map(json.loads, lines[:12]))
        self.command(3, "echo hello > /secret")
        self.command(8, "cat /secret")

    def command(self, seq, command):
        for item in (
            self.events[seq]["data"]["message"]["content"][0],
            self.events[seq + 1]["data"],
        ):
            item.update(name="bash", arguments=json.dumps(dict(command=command)))

    def report(self):
        return analyze_decisions(map(json.dumps, self.events))

    def links(self):
        return self.report()["path_analysis"]["file_hint_links"]

    def test_command_positions_and_file_operands(self):
        found = hints(
            "cd work && cat '/a b' > out; python3 /tmp/test.py || tail -n 4 /log"
        )
        self.assertEqual(
            [(h["command_index"], h["access"], h["absolute"]) for h in found],
            [
                (1, "write", False),
                (1, "read", True),
                (2, "run", True),
                (3, "read", True),
            ],
        )
        self.assertEqual(hints("sed -n '1,5p' /file")[0]["access"], "read")
        self.assertEqual(hints("wc < /input")[0]["rule"], "bash.stdin")

    def test_python_hints_without_source_text(self):
        found = hints("""python - <<'PYTHON'
Path('/secret').read_text()
open('other', 'w').write('x')
open(another)
def unused():
    open('/ignored')
PYTHON""")
        self.assertEqual(
            [(h["access"], h["absolute"]) for h in found],
            [("read", True), ("write", False)],
        )
        self.assertNotIn("secret", json.dumps(found))

    def test_no_expansion_guessing_or_partial_parse(self):
        for command in (
            "cat /tmp/$var",
            "cat /tmp/*",
            "cat /x/../y",
            "cat /dev/null",
            "echo 'cat /literal'",
            "cat /p && $(unknown)",
            "cat /p; if false; then cat /x; fi",
            "cat /p |",
        ):
            with self.subTest(command=command):
                self.assertEqual(hints(command), [])

    def test_only_request_overlap_even_when_tools_report_errors(self):
        report = self.report()
        paths = report["path_analysis"]
        (link,) = paths["file_hint_links"]
        self.assertEqual(
            link["from"],
            dict(result_seq=5, hint_index=0, command_index=0, access="write"),
        )
        self.assertEqual(
            link["to"],
            dict(result_seq=10, hint_index=0, command_index=0, access="read"),
        )
        for key in (
            "candidate_links",
            "resource_links",
            "recoveries",
            "reported_failure_origins",
        ):
            self.assertEqual(paths[key], [])
        self.assertNotIn("/secret", json.dumps(report))
        self.assertNotIn(hashlib.sha256(b"/secret").hexdigest(), json.dumps(report))
        for row in report["transitions"]:
            self.assertNotIn("file_hints", row["state"])
            self.assertIsNone(row["reward"])

    def test_ambiguous_or_relative_references_do_not_link(self):
        for cmd in (
            "cat /other",
            "cat /secret /secret",
            "cat /secret > /secret",
            "cp /other /secret",
        ):
            self.command(8, cmd)
            self.assertEqual(self.links(), [])
        self.command(3, "echo hello > relative")
        self.command(8, "cat relative")
        self.assertEqual(self.links(), [])

    def test_no_link_after_gap_or_argument_mismatch(self):
        self.events[9]["data"]["arguments"] = '{"command":"cat /elsewhere"}'
        self.assertEqual(self.links(), [])
        self.command(8, "cat /secret")
        del self.events[6]
        self.assertEqual(self.links(), [])

    def test_link_indexes_specific_hint_and_command(self):
        self.command(3, "cat /other; echo hello > /secret")
        (link,) = self.links()
        self.assertEqual(link["from"]["command_index"], 1)
        self.assertEqual(link["from"]["hint_index"], 1)

    def test_parallel_targets_are_ambiguous_even_with_reversed_results(self):
        events = list(
            map(json.loads, (EXAMPLES / "file-hints.jsonl").read_text().splitlines())
        )
        blocks = events[4]["data"]["message"]["content"]
        blocks.append(dict(blocks[0], id="other"))
        start = json.loads(json.dumps(events[5]))
        start["data"]["callId"] = "other"
        result = json.loads(json.dumps(events[6]))
        message = result["data"]["message"]
        message.update(id="another", toolCallId="other")
        message["source"]["callId"] = "other"
        events[6:6] = [start, result]
        for seq, event in enumerate(events):
            event["seq"] = seq
        report = analyze_decisions(map(json.dumps, events))
        self.assertEqual(report["transitions"][0]["done"], "continuing")
        self.assertEqual(report["path_analysis"]["file_hint_links"], [])

    def test_example_link_has_no_recovery_or_readback_claim(self):
        report = analyze_decisions(
            (EXAMPLES / "file-hints.jsonl").read_text().splitlines()
        )
        analysis = report["path_analysis"]
        (link,) = analysis["file_hint_links"]
        self.assertEqual([link[end]["result_seq"] for end in ("from", "to")], [6, 11])
        self.assertEqual(analysis["recoveries"], [])
        self.assertEqual(analysis["resource_links"], [])
        self.assertNotIn("/example/note.txt", json.dumps(report))
