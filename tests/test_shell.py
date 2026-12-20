"""Request-level hints never establish tool execution, outcome or training value."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sievol.dsh import analyze_decisions
from sievol.dsh_tools import classify
from sievol.semantics import annotate


def describe(command):
    intent = classify("bash", {"command": command})
    return annotate(intent, "bash", None, None)


class BashTests(unittest.TestCase):
    def test_literal_commands(self):
        examples = {
            "explore": ["pwd", "cd repo && ls -l", "command -v python3"],
            "inspect": [
                "git status",
                "cat file",
                "sed -n '1,4p' source",
                "pytest --help",
            ],
            "search": [
                "rg 'a|b' dir | head -10",
                "git grep needle",
                "find . -name foo",
            ],
            "modify": [
                "sed -i 's/x/y/' f",
                "echo value > result",
                "mkdir -p out",
                "ruff format src",
            ],
            "diagnose": ["ps aux", "journalctl -n 20"],
            "install": ["python3 -m pip install demo", "npm ci"],
            "build": ["make all", "cmake --build build", "cargo build"],
            "verify": [
                "timeout 60s pytest -q 2>&1 | tail -10",
                "npm run test",
                "go test ./...",
                "ruff check src",
            ],
            "execute": ["python3 other.py", "not_a_known_command", "echo pytest"],
        }
        for kind, commands in examples.items():
            for command in commands:
                with self.subTest(command=command):
                    result = describe(command)
                    self.assertEqual(result["action_types"], [kind])
                    self.assertEqual(result["potential_effect"], "unknown")
                    self.assertEqual(result["operation"], "execute")

    def test_chain_retains_order_and_repetition(self):
        result = describe("cd work && ls && rg x | head -4; cat f\ncat g && pytest")
        self.assertEqual(
            result["action_types"], ["explore", "search", "inspect", "verify"]
        )
        self.assertEqual(
            [p["command_index"] for p in result["action_evidence"]], [1, 2, 4, 5, 6]
        )
        self.assertEqual(result["role"], "execute")
        self.assertEqual(result["recovery_strategy"], "unknown")

    def test_heredoc_payload_is_never_a_command(self):
        command = "cd work && cat > report <<'END'\npytest\nls\nEND\ncat report"
        result = describe(command)
        self.assertEqual(result["action_types"], ["modify", "inspect"])
        self.assertEqual(
            [p["command_index"] for p in result["action_evidence"]], [1, 2]
        )
        self.assertEqual(
            describe("cat <<EOF\nmake test\nEOF")["action_types"], ["execute"]
        )

    def test_condition_is_not_a_reported_outcome(self):
        result = describe("make && pytest || cat log | grep error")
        self.assertEqual(
            [p["connector"] for p in result["action_evidence"]],
            ["entry", "on_success", "on_failure", "pipe"],
        )
        self.assertEqual(result["recovery_strategy"], "unknown")
        self.assertIsNone(result["prior_result_seq"])

    def test_comments_and_arguments_are_not_subcommands(self):
        for command in (
            "echo 'ls; pytest && cat file'",
            'echo "pytest | head"',
            "echo ok # && pytest",
            "bash -c 'pytest'",
            "printf foo\\;pytest",
        ):
            self.assertEqual(describe(command)["action_types"], ["execute"])
        self.assertEqual(describe("ls 2>/dev/null")["action_types"], ["explore"])
        self.assertEqual(
            describe("grep foo file >> log")["action_types"], ["search", "modify"]
        )

    def test_python_hints_are_syntax_only(self):
        command = """python3 - <<'PY'
text = open("private").read()
open("private", "w").write(text)
assert text
PY"""
        result = describe(command)
        self.assertEqual(result["action_types"], ["inspect", "modify", "verify"])
        self.assertEqual(
            [p["command_index"] for p in result["action_evidence"]], [0, 0, 0]
        )
        self.assertNotIn("private", json.dumps(result))
        for code in (
            "print('assert ls')",
            "# open('x')",
            "def unused():\n    assert False",
            "open('x', mode)",
            "syntax error",
        ):
            self.assertEqual(
                describe("python - <<'PY'\n" + code + "\nPY")["action_types"],
                ["execute"],
            )

    def test_no_shell_or_script_execution(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "marker"
            describe(f"touch '{target}'")
            describe(f"""python3 -c "open('{target}', 'w').write('x')" """)
            self.assertFalse(target.exists())

    def test_ambiguous_syntax_is_not_guessed(self):
        for command in (
            "pytest &&",
            "cat <<END\npytest",
            "<<END\npytest\nEND",
            "ls && if x; then pytest; fi",
            "echo $(pytest)",
            "cat <(ls)",
            "ls && 'unterminated",
            "cat <<A <<B\npytest\nB",
            "ls\0",
            "ls " * 25000,
            "ls;" * 129,
            None,
        ):
            with self.subTest(prefix=str(command)[:30]):
                self.assertEqual(describe(command)["action_types"], ["unknown"])

    def test_tool_output_cannot_alter_intent_or_leak_into_state(self):
        events = [
            json.loads(line)
            for line in (
                Path(__file__).resolve().parents[1] / "examples/sft/context.jsonl"
            )
            .read_text()
            .splitlines()
        ]
        for block in (events[4]["data"]["message"]["content"][0], events[5]["data"]):
            block.update(
                name="bash",
                arguments=json.dumps({"command": "cd secret_path && pytest"}),
            )
        before = analyze_decisions(map(json.dumps, events))
        events[6]["data"]["message"]["isError"] = True
        after = analyze_decisions(map(json.dumps, events))
        self.assertEqual(before["schema"], "sievol.trajectory")
        first = before["transitions"][0]
        self.assertNotEqual(
            first["observation"][0],
            after["transitions"][0]["observation"][0],
        )
        self.assertEqual(
            first["action"]["requests"][0]["semantics"],
            after["transitions"][0]["action"]["requests"][0]["semantics"],
        )
        self.assertEqual(
            first["action"]["requests"][0]["semantics"]["action_types"], ["verify"]
        )
        self.assertEqual(after["task_outcome"], "unknown")
        self.assertIsNone(first["reward"])
        self.assertNotIn("action_types", json.dumps(first["state"]))
        for raw in ("secret_path", "pytest", "private result"):
            self.assertNotIn(raw, json.dumps(after))

    def test_structured_tools_retain_base_action_when_role_changes(self):
        report = analyze_decisions(
            (Path(__file__).resolve().parents[1] / "tests/fixtures/semantics.jsonl")
            .read_text()
            .splitlines()
        )
        steps = [
            row["action"]["requests"][0]["semantics"] for row in report["transitions"]
        ]
        self.assertEqual(
            [s["action_types"] for s in steps], [["modify"]] * 3 + [["inspect"]]
        )
        self.assertEqual(steps[-1]["role"], "verify")
        self.assertEqual(steps[-1]["action_evidence"][0]["rule"], "dsh.file_read")
        self.assertEqual(steps[2]["role"], "repair")
