import json
import unittest
from pathlib import Path

from sievol.dsh import analyze, analyze_decisions
from sievol.dsh_tools import classify


EXAMPLE = Path(__file__).resolve().parents[1] / "tests/fixtures/semantics.jsonl"


class VocabularyTests(unittest.TestCase):
    def test_operation_and_effect_are_independent(self):
        cases = [
            ("read", "read", "read_only"),
            ("read_image", "read", "unknown"),
            ("grep", "search", "read_only"),
            ("glob", "search", "read_only"),
            ("lsp", "search", "read_only"),
            ("web_search", "search", "external_request"),
            ("web_fetch", "read", "external_request"),
            ("write", "write", "state_change"),
            ("edit", "write", "state_change"),
            ("apply_patch", "write", "state_change"),
            ("session_send_message", "send", "external_message"),
            ("ask_user_question", "ask", "interaction"),
            ("present", "present", "state_change"),
        ]
        for name, op, effect in cases:
            with self.subTest(name=name):
                intent = classify(name, {})
                self.assertEqual(
                    (intent.operation, intent.potential_effect), (op, effect)
                )

    def test_editor_command_changes_effect(self):
        for command in ("insert", "create", "str_replace"):
            intent = classify("str_replace_editor", {"command": command})
            self.assertEqual(intent.potential_effect, "state_change")
        view = classify("str_replace_editor", {"command": "view"})
        self.assertEqual(view.potential_effect, "read_only")
        self.assertEqual(
            classify("str_replace_editor", {"command": []}).operation, "unknown"
        )

    def test_only_simple_test_commands_suggest_verification(self):
        for command in (
            "python3.12 -m unittest discover -s tests",
            "pytest -q",
            "go test ./...",
        ):
            intent = classify("bash", {"command": command})
            self.assertEqual(
                (intent.operation, intent.role, intent.potential_effect),
                ("execute", "verify", "unknown"),
            )
        for command in ("echo pytest", "pytest && echo done", "pytest\nnext", 1):
            self.assertEqual(classify("pwsh", {"command": command}).role, "execute")

    def test_unknown_names_and_non_object_arguments(self):
        for name in ("mcp__other__read", "Read", "please_write", " read"):
            self.assertEqual(classify(name, {}).operation, "unknown")
        for arguments, valid in (("{", False), ("null", True), ("[]", True)):
            block = dict(type="tool-call", id="c", name="write", arguments=arguments)
            event = {
                "seq": 0,
                "type": "assistant/message",
                "data": {"turn": 1, "step": 1, "message": {"content": [block]}},
            }
            action = analyze_decisions([json.dumps(event)])["transitions"][0]["action"][
                "requests"
            ][0]
            self.assertEqual(action["arguments_valid_json"], valid)
            self.assertEqual(action["semantics"]["operation"], "unknown")

    def test_goal_completion_is_only_an_intent(self):
        block = dict(
            type="tool-call",
            id="c",
            name="update_goal",
            arguments='{"action":"complete"}',
        )
        event = {
            "seq": 0,
            "type": "assistant/message",
            "data": {"turn": 1, "step": 1, "message": {"content": [block]}},
        }
        report = analyze_decisions([json.dumps(event)])
        row = report["transitions"][0]
        self.assertEqual(row["action"]["requests"][0]["semantics"]["role"], "terminate")
        self.assertEqual(row["observation"][0]["status"], "no_start_record")
        self.assertEqual(row["done"], "unknown")
        self.assertEqual(report["task_outcome"], "unknown")


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.events = [json.loads(line) for line in EXAMPLE.read_text().splitlines()]

    def report(self):
        return analyze_decisions(map(json.dumps, self.events))

    def semantics(self):
        return [
            r["action"]["requests"][0]["semantics"]
            for r in self.report()["transitions"]
        ]

    def change_call(self, seq, name, args):
        for block in (
            self.events[seq]["data"]["message"]["content"][0],
            self.events[seq + 1]["data"],
        ):
            block.update(name=name, arguments=json.dumps(args))

    def test_retry_repair_and_readback_have_distinct_evidence(self):
        first, retry, repair, readback = self.semantics()
        self.assertEqual(first["recovery_strategy"], "unknown")
        self.assertEqual(retry["recovery_strategy"], "retry_candidate")
        self.assertEqual(repair["recovery_strategy"], "repair_candidate")
        self.assertEqual(repair["role"], "repair")
        self.assertEqual(readback["role"], "verify")
        self.assertEqual(
            [s["prior_result_seq"] for s in self.semantics()], [None, 5, 10, 15]
        )
        self.assertTrue(
            all(row["reward"] is None for row in self.report()["transitions"])
        )

    def test_different_file_is_not_retry_or_repair(self):
        self.change_call(8, "write", {"file_path": "/other", "content": "Draft"})
        self.assertIsNone(self.semantics()[1]["prior_result_seq"])
        self.assertIsNone(self.semantics()[2]["prior_result_seq"])

    def test_pagination_is_not_recovery(self):
        for i, offset in [(3, 1), (8, 11)]:
            self.change_call(
                i, "read", {"file_path": "/note", "offset": offset, "limit": 10}
            )
        self.assertEqual(self.semantics()[1]["recovery_strategy"], "unknown")

    def test_key_order_does_not_change_retry(self):
        self.change_call(
            8, "write", {"content": "Draft", "file_path": "/example/note.txt"}
        )
        self.assertEqual(self.semantics()[1]["recovery_strategy"], "retry_candidate")

    def test_mismatched_start_suppresses_follow_up_rule(self):
        self.events[4]["data"]["arguments"] = '{"file_path":"/other","content":"Draft"}'
        self.assertIsNone(self.semantics()[1]["prior_result_seq"])

    def test_no_relation_without_clear_execution(self):
        for reason in (
            "interrupted",
            "outcome_unknown",
            "no_start",
            "no_result",
            "no_boundary",
        ):
            with self.subTest(reason=reason):
                events = self.events[:9]
                if reason == "interrupted":
                    events[3] = {
                        **events[3],
                        "data": {**events[3]["data"], "interrupted": True},
                    }
                elif reason == "outcome_unknown":
                    events[5] = {
                        **events[5],
                        "data": {
                            **events[5]["data"],
                            "error": {"code": "TOOL_OUTCOME_UNKNOWN"},
                        },
                    }
                elif reason == "no_start":
                    del events[4:6]
                elif reason == "no_result":
                    del events[5]
                else:
                    del events[7]
                report = analyze_decisions(map(json.dumps, events))
                self.assertIsNone(
                    report["transitions"][1]["action"]["requests"][0]["semantics"][
                        "prior_result_seq"
                    ]
                )

    def test_late_result_cannot_be_evidence(self):
        self.events[5], self.events[7] = self.events[7], self.events[5]
        self.events[5]["seq"], self.events[7]["seq"] = 5, 7
        self.assertIsNone(self.semantics()[1]["prior_result_seq"])

    def test_parallel_siblings_never_supply_each_other_evidence(self):
        blocks = self.events[3]["data"]["message"]["content"]
        blocks.append({**blocks[0], "id": "sibling"})
        report = self.report()
        for row in report["transitions"][:2]:
            for action in row["action"]["requests"]:
                self.assertIsNone(action["semantics"]["prior_result_seq"])

    def test_decision_does_not_use_own_result_and_no_payload_leaks(self):
        before = self.semantics()
        self.events[10]["data"]["message"]["isError"] = False
        self.events[10]["data"]["meta"] = {"reward": 0.95}
        self.assertEqual(before[:2], self.semantics()[:2])
        self.assertIsNone(self.semantics()[2]["prior_result_seq"])
        report = self.report()
        for row in report["transitions"]:
            self.assertNotIn("semantics", row["state"])
        for value in ("/example", "Draft", "0.95"):
            self.assertNotIn(value, json.dumps(report))
        self.assertNotIn("semantics", json.dumps(analyze(map(json.dumps, self.events))))
