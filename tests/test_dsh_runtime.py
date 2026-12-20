"""Optional end-to-end test against installed DSH packages."""

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from sievol.candidates import tool_selection_candidates
from sievol.dsh import analyze, analyze_decisions
from sievol.dsh_context import analyze_context
from sievol.feedback import with_feedback
from sievol.paths import with_dependencies

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    shutil.which("node")
    and (ROOT / "local/dsh/node_modules/@deepseek-ai/dsh-session-store").is_dir(),
    "optional DSH packages unavailable",
)
class RuntimeTests(unittest.TestCase):
    def test_interrupted_session(self):
        stream = subprocess.check_output(
            ["node", "tools/dsh-recovery.mjs"], cwd=ROOT, text=True
        )
        report = analyze(stream.splitlines())
        self.assertEqual(report["counts"]["calls"], 1)
        self.assertEqual(
            report["unstarted_requests"], [{"turn": 1, "step": 1, "seq": 4}]
        )
        self.assertEqual(
            report["calls"][0]["observation"],
            {"seq": 3, "status": "outcome_unknown"},
        )
        self.assertNotIn("tool_error", report["counts"])
        self.assertEqual(report["task_outcome"], "unknown")

        decisions = analyze_decisions(stream.splitlines())
        self.assertEqual(decisions["counts"]["matched_starts"], 1)
        self.assertEqual(decisions["unmatched_execution"], [])
        (row,) = decisions["transitions"]
        self.assertEqual(
            [item["status"] for item in row["observation"]],
            ["outcome_unknown", "not_started"],
        )
        state = analyze_context(stream.splitlines())["transitions"][0]["state"]
        self.assertIsNone(state["tools_ref"])
        self.assertIsNone(state["tool_count"])
        self.assertFalse(state["training_eligible"])

    def setUp(self):
        fixture = (ROOT / "examples/sft/context.jsonl").read_text(encoding="utf-8")
        self.events = [json.loads(line) for line in fixture.splitlines()]

    def states(self):
        report = analyze_context(map(json.dumps, self.events))
        return [row["state"] for row in report["transitions"]]

    def test_step_includes_new_header_and_omits_empty_system(self):
        first, second = self.states()
        self.assertEqual(first["step_start_seq"], 0)
        self.assertEqual(first["before_seq"], 4)
        self.assertEqual(first["messages"], [{"seq": 2, "role": "user"}])
        self.assertEqual(first["header_seq"], 3)
        self.assertEqual(first["tool_count"], 1)
        self.assertEqual(first["tools_ref"], second["tools_ref"])
        self.assertEqual([m["seq"] for m in second["messages"]], [2, 4, 6])
        for state in (first, second):
            self.assertEqual(state["visibility"], "replayed")
            self.assertFalse(state["training_eligible"])
            for marker in ("example.txt", "private result", "Read a file"):
                self.assertNotIn(marker, json.dumps(state))

    def test_later_tool_outcome_affects_only_later_message_history(self):
        first, second = self.states()
        self.events[6]["data"]["message"]["content"][0]["text"] = "late marker"
        changed_first, changed_second = self.states()
        self.assertEqual(first, changed_first)
        self.assertNotEqual(second["snapshot_ref"], changed_second["snapshot_ref"])

    def test_current_output_and_posthoc_feedback_do_not_enter_state(self):
        before = self.states()
        self.events[9]["data"]["message"]["content"][0]["text"] = "changed answer"
        self.events[6]["data"]["meta"] = {"reward": 0.95, "verdict": "passed"}
        self.assertEqual(before, self.states())

    def test_rewrite_and_header_change_are_local_to_future_decisions(self):
        before = self.states()
        replacement = json.loads(json.dumps(self.events[6]))
        replacement["sourceEventSeqs"] = [6]
        replacement.update(
            seq=10, surfaceOp={"op": "replace", "startSeq": 6, "endSeq": 6}
        )
        replacement["data"]["message"]["content"][0]["text"] = "redacted"
        self.events.extend(
            [
                replacement,
                {
                    "type": "step/start",
                    "seq": 11,
                    "time": 111,
                    "data": {"turn": 1, "step": 3},
                },
                {
                    "type": "request/header",
                    "seq": 12,
                    "time": 112,
                    "data": {
                        "reason": "change",
                        "header": {"config": {"provider": "local", "model": "fixture"}},
                    },
                },
            ]
        )
        last = json.loads(json.dumps(self.events[9]))
        last.update(seq=13, time=113)
        last["data"]["step"] = 3
        last["data"]["message"]["id"] = "last"
        self.events.append(last)
        states = self.states()
        self.assertEqual(states[:2], before)
        self.assertEqual([m["seq"] for m in states[2]["messages"]], [2, 4, 10, 9])
        self.assertEqual(states[2]["header_seq"], 12)
        self.assertEqual(states[2]["tool_count"], 0)
        self.assertNotEqual(states[2]["tools_ref"], states[0]["tools_ref"])

    def test_gap_fails_closed(self):
        del self.events[1]
        with self.assertRaisesRegex(ValueError, "DSH replay failed"):
            self.states()

    def test_projection_without_interpreter_fails_closed(self):
        self.events.append(
            {"type": "image/offload", "seq": 10, "time": 110, "data": {}}
        )
        with self.assertRaisesRegex(ValueError, "DSH replay failed"):
            self.states()

    def test_context_replay_preserves_action_annotations(self):
        events = (
            (ROOT / "tests/fixtures/semantics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        replayed = analyze_context(events)["transitions"]
        decisions = analyze_decisions(events)["transitions"]
        for replay, decision in zip(replayed, decisions, strict=True):
            self.assertEqual(
                replay["action"]["requests"], decision["action"]["requests"]
            )
            self.assertNotIn("semantics", replay["state"])
            self.assertFalse(replay["state"]["training_eligible"])

    def test_replayed_and_light_reports_share_only_retrospective_links(self):
        lines = (
            (ROOT / "tests/fixtures/semantics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        document = json.loads(
            (ROOT / "tests/fixtures/dependencies.json").read_text(encoding="utf-8")
        )
        light = with_dependencies(analyze_decisions(lines), document)
        replayed = with_dependencies(analyze_context(lines), document)
        self.assertEqual(replayed["path_analysis"], light["path_analysis"])
        for row in replayed["transitions"]:
            self.assertNotIn("path_analysis", row)
            self.assertNotIn("declared_links", row["state"])
            self.assertFalse(row["state"]["training_eligible"])

    def test_cross_tool_evidence_stays_outside_context(self):
        lines = (
            (ROOT / "tests/fixtures/resources.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        report = analyze_context(lines)
        self.assertEqual(
            report["path_analysis"], analyze_decisions(lines)["path_analysis"]
        )
        for row in report["transitions"]:
            self.assertFalse(row["state"]["training_eligible"])
            self.assertNotIn("resource_links", row["state"])

    def test_external_checks_stay_outside_context(self):
        lines = (
            (ROOT / "tests/fixtures/semantics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        document = json.loads(
            (ROOT / "tests/fixtures/feedback.json").read_text(encoding="utf-8")
        )
        replayed = analyze_context(lines)
        before = json.dumps(replayed["transitions"])
        result = with_feedback(replayed, document)
        light = with_feedback(analyze_decisions(lines), document)
        self.assertEqual(result["feedback"], light["feedback"])
        self.assertEqual(result["task_outcome"], "failed")
        self.assertEqual(json.dumps(result["transitions"]), before)
        for row in result["transitions"]:
            self.assertFalse(row["state"]["training_eligible"])

    def test_candidate_command_preserves_trace_and_support_only(self):
        args = [
            sys.executable,
            "-m",
            "sievol",
            "tests/fixtures/semantics.jsonl",
            "--sft-candidates",
            "--feedback",
            "tests/fixtures/feedback.json",
            "--review",
            "tests/fixtures/review.json",
        ]
        output = subprocess.check_output(args, cwd=ROOT, text=True)
        manifest = json.loads(output)
        self.assertEqual(
            manifest["counts"], {"decisions": 4, "candidates": 1, "excluded": 3}
        )
        (item,) = manifest["candidates"]
        self.assertEqual(item["decision_seq"], 18)
        self.assertEqual(item["input_ref"]["message_seqs"], [0, 3, 5, 8, 10, 13, 15])
        self.assertEqual(item["input_ref"]["header_seq"], 2)
        self.assertEqual(item["target"], ["read"])
        self.assertEqual(
            item["evidence"],
            [
                dict(
                    block=0,
                    tool_index=0,
                    start_seq=19,
                    result_seq=20,
                    support_indices=[0],
                )
            ],
        )
        self.assertFalse(item["training_eligible"])
        for marker in (
            "note.txt",
            "Draft",
            "Save the note",
            "write",
            "reward",
            "task_outcome",
            "read a file",
        ):
            self.assertNotIn(marker, output)
        report = analyze_context(
            (ROOT / "tests/fixtures/semantics.jsonl").read_text().splitlines()
        )
        self.assertEqual(manifest["trace_id"], report["trace_id"])
        state = report["transitions"][-1]["state"]
        for ref in ("snapshot_ref", "tools_ref"):
            self.assertEqual(item["input_ref"][ref], state[ref])

    def test_candidates_exclude_undeclared_deferred_or_ambiguous_tools(self):
        header = self.events[3]["data"]["header"]
        tool = header["tools"][0]
        for tools, reason in [
            ([dict(tool, name="other")], "undeclared_tool"),
            ([dict(tool, deferLoading=True)], "uncertain_tool_set"),
            ([tool, tool], "uncertain_tool_set"),
            (None, "missing_tools"),
        ]:
            with self.subTest(reason=reason):
                if tools is None:
                    del header["tools"]
                else:
                    header["tools"] = tools
                report = analyze_context(map(json.dumps, self.events))
                manifest = tool_selection_candidates(report)
                self.assertIn(reason, manifest["excluded"][0]["reasons"])

    def test_selected_tool_position_is_not_in_decision_state(self):
        tools = self.events[3]["data"]["header"]["tools"]
        tools.append(dict(tools[0], name="other"))
        before = analyze_context(map(json.dumps, self.events))["transitions"][0]
        self.events[4]["data"]["message"]["content"][0]["name"] = "other"
        self.events[5]["data"]["name"] = "other"
        after = analyze_context(map(json.dumps, self.events))["transitions"][0]
        self.assertEqual(before["state"], after["state"])
        self.assertEqual(before["evidence"]["declared_tool_indices"], [0])
        self.assertEqual(after["evidence"]["declared_tool_indices"], [1])

    def test_candidate_audit_on_gap_has_no_partial_context(self):
        del self.events[7]
        report = analyze_context(map(json.dumps, self.events), report_unavailable=True)
        manifest = tool_selection_candidates(report)
        self.assertIn("context_unavailable", manifest["excluded"][0]["reasons"])
        self.assertEqual(manifest["candidates"], [])
