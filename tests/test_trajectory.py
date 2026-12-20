import json
import shutil
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.audit import audit
from sievol.dsh import analyze_decisions
from sievol.dsh_context import analyze_context
from sievol.feedback import with_feedback
from sievol.trajectory import Transition

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "tests/fixtures/trajectory.jsonl"
REWARDS = ROOT / "tests/fixtures/rewards.json"
DSH = ROOT / "local/dsh/node_modules/@deepseek-ai/dsh-session-store"


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.lines = EXAMPLE.read_text().splitlines()
        self.events = list(map(json.loads, self.lines))
        self.report = analyze_decisions(self.lines)
        self.feedback = json.loads(REWARDS.read_text())

    def read(self, events):
        return analyze_decisions(map(json.dumps, events))

    def test_one_contract_and_explicit_state_reference(self):
        first, last = self.report["transitions"]
        self.assertEqual(self.report["schema"], "sievol.trajectory")
        self.assertFalse(self.report["context_replayed"])
        self.assertEqual(set(first), Transition.__required_keys__)
        self.assertEqual(first.keys(), last.keys())
        self.assertEqual(first["action"]["type"], "tool_calls")
        self.assertNotIn("observation", first["action"]["requests"][0])
        self.assertEqual(
            first["observation"],
            [dict(block=0, start_seq=5, seq=6, status="no_error_reported")],
        )
        self.assertEqual(first["next_state"], {"decision_seq": last["seq"]})
        self.assertEqual(first["done"], "continuing")
        self.assertEqual(last["action"], dict(type="message", requests=[]))
        self.assertEqual(last["observation"], [])
        self.assertIsNone(last["quality"]["execution_complete"])
        self.assertIsNone(last["next_state"])
        self.assertEqual(last["evidence"]["turn_end_seq"], 11)
        self.assertIsNone(last["metadata"]["policy_ref"])
        self.assertTrue(first["metadata"]["model_ref"].startswith("sha256:"))
        self.assertNotIn("fixture", json.dumps(self.report))

    @unittest.skipUnless(
        shutil.which("node") and DSH.is_dir(), "DSH runtime unavailable"
    )
    def test_replay_resolves_next_state_without_exposing_current_result(self):
        report = analyze_context(self.lines)
        self.assertTrue(report["context_replayed"])
        self.assertEqual(report["schema"], self.report["schema"])
        first, last = report["transitions"]
        self.assertEqual(first["next_state"], {"decision_seq": last["seq"]})
        self.assertEqual([m["seq"] for m in first["state"]["messages"]], [2])
        self.assertEqual([m["seq"] for m in last["state"]["messages"]], [2, 4, 6])
        for basic, replayed in zip(
            self.report["transitions"], report["transitions"], strict=True
        ):
            self.assertEqual(basic["state"].keys(), replayed["state"].keys())
            for key in basic.keys() - {"state", "evidence"}:
                self.assertEqual(basic[key], replayed[key])
        self.assertEqual(
            audit(EXAMPLE)["transition_summary"],
            {"done": {"continuing": 1, "completed": 1}, "linked_next_states": 1},
        )

    def test_no_link_when_evidence_is_ambiguous(self):
        for reason in (
            "turn",
            "gap",
            "late",
            "missing",
            "interrupted",
            "header",
            "skipped_step",
        ):
            with self.subTest(reason=reason):
                events = deepcopy(self.events[:10])
                if reason in ("turn", "skipped_step"):
                    for event in events[8:10]:
                        event["data"].update(
                            {"turn": 2} if reason == "turn" else {"step": 3}
                        )
                elif reason == "gap":
                    del events[7]
                elif reason == "late":
                    events[6], events[8] = events[8], events[6]
                    events[6]["seq"], events[8]["seq"] = 6, 8
                elif reason == "missing":
                    events[6]["type"] = "other"
                elif reason == "interrupted":
                    events[4]["data"]["interrupted"] = True
                elif reason == "header":
                    events[7]["type"] = "request/header"
                first, last = self.read(events)["transitions"]
                self.assertEqual(first["done"], "unknown")
                self.assertIsNone(first["next_state"])
                self.assertEqual(last["done"], "unknown")
                if reason == "missing":
                    self.assertFalse(first["quality"]["execution_complete"])

    def test_turn_end_is_not_acceptance_or_reward(self):
        for reason, done in (
            ("completed", "completed"),
            ("error", "error"),
            ("blocked", "error"),
            ("aborted", "truncated"),
            ("max-tokens", "truncated"),
            ("forked", "truncated"),
            ("interrupted", "truncated"),
            ("private_plugin", "unknown"),
        ):
            with self.subTest(reason=reason):
                self.events[-1]["data"]["reason"]["kind"] = reason
                report = self.read(self.events)
                last = report["transitions"][-1]
                self.assertEqual(last["done"], done)
                self.assertIsNone(last["reward"])
                self.assertIsNone(last["next_state"])
                self.assertEqual(report["task_outcome"], "unknown")
                self.assertNotIn("private_plugin", json.dumps(report))

    def test_terminal_evidence_cannot_cross_missing_step_or_gap(self):
        for change in ("gap", "step", "turn"):
            events = deepcopy(self.events)
            if change == "gap":
                del events[-2]
            elif change == "step":
                events[-2].update(type="step/start", data=dict(turn=1, step=3))
            else:
                events[-1]["data"]["turn"] = 2
            last = self.read(events)["transitions"][-1]
            self.assertEqual(last["done"], "unknown")
            self.assertIsNone(last["evidence"]["turn_end_seq"])

    def test_closed_turn_rejects_duplicates_and_new_decisions(self):
        for event in (self.events[-1], self.events[9]):
            with self.assertRaisesRegex(ValueError, "turn end"):
                self.read([*self.events, dict(event, seq=12)])

    def test_rewards_are_explicit_reversible_and_isolated(self):
        before = deepcopy(self.report)
        scored = with_feedback(self.report, self.feedback)
        self.assertEqual(before, self.report)
        first, last = scored["transitions"]
        self.assertEqual(
            first["reward"]["process"],
            [dict(index=0, block=0, source="human_review", value=0.25)],
        )
        self.assertEqual(
            last["reward"]["outcome"],
            [dict(index=1, block=None, source="environment", value=1)],
        )
        self.assertEqual(scored["task_outcome"], "unknown")
        for original, row in zip(
            before["transitions"], scored["transitions"], strict=True
        ):
            self.assertEqual(dict(row, reward=None), original)
        self.feedback.pop("rewards")
        cleared = with_feedback(scored, self.feedback)
        self.assertEqual(before["transitions"], cleared["transitions"])

    def test_invalid_reward_is_rejected(self):
        process, outcome = self.feedback["rewards"]
        for invalid in (
            [process, process],
            [dict(process, block=2)],
            [dict(process, block=False)],
            [dict(process, source="inferred")],
            [dict(process, value=True)],
            [dict(process, value=float("nan"))],
            [dict(process, value=float("inf"))],
            [dict(outcome, block=0)],
            [dict(outcome, decision_seq=4)],
            [dict(outcome, decision_seq=999)],
        ):
            with (
                self.subTest(rewards=invalid),
                self.assertRaisesRegex(ValueError, "reward"),
            ):
                with_feedback(self.report, dict(self.feedback, rewards=invalid))

    def test_no_outcome_reward_for_truncation_or_missing_end(self):
        self.events[-1]["data"]["reason"]["kind"] = "interrupted"
        for events in (self.events, self.events[:-1]):
            report = self.read(events)
            with self.assertRaisesRegex(ValueError, "terminal"):
                with_feedback(report, dict(self.feedback, trace_id=report["trace_id"]))
