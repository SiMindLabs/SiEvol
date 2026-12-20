import json
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.candidates import tool_selection_candidates
from sievol.dsh import analyze_decisions
from sievol.feedback import with_feedback

EXAMPLES = Path(__file__).resolve().parents[1] / "tests/fixtures"


class CandidateTests(unittest.TestCase):
    def setUp(self):
        # Simulate an adapter snapshot for the two requests with reversed results.
        lines = (EXAMPLES / "decisions.jsonl").read_text().splitlines()
        self.light = analyze_decisions(lines)
        self.report = deepcopy(self.light)
        self.report["context_replayed"] = True
        row = self.report["transitions"][0]
        row["state"] = {
            "visibility": "replayed",
            "snapshot_ref": "snapshot",
            "tools_ref": "header",
            "messages": [{"seq": 0, "role": "user"}],
            "before_seq": 1,
            "header_seq": 0,
            "tool_count": 2,
            "tool_scope": "static",
            "step_start_seq": 0,
            "training_eligible": False,
        }
        row["action"]["requests"][0]["name"] = "first"
        row["action"]["requests"][1]["name"] = "second"
        row["evidence"]["declared_tool_indices"] = [1, 0]
        self.access = {
            "decision_seq": 1,
            "permission": "allowed",
            "sensitivity": "cleared",
        }
        self.review = {
            "schema": "sievol.candidate-review",
            "trace_id": self.report["trace_id"],
            "reviews": [self.access],
        }
        self.checks = [
            dict(
                decision_seq=1,
                block=i,
                aspect="tool_selection",
                source="rule",
                verdict="supported",
            )
            for i in (2, 1)
        ]

    def reviewed(self):
        return with_feedback(
            self.report,
            {
                "schema": "sievol.feedback",
                "trace_id": self.report["trace_id"],
                "task_checks": [{"kind": "test_suite", "status": "passed"}],
                "decision_checks": self.checks,
            },
        )

    def build(self):
        return tool_selection_candidates(self.reviewed(), self.review)

    def assert_excluded(self, reason):
        result = self.build()
        self.assertEqual(result["candidates"], [])
        self.assertIn(reason, result["excluded"][0]["reasons"])

    def test_one_target_per_output_in_request_order(self):
        before = deepcopy(self.report)
        result = self.build()
        self.assertEqual(result, self.build())
        self.assertEqual(before, self.report)
        self.assertEqual(
            result["counts"], {"decisions": 2, "candidates": 1, "excluded": 1}
        )
        self.assertEqual(
            result["excluded"], [{"decision_seq": 8, "reasons": ["no_tool_request"]}]
        )
        (item,) = result["candidates"]
        self.assertFalse(item["training_eligible"])
        self.assertEqual(item["target"], ["first", "second"])
        self.assertEqual([e["result_seq"] for e in item["evidence"]], [5, 4])
        self.assertEqual([e["tool_index"] for e in item["evidence"]], [1, 0])
        self.assertEqual([e["support_indices"] for e in item["evidence"]], [[1], [0]])
        self.assertNotIn("first", json.dumps(item["input_ref"]))

    def test_observation_order_and_scores_cannot_change_training_input(self):
        expected = self.build()["candidates"]
        row = self.report["transitions"][0]
        row["observation"].reverse()
        row["next_state"] = None
        row["done"] = "unknown"
        self.assertEqual(self.build()["candidates"], expected)
        scored = with_feedback(
            self.report,
            {
                "schema": "sievol.feedback",
                "trace_id": self.report["trace_id"],
                "task_checks": [],
                "decision_checks": self.checks,
                "rewards": [
                    dict(
                        decision_seq=1,
                        block=1,
                        source="rule",
                        kind="process",
                        value=-0.5,
                    )
                ],
            },
        )
        self.assertEqual(
            tool_selection_candidates(scored, self.review)["candidates"], expected
        )

    def test_ambiguous_observation_blocks_exclude_the_whole_decision(self):
        row = self.report["transitions"][0]
        first, second = row["observation"]
        for bad in (
            [first],
            [first, first],
            [first, dict(second, block=3)],
            [dict(first, block=True), second],
        ):
            row["observation"] = bad
            self.assert_excluded("inconsistent_observation")

    def test_partial_parallel_reviews_never_split_the_label(self):
        self.checks.pop()
        self.assert_excluded("selection_unreviewed")
        self.checks.append(dict(self.checks[0], block=1, aspect="arguments"))
        self.checks.append(dict(self.checks[0], block=None, aspect="decision"))
        self.assert_excluded("selection_unreviewed")

    def test_selection_conflicts_and_unknowns(self):
        for verdict in ("unknown", "contradicted"):
            self.checks[0]["verdict"] = verdict
            self.assert_excluded("selection_" + verdict)
        self.checks.append(dict(self.checks[0], verdict="supported"))
        self.assert_excluded("selection_conflict")

    def test_task_pass_cannot_replace_feedback(self):
        self.checks.clear()
        self.assert_excluded("selection_unreviewed")

    def test_without_review_no_labels_or_context(self):
        result = tool_selection_candidates(self.reviewed())
        self.assertEqual(result["candidates"], [])
        self.assertEqual(
            result["excluded"][0]["reasons"],
            ["permission_unknown", "sensitivity_unknown"],
        )
        for marker in ("first", "second", "snapshot", "header"):
            self.assertNotIn(marker, json.dumps(result))

    def test_restrictive_reviews(self):
        for field, value, reason in [
            ("permission", "denied", "permission_denied"),
            ("permission", "unknown", "permission_unknown"),
            ("sensitivity", "sensitive", "sensitive_data"),
            ("sensitivity", "unknown", "sensitivity_unknown"),
        ]:
            with self.subTest(field=field, value=value):
                self.review["reviews"] = [dict(self.access, **{field: value})]
                self.assert_excluded(reason)

    def test_reject_stale_invalid_or_duplicated_review(self):
        for changes in [
            {"trace_id": "other"},
            {"schema": "other"},
            {"reviews": None},
            {"reviews": [self.access, self.access]},
            *(
                {"reviews": [dict(self.access, **item)]}
                for item in [
                    {"decision_seq": 4},
                    {"decision_seq": True},
                    {"permission": True},
                    {"sensitivity": "safe"},
                    {"comment": "private"},
                ]
            ),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                tool_selection_candidates(self.reviewed(), dict(self.review, **changes))

    def test_unreplayed_or_ambiguous_context(self):
        result = tool_selection_candidates(self.light, self.review)
        self.assertIn("context_unavailable", result["excluded"][0]["reasons"])
        row = self.report["transitions"][0]
        for patch, reason in [
            ({"messages": []}, "missing_context"),
            ({"messages": [{"seq": 4, "role": "tool"}]}, "missing_context"),
            ({"step_start_seq": None}, "missing_step_boundary"),
            ({"header_seq": None}, "missing_tools"),
            ({"header_seq": 9}, "missing_tools"),
            ({"tool_count": 0}, "missing_tools"),
            ({"tool_scope": "dynamic"}, "uncertain_tool_set"),
        ]:
            before = row["state"]
            row["state"] = dict(before, **patch)
            self.assert_excluded(reason)
            row["state"] = before
        row["evidence"]["declared_tool_indices"] = [1, None]
        self.assert_excluded("undeclared_tool")

    def test_incomplete_execution_or_interruption(self):
        row = self.report["transitions"][0]
        for status in ("outcome_unknown", "missing", "not_started", "no_start_record"):
            row["observation"][0].update(status=status, seq=None)
            self.assert_excluded("incomplete_execution")
        row["quality"]["interrupted"] = True
        self.checks.clear()
        self.assert_excluded("interrupted")

    def add_repeat(self, seq, *, swap=False):
        """Another reviewed output from the same snapshot, with fresh execution IDs."""
        row = deepcopy(self.report["transitions"][0])
        row["seq"] = seq
        row["metadata"]["step"] = seq
        row["state"].update(before_seq=seq, step_start_seq=seq - 1)
        for observation in row["observation"]:
            observation["start_seq"] += seq - 1
            observation["seq"] += seq - 1
        if swap:
            row["evidence"]["declared_tool_indices"].reverse()
            (
                row["action"]["requests"][0]["name"],
                row["action"]["requests"][1]["name"],
            ) = "second", "first"
        self.report["transitions"].append(row)
        self.review["reviews"].append(dict(self.access, decision_seq=seq))
        self.checks.extend([dict(check, decision_seq=seq) for check in self.checks[:2]])
        return row

    def test_duplicate_inputs_keep_first_and_preserve_exclusion_order(self):
        self.add_repeat(10)
        self.add_repeat(20)
        result = self.build()
        self.assertEqual([item["decision_seq"] for item in result["candidates"]], [1])
        self.assertEqual(
            result["excluded"],
            [
                {"decision_seq": 8, "reasons": ["no_tool_request"]},
                {"decision_seq": 10, "reasons": ["duplicate_candidate"]},
                {"decision_seq": 20, "reasons": ["duplicate_candidate"]},
            ],
        )
        self.assertEqual(
            result["counts"], {"decisions": 4, "candidates": 1, "excluded": 3}
        )

    def test_conflict_with_late_choice_withholds_entire_group(self):
        self.add_repeat(10)
        self.add_repeat(20, swap=True)
        result = self.build()
        self.assertEqual(result["candidates"], [])
        self.assertEqual(
            [
                e["decision_seq"]
                for e in result["excluded"]
                if e["reasons"] == ["conflicting_targets"]
            ],
            [1, 10, 20],
        )
        self.assertNotIn("first", json.dumps(result))

    def test_different_context_or_tools_are_different_inputs(self):
        self.add_repeat(10, swap=True)["state"]["tools_ref"] = "new-setup"
        self.add_repeat(20)["state"]["snapshot_ref"] = "new-history"
        self.assertEqual(
            [c["decision_seq"] for c in self.build()["candidates"]], [1, 10, 20]
        )

    def test_restricted_or_unreviewed_target_cannot_affect_allowed_group(self):
        expected = self.build()["candidates"]
        self.add_repeat(10, swap=True)
        self.review["reviews"][-1]["permission"] = "denied"
        self.add_repeat(20, swap=True)
        self.review["reviews"][-1]["sensitivity"] = "sensitive"
        self.add_repeat(30, swap=True)
        self.checks.pop()
        result = self.build()
        self.assertEqual(result["candidates"], expected)
        self.assertEqual(
            [e["reasons"] for e in result["excluded"]],
            [
                ["no_tool_request"],
                ["permission_denied"],
                ["sensitive_data"],
                ["selection_unreviewed"],
            ],
        )

    def test_tool_mappings_allow_repetition_but_not_aliasing(self):
        row = self.report["transitions"][0]
        row["evidence"]["declared_tool_indices"] = [0, 0]
        self.assert_excluded("inconsistent_tool_mapping")
        row["action"]["requests"][0]["name"] = "second"
        self.assertEqual(self.build()["candidates"][0]["target"], ["second", "second"])
        row["evidence"]["declared_tool_indices"] = [0, 1]
        self.assert_excluded("inconsistent_tool_mapping")

    def test_temporal_and_identity_checks_hold_for_parallel_execution(self):
        row = self.report["transitions"][0]
        first, second = row["observation"]
        first["seq"] = second["seq"]
        self.assert_excluded("inconsistent_execution")
        first["seq"] = first["start_seq"]
        self.assert_excluded("inconsistent_execution")
        first["seq"] = None
        self.assert_excluded("incomplete_execution")
        first["seq"] = 5
        first["start_seq"] = row["seq"]
        self.assert_excluded("inconsistent_execution")
        first["start_seq"] = 2
        row["action"]["requests"].reverse()
        self.assert_excluded("inconsistent_request")

    def test_unmatched_execution_is_local_to_one_step(self):
        self.add_repeat(10)
        self.report["unmatched_execution"] = [
            dict(turn=1, step=1, start_seq=6, result_seq=None)
        ]
        result = self.build()
        self.assertEqual([c["decision_seq"] for c in result["candidates"]], [10])
        self.assertEqual(result["excluded"][0]["reasons"], ["unmatched_step_execution"])

    def test_inconsistent_support_cannot_supply_label(self):
        for patch in [
            {"evidence": []},
            {"evidence": [dict(index=0, source="rule", verdict="contradicted")]},
            {"evidence": [dict(index=True, source="rule", verdict="supported")]},
        ]:
            report = self.reviewed()
            report["feedback"]["decision_feedback"][0].update(patch)
            result = tool_selection_candidates(report, self.review)
            self.assertEqual(result["candidates"], [])
            self.assertEqual(
                result["excluded"][0]["reasons"], ["selection_inconsistent"]
            )

    def test_rewritten_context_keeps_surface_order_and_rejects_duplicate_refs(self):
        state = self.add_repeat(10)["state"]
        state.update(
            snapshot_ref="revised", messages=[{"seq": 0}, {"seq": 7}, {"seq": 5}]
        )
        self.assertEqual(
            self.build()["candidates"][1]["input_ref"]["message_seqs"], [0, 7, 5]
        )
        state["messages"].append({"seq": 7})
        self.assertEqual(self.build()["excluded"][-1]["reasons"], ["missing_context"])
