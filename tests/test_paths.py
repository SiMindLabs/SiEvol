import json
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.dsh import analyze, analyze_decisions
from sievol.paths import with_dependencies

EXAMPLES = Path(__file__).resolve().parents[1] / "tests/fixtures"


def paths(events):
    return analyze_decisions(map(json.dumps, events))["path_analysis"]


def change_call(events, seq, name, args):
    for block in (
        events[seq]["data"]["message"]["content"][0],
        events[seq + 1]["data"],
    ):
        block.update(name=name, arguments=json.dumps(args))


class PathTests(unittest.TestCase):
    def setUp(self):
        self.lines = (
            (EXAMPLES / "semantics.jsonl").read_text(encoding="utf-8").splitlines()
        )
        self.events = list(map(json.loads, self.lines))
        self.document = json.loads(
            (EXAMPLES / "dependencies.json").read_text(encoding="utf-8")
        )

    def test_original_retry_repair_and_full_check(self):
        report = analyze_decisions(self.lines)
        path = report["path_analysis"]
        self.assertEqual(path["failures_without_reported_cause"], [5, 10])
        self.assertEqual(path["declared_links"], [])
        retry, repair, check = path["candidate_links"]
        self.assertEqual(retry["no_progress_candidate"], "same_error")
        self.assertEqual(repair["kind"], "repair_candidate")
        self.assertEqual(check["check"], "text_match")
        failed, matched = path["recoveries"]
        self.assertEqual(failed["status"], "attempt_failed")
        self.assertEqual(
            matched,
            {
                "failure_result_seq": 10,
                "attempt_result_seq": 15,
                "check_result_seq": 20,
                "status": "text_match",
            },
        )
        self.assertEqual(report["task_outcome"], "unknown")
        self.assertTrue(all(row["reward"] is None for row in report["transitions"]))
        self.assertNotIn("path_analysis", analyze(self.lines))

    def test_cross_step_evidence_skips_other_files(self):
        change_call(self.events, 8, "read", {"file_path": "/different"})
        path = paths(self.events)
        self.assertEqual(
            [
                (x["from_result_seq"], x["to_result_seq"])
                for x in path["candidate_links"]
            ],
            [(5, 15), (15, 20)],
        )
        self.assertEqual(path["recoveries"][0]["status"], "text_match")

    def test_intervening_overwrite_supersedes_repair(self):
        extra = deepcopy(self.events[12:17])
        for event in extra:
            event["data"]["step"] = 4
        for event in self.events[17:]:
            event["data"]["step"] = 5
        self.events[17:17] = extra
        for seq, event in enumerate(self.events):
            event["seq"] = seq
        change_call(
            self.events,
            18,
            "write",
            {"file_path": "/example/note.txt", "content": "Other"},
        )
        path = paths(self.events)
        self.assertEqual(path["recoveries"][-1]["status"], "unverified")
        self.assertEqual(path["candidate_links"][-1]["from_result_seq"], 20)
        self.assertEqual(path["candidate_links"][-1]["check"], "text_mismatch")

    def test_failed_or_missing_read_does_not_verify(self):
        for events in (self.events[:17], self.events[:20], self.events):
            if len(events) > 20:
                events[20]["data"]["message"]["isError"] = True
            self.assertEqual(paths(events)["recoveries"][-1]["status"], "unverified")

    def test_incomplete_or_unrelated_readback_never_verifies(self):
        for update in (
            {"path": "/other"},
            {"offset": 2},
            {"offset": True},
            {"totalLines": 2},
            {"totalLines": True},
            {"truncatedByBytes": True},
            {"lines": [{"number": 2, "text": "Note"}]},
            {"lines": [{"number": 1, "text": "Note... (line truncated to 4 chars)"}]},
        ):
            with self.subTest(update=update):
                events = deepcopy(self.events)
                events[20]["data"]["meta"].update(update)
                self.assertEqual(
                    paths(events)["recoveries"][-1]["status"], "unverified"
                )
        del self.events[20]["data"]["meta"]
        self.assertEqual(paths(self.events)["recoveries"][-1]["status"], "unverified")

    def test_limited_read_cannot_prove_whole_file(self):
        for window in ({"offset": 2}, {"limit": 1}):
            change_call(
                self.events, 18, "read", {"file_path": "/example/note.txt", **window}
            )
            self.assertEqual(
                paths(self.events)["recoveries"][-1]["status"], "unverified"
            )

    def test_text_lines_and_privacy(self):
        self.events[5]["data"]["message"]["content"][0]["text"] = "private error 321"
        change_call(
            self.events,
            13,
            "write",
            {"file_path": "/example/note.txt", "content": "Note\r\nprivate text\r\n"},
        )
        meta = self.events[20]["data"]["meta"]
        meta.update(totalLines=2)
        meta["lines"].append({"number": 2, "text": "private text"})
        report = analyze_decisions(map(json.dumps, self.events))
        self.assertEqual(
            report["path_analysis"]["recoveries"][-1]["status"], "text_match"
        )
        for marker in (
            "/example/note.txt",
            "private text",
            "Draft",
            "private error 321",
            "expected_lines",
        ):
            self.assertNotIn(marker, json.dumps(report))
        meta["lines"][1]["text"] = "conflicting text"
        changed = analyze_decisions(map(json.dumps, self.events))
        self.assertEqual(
            changed["path_analysis"]["recoveries"][-1]["status"], "text_mismatch"
        )
        self.assertEqual(report["transitions"], changed["transitions"])

    def test_changed_error_is_not_identical_failure(self):
        self.events[10]["data"]["message"]["content"][0]["text"] = "different failure"
        retry = paths(self.events)["candidate_links"][0]
        self.assertEqual(retry["kind"], "retry_candidate")
        self.assertNotIn("no_progress_candidate", retry)

    def test_unchanged_read_and_pagination(self):
        change_call(self.events, 13, "read", {"file_path": "/example/note.txt"})
        self.events[15]["data"]["meta"] = self.events[20]["data"]["meta"]
        self.assertEqual(
            paths(self.events)["candidate_links"][-1]["no_progress_candidate"],
            "unchanged_text",
        )
        change_call(
            self.events, 18, "read", {"file_path": "/example/note.txt", "offset": 2}
        )
        self.assertFalse(
            any(x["to_result_seq"] == 20 for x in paths(self.events)["candidate_links"])
        )

    def test_history_boundaries(self):
        for reason in (
            "turn",
            "missing_event",
            "user",
            "shell",
            "interrupted",
            "unmatched",
        ):
            with self.subTest(reason=reason):
                events = deepcopy(self.events)
                if reason == "turn":
                    for e in events[17:]:
                        e["data"]["turn"] = 2
                elif reason == "missing_event":
                    del events[16]
                elif reason == "user":
                    events[16]["type"] = "user/message"
                elif reason == "shell":
                    change_call(events, 8, "bash", {"command": "do something"})
                elif reason == "interrupted":
                    events[18]["data"]["interrupted"] = True
                else:
                    events[16].update(
                        type="tool/call",
                        data={
                            "turn": 1,
                            "step": 3,
                            "callId": "extra",
                            "name": "other",
                            "arguments": "{}",
                        },
                    )
                path = paths(events)
                if reason == "shell":
                    self.assertEqual(path["recoveries"], [])
                else:
                    self.assertEqual(path["recoveries"][-1]["status"], "unverified")

    def test_parallel_target_collision(self):
        blocks = self.events[13]["data"]["message"]["content"]
        blocks.append({**blocks[0], "id": "second"})
        self.assertEqual(len(paths(self.events)["candidate_links"]), 1)

    def test_submission_mismatch_and_late_results(self):
        events = deepcopy(self.events)
        events[14]["data"]["arguments"] = "{}"
        self.assertEqual(len(paths(events)["candidate_links"]), 1)
        self.events[15], self.events[17] = self.events[17], self.events[15]
        self.events[15]["seq"], self.events[17]["seq"] = 15, 17
        self.assertFalse(
            any(
                link["to_result_seq"] == 20
                for link in paths(self.events)["candidate_links"]
            )
        )

    def test_dependency_does_not_assign_blame(self):
        report = analyze_decisions(self.lines)
        linked = with_dependencies(report, self.document)
        self.assertEqual(linked["transitions"], report["transitions"])
        self.assertEqual(
            linked["path_analysis"]["declared_links"], self.document["links"]
        )
        self.assertEqual(
            linked["path_analysis"]["failures_without_reported_cause"], [5, 10]
        )
        self.document["links"][0]["kind"] = "reported_failure_cause"
        reviewed = with_dependencies(report, self.document)
        self.assertEqual(
            reviewed["path_analysis"]["failures_without_reported_cause"], [5]
        )
        self.assertEqual(report["path_analysis"]["declared_links"], [])
        cleared = with_dependencies(reviewed, {**self.document, "links": []})
        self.assertEqual(cleared, report)

    def test_dependency_contract_rejects_wrong_trace_or_bad_references(self):
        report = analyze_decisions(self.lines)
        with self.assertRaisesRegex(ValueError, "trace_id"):
            with_dependencies(analyze_decisions(self.lines[:17]), self.document)
        for change in (
            {"from_result_seq": True},
            {"to_result_seq": 9},
            {"from_result_seq": 15},
            {"kind": "guessed"},
            {"extra": "hidden"},
            {"kind": "reported_failure_cause", "to_result_seq": 20},
        ):
            with self.subTest(change=change):
                bad = deepcopy(self.document)
                bad["links"][0].update(change)
                with self.assertRaises(ValueError):
                    with_dependencies(report, bad)
        self.document["links"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            with_dependencies(report, self.document)

    def test_multistep_origins_follow_reported_causes_only(self):
        self.events[15]["data"]["message"]["isError"] = True
        self.events[20]["data"]["message"]["isError"] = True
        report = analyze_decisions(map(json.dumps, self.events))
        links = [
            {
                "kind": "reported_failure_cause",
                "from_result_seq": src,
                "to_result_seq": dst,
            }
            for src, dst in [(15, 20), (10, 15), (5, 10)]
        ]
        document = {**self.document, "trace_id": report["trace_id"], "links": links}

        def last_sources():
            path = with_dependencies(report, document)["path_analysis"]
            last = path["reported_failure_origins"][-1]
            self.assertEqual(last["failure_result_seq"], 20)
            return last["upstream_result_seqs"]

        self.assertEqual(last_sources(), [5])
        links[1]["kind"] = "dependency"
        self.assertEqual(last_sources(), [15])
        links.append(
            {
                "kind": "reported_failure_cause",
                "from_result_seq": 10,
                "to_result_seq": 20,
            }
        )
        self.assertEqual(last_sources(), [5, 15])

    def test_declared_link_cannot_join_parallel_siblings(self):
        report = analyze_decisions(
            (EXAMPLES / "decisions.jsonl").read_text().splitlines()
        )
        link = {"kind": "dependency", "from_result_seq": 4, "to_result_seq": 5}
        with self.assertRaisesRegex(ValueError, "non-prior"):
            with_dependencies(
                report,
                {**self.document, "trace_id": report["trace_id"], "links": [link]},
            )
