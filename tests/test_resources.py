import json
import unittest
from pathlib import Path

from sievol.decision import Decision, Request, StateRef, project_decisions
from sievol.dsh import analyze, analyze_decisions
from sievol.paths import with_dependencies
from sievol.resources import Resource
from sievol.semantics import Intent, MatchKey
from sievol.trace import ToolAction, ToolObservation

EXAMPLE = Path(__file__).resolve().parents[1] / "tests/fixtures/resources.jsonl"


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.events = list(
            map(json.loads, EXAMPLE.read_text(encoding="utf-8").splitlines())
        )

    def report(self):
        return analyze_decisions(map(json.dumps, self.events))

    def paths(self):
        return self.report()["path_analysis"]

    def change(self, result_seq, name, args):
        call = self.events[result_seq - 1]["data"]
        block = self.events[result_seq - 2]["data"]["message"]["content"][0]
        for record in (call, block):
            record.update(name=name, arguments=json.dumps(args))

    def test_three_chains_keep_versions_and_claims_separate(self):
        report = self.report()
        analysis = report["path_analysis"]
        self.assertEqual(
            [
                (link["from_result_seq"], link["to_result_seq"], link["evidence"])
                for link in analysis["resource_links"]
            ],
            [
                (5, 10, "output_match"),
                (10, 15, "output_match"),
                (15, 20, "mutation_candidate"),
                (20, 25, "output_match"),
                (30, 35, "output_match"),
                (40, 45, "version_match"),
            ],
        )
        self.assertEqual(
            [(s["resource_type"], s["state"]) for s in analysis["state_changes"]],
            [("file", "changed"), ("goal", "changed")],
        )
        self.assertFalse(analysis["declared_links"])
        self.assertEqual(report["task_outcome"], "unknown")
        for marker in (
            "guide.txt",
            "fixture-goal",
            "docs.example.org",
            "Reviewed",
            "Draft",
            "review criteria",
        ):
            self.assertNotIn(marker, json.dumps(report))
        self.assertNotIn("path_analysis", analyze(map(json.dumps, self.events)))

    def test_identity_is_exact_no_suffix_or_path_join(self):
        self.change(10, "read", {"file_path": "/work/guide.txt"})
        self.change(35, "web_fetch", {"url": "https://docs.example.org/guide?page=2"})
        self.change(
            45,
            "update_goal",
            {"goal_id": "another", "revision": 2, "action": "complete"},
        )
        targets = [e["to_result_seq"] for e in self.paths()["resource_links"]]
        for seq in (10, 35, 45):
            self.assertNotIn(seq, targets)

    def test_grep_and_multi_file_present(self):
        self.change(5, "grep", {"pattern": "Draft"})
        self.events[5]["data"]["meta"] = {
            "shape": "matches",
            "files": [
                {"path": "guide.txt", "matches": []},
                {"path": "other.txt", "matches": []},
            ],
        }
        self.change(
            25,
            "present",
            {
                "files": [
                    {"path": "/work/guide.txt"},
                    {"path": "other.txt"},
                    {"path": "other.txt"},
                ]
            },
        )
        links = self.paths()["resource_links"]
        self.assertEqual(links[0]["from_result_seq"], 5)
        self.assertEqual(
            [e["from_result_seq"] for e in links if e["to_result_seq"] == 25], [20, 5]
        )

    def test_no_link_from_prose_or_wrong_tool_metadata(self):
        self.events[5]["data"]["meta"] = {
            "shape": "matches",
            "files": [{"path": "guide.txt"}],
        }
        del self.events[30]["data"]["meta"]
        self.events[40]["data"]["message"]["content"][0]["text"] = "goal revision 2"
        targets = [e["to_result_seq"] for e in self.paths()["resource_links"]]
        self.assertTrue({10, 35, 45}.isdisjoint(targets))

    def test_only_comparable_goal_versions_show_progress(self):
        from sievol.report import session_report

        trace = self.report()
        self.assertEqual(
            trace["path_analysis"]["goal_progress"],
            [
                dict(
                    source="runtime",
                    from_seq=40,
                    to_seq=45,
                    direction="progress",
                    newly_completed=1,
                    reopened=0,
                )
            ],
        )
        self.assertIn("运行时记录", session_report(trace))
        self.assertEqual(trace["task_outcome"], "unknown")
        block = self.events[45]["data"]["message"]["content"][0]
        original = block["text"]
        for change in (
            {"objective": "different"},
            {"phase": "unknown"},
            {"revision": 2},
            {"revision": 1},
            {"objective": None},
        ):
            with self.subTest(change=change):
                value = json.loads(original)
                value["goal"].update(change)
                block["text"] = json.dumps(value)
                self.assertEqual(self.paths()["goal_progress"], [])
        block["text"] = original
        self.change(
            45,
            "update_goal",
            {"goal_id": "fixture-goal", "revision": 1, "action": "complete"},
        )
        self.assertTrue(self.paths()["version_conflicts"])
        self.assertFalse(self.paths()["goal_progress"])

    def test_version_conflict_is_not_a_dependency(self):
        self.change(
            45,
            "update_goal",
            {"goal_id": "fixture-goal", "revision": 1, "action": "complete"},
        )
        self.events[45]["data"]["message"]["isError"] = True
        path = self.paths()
        self.assertEqual(
            path["version_conflicts"],
            [{"from_result_seq": 40, "to_result_seq": 45, "resource_type": "goal"}],
        )
        self.assertEqual(path["failures_without_reported_cause"], [45])
        self.assertFalse(any(e["to_result_seq"] == 45 for e in path["resource_links"]))
        self.assertFalse(
            any(e["resource_type"] == "goal" for e in path["state_changes"])
        )

    def test_invalid_goal_revision_is_not_a_version(self):
        for revision in (True, 0, -2, "2", None):
            self.events[40]["data"]["message"]["content"][0]["text"] = json.dumps(
                {"goal": {"id": "fixture-goal", "revision": revision}}
            )
            self.assertFalse(
                any(
                    e["resource_type"] == "goal" for e in self.paths()["resource_links"]
                )
            )

    def test_current_goal_snapshot_retires_stale_versions(self):
        self.change(35, "get_goal", {})
        self.events[35]["data"]["message"]["content"] = self.events[40]["data"][
            "message"
        ]["content"]
        for value in (None, {"id": "replacement", "revision": 2}):
            self.events[40]["data"]["message"]["content"] = [
                {"type": "text", "text": json.dumps({"goal": value})}
            ]
            self.assertFalse(
                any(
                    e["resource_type"] == "goal" for e in self.paths()["resource_links"]
                )
            )

    def test_repeated_failed_fetch_links_by_exact_url(self):
        self.events[35]["data"]["message"]["isError"] = True
        self.change(40, "web_fetch", {"url": "https://docs.example.org/guide"})
        path = self.paths()
        retry = path["recoveries"][-1]
        self.assertEqual(
            (retry["failure_result_seq"], retry["attempt_result_seq"]), (35, 40)
        )
        self.assertEqual(retry["status"], "unverified")
        (check,) = path["anomaly_rechecks"]
        self.assertEqual(check["signal_changes"], {"tool_error": "cleared"})
        self.assertEqual((check["from_result_seq"], check["to_result_seq"]), (35, 40))

    def test_input_mismatch_and_history_cut(self):
        self.events[9]["data"]["arguments"] = '{"file_path":"other.txt"}'
        self.events[31]["type"] = "user/message"
        self.events[41]["type"] = "working-directory/change"
        self.assertTrue(
            {10, 15, 35, 45}.isdisjoint(
                e["to_result_seq"] for e in self.paths()["resource_links"]
            )
        )

    def test_failure_is_not_an_output_or_an_automatic_cause(self):
        self.events[5]["data"]["message"]["isError"] = True
        self.events[35]["data"]["message"]["isError"] = True
        report = self.report()
        path = report["path_analysis"]
        self.assertFalse(any(e["from_result_seq"] == 5 for e in path["resource_links"]))
        self.assertEqual(path["failures_without_reported_cause"], [5, 35])
        self.assertFalse(path["reported_failure_origins"])
        reviewed = with_dependencies(
            report,
            {
                "schema": "sievol.dependencies",
                "trace_id": report["trace_id"],
                "links": [
                    {
                        "from_result_seq": 30,
                        "to_result_seq": 35,
                        "kind": "reported_failure_cause",
                    }
                ],
            },
        )
        self.assertEqual(
            reviewed["path_analysis"]["failures_without_reported_cause"], [5]
        )
        self.assertEqual(report["transitions"], reviewed["transitions"])

    def test_writer_change_is_a_candidate_until_independent_check(self):
        self.change(
            10,
            "edit",
            {
                "file_path": "/work/guide.txt",
                "old_string": "Draft",
                "new_string": "Reviewed",
            },
        )
        self.events[10]["data"]["message"]["isError"] = True
        before = self.report()
        self.assertEqual(
            before["path_analysis"]["candidate_links"][0]["kind"],
            "switch_tool_candidate",
        )
        self.assertEqual(
            before["path_analysis"]["recoveries"][0]["status"], "text_match"
        )
        self.events[20]["data"]["meta"]["lines"][0]["text"] = "Draft"
        after = self.report()
        self.assertEqual(
            after["path_analysis"]["recoveries"][0]["status"], "text_mismatch"
        )
        self.assertEqual(before["transitions"], after["transitions"])

    def test_no_fabricated_state_change_from_write_acknowledgement(self):
        self.events[20]["data"]["meta"]["lines"][0]["text"] = "Draft"
        self.assertEqual(self.paths()["state_changes"][0]["state"], "unchanged")
        del self.events[20]["data"]["meta"]
        self.assertFalse(
            any(e["resource_type"] == "file" for e in self.paths()["state_changes"])
        )


class GenericTests(unittest.TestCase):
    def project(self, batches):
        # A second source can use the same primitives without DSH tool names.
        events = []
        for step, batch in enumerate(batches, 1):
            seq = step * 10
            requests = []
            executions = []
            for i, (inputs, outputs) in enumerate(batch):
                name = f"service{i}"
                key = MatchKey(None, b"args", inputs=inputs)
                intent = Intent("query", "explore", "read_only", "demo")
                requests.append(Request(i, str(i), name, True, intent, key))
                executions.extend(
                    [
                        ToolAction(seq + 1 + i, 1, step, str(i), name, True, key),
                        ToolObservation(
                            seq + 5 + i,
                            1,
                            step,
                            str(i),
                            "no_error_reported",
                            outputs=outputs,
                        ),
                    ]
                )
            events.append(
                Decision(seq, 1, step, StateRef(seq - 1), tuple(requests), False)
            )
            events.extend(sorted(executions, key=lambda event: event.seq))
        return project_decisions(events)["path_analysis"]

    def test_parallel_reads_do_not_consume_sibling_output(self):
        record = Resource("record", b"key")
        self.assertEqual(
            self.project([[((), (record,)), ((record,), ())]])["resource_links"], []
        )

    def test_parallel_sources_invalidate_prior_producer(self):
        item = Resource("record", b"key")
        source = ((), (item,))
        self.assertEqual(
            self.project([[source], [source, source], [((item,), ())]])[
                "resource_links"
            ],
            [],
        )

    def test_namespace_isolation_and_multi_input(self):
        row = Resource("record", b"id", b"revision")
        doc = Resource("document", b"id")
        batch = [((row, doc, Resource("other", b"id")), ())]
        path = self.project([[((), (row, doc))], batch])
        self.assertEqual(
            [r["evidence"] for r in path["resource_links"]],
            ["version_match", "output_match"],
        )
