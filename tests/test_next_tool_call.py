"""Admission, construction and explicit preview of one complete assistant step."""

import json
import shutil
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

from sievol.dsh_context import analyze_context
from sievol.evidence import document_id
from sievol.next_tool_call import build, build_candidates, preview, screen
from sievol.sft_sample import Unrepresentable, compose
from sievol.tool_arguments import check_arguments

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/sft"


class ArgumentTests(unittest.TestCase):
    def test_reject_malformed_ambiguous_and_non_object(self):
        for raw in (
            '{"x": {"a":1,"a":2}}',
            '{"a":NaN}',
            '{"a":1e400}',
            "[]",
            "null",
            "{",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    check_arguments(raw, raw, {"type": "object"}), ["invalid_arguments"]
                )

    def test_nested_schema_and_exact_types(self):
        schema = dict(
            type="object",
            additionalProperties=False,
            required=["list"],
            properties={
                "list": dict(
                    type="array", minItems=1, maxItems=2, items=dict(type="integer")
                ),
                "format": dict(
                    type="string", minLength=2, maxLength=3, enum=["csv", "tsv"]
                ),
                "verbose": dict(type="boolean"),
                "opt": dict(type="null"),
                "ratio": dict(type="number"),
            },
        )
        valid = (
            '{"list":[1,2.0],"format":"csv","verbose":false,"opt":null,"ratio":0.01}'
        )
        self.assertEqual(check_arguments(valid, valid, schema), [])
        for raw in (
            "{}",
            '{"list":[]}',
            '{"list":[true]}',
            '{"list":[1.00000000000000001]}',
            '{"list":[1,2,3]}',
            '{"list":[0],"other":2}',
            '{"list":[1],"format":"zip"}',
            '{"list":[1],"ratio":true}',
            '{"list":[1],"opt":0}',
            '{"list":[1],"verbose":1}',
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    check_arguments(raw, raw, schema), ["arguments_schema_mismatch"]
                )

    def test_unsupported_even_for_unused_fields(self):
        for schema in (
            {"type": "array"},
            {},
            {"type": "object", "required": [5]},
            {
                "type": "object",
                "properties": {"hidden": {"type": "string", "pattern": "abc"}},
            },
            {"type": "object", "additionalProperties": {"type": "string"}},
        ):
            self.assertEqual(
                check_arguments("{}", "{}", schema), ["unsupported_parameters"]
            )

    def test_no_normalization_of_started_arguments(self):
        self.assertEqual(
            check_arguments("{}", "{ }", {"type": "object"}),
            ["start_arguments_mismatch"],
        )

    def test_outer_duplicate_keys_abort(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            screen(['{"seq":0,"seq":1}'])


@unittest.skipUnless(
    shutil.which("node")
    and (ROOT / "local/dsh/node_modules/@deepseek-ai/dsh-session-store").is_dir(),
    "optional DSH packages unavailable",
)
class SessionFixture(unittest.TestCase):
    def setUp(self):
        self.lines = (EXAMPLES.parent / "recovery.jsonl").read_text().splitlines()
        self.events = [json.loads(line) for line in self.lines]
        self.options = {
            k: json.loads((EXAMPLES / (name + ".json")).read_text())
            for k, name in {
                "feedback": "next-tool-feedback",
                "review": "next-tool-review",
                "policy": "alignment-policy",
                "scope": "repair-scope",
                "requests": "next-tool-requests",
            }.items()
        }
        self.votes = self.options["feedback"]["decision_checks"]
        self.proof = self.options["requests"]["records"][0]

    def rebind_fixture(self):
        # Only synthetic mutations. The fixed positive control has independent digests.
        self.lines = [json.dumps(event) for event in self.events]
        trace = analyze_context(self.lines)
        for doc in self.options.values():
            if "trace_id" in doc:
                doc["trace_id"] = trace["trace_id"]
        state = next(r["state"] for r in trace["transitions"] if r["seq"] == 9)
        for name in ("snapshot_ref", "tools_ref"):
            self.proof[name] = state[name]

    def parallel_fixture(self):
        call = self.events[9]["data"]["message"]["content"][0]
        self.events[9]["data"]["message"]["content"].append(
            dict(call, id="cx", arguments='{"command": "pwd"}')
        )
        start, result = deepcopy(self.events[10:12])
        start["data"].update(callId="cx", arguments='{"command": "pwd"}')
        msg = result["data"]["message"]
        msg.update(id="rx", toolCallId="cx")
        msg["source"]["callId"] = "cx"
        self.events = self.events[:11] + [start, result] + self.events[11:13]
        for i, event in enumerate(self.events):
            event.update(seq=i, time=i + 100)
        del self.options["scope"]["stages"][2:]
        self.rebind_fixture()


class PreviewTests(SessionFixture):
    def test_preview_does_not_change_admission_or_expose_bodies(self):
        report, items = preview(iter(self.lines))
        self.assertEqual(report, screen(self.lines))
        self.assertFalse(report["training_eligible"])
        self.assertEqual([i["message_count"] for i in items], [1, 3, 5, 7])
        self.assertIn("test_failed", items[0]["signals"])
        self.assertTrue(items[-1]["tests_passed"])
        self.assertNotIn("pytest", json.dumps(items))
        self.assertTrue(all(i["record"]["status"] == "withheld" for i in items))

    def test_parallel_calls_stay_in_one_candidate(self):
        self.parallel_fixture()
        _, items = preview(self.lines)
        matches = [i for i in items if i["record"]["decision_seq"] == 9]
        self.assertEqual(len(matches), 1)
        self.assertEqual(len(matches[0]["record"]["blocks"]), 2)

    def test_excluded_decisions_never_appear(self):
        self.events[9]["data"]["message"]["content"][0]["arguments"] = "[]"
        report, items = preview(map(json.dumps, self.events))
        self.assertEqual(report["records"][1]["status"], "excluded")
        self.assertNotIn(9, [i["record"]["decision_seq"] for i in items])


class AdmissionTests(SessionFixture):
    def decision(self, status="ready", reason=None):
        result = screen(iter(self.lines), **self.options)
        item = next(r for r in result["records"] if r["decision_seq"] == 9)
        self.assertEqual(item["status"], status, item)
        self.assertEqual("input_ref" in item, status == "ready")
        if reason:
            self.assertIn(reason, item["reasons"])
        return item

    def test_example_only_releases_coordinates(self):
        result = screen(self.lines, **self.options)
        self.assertEqual(result["counts"], dict(ready=1, withheld=3, excluded=0))
        self.assertFalse(result["training_eligible"])
        self.assertTrue(all(result["evidence_ids"].values()))
        row = result["records"][1]
        self.assertEqual(row["request_check_index"], 0)
        self.assertEqual(row["input_ref"]["message_seqs"], [2, 4, 6])
        self.assertEqual(row["input_ref"]["header_seq"], 3)
        self.assertEqual(
            row["blocks"][0]["support_indices"], dict(tool_selection=[0], arguments=[1])
        )
        for secret in ("bash", "private", "Inspect", "pytest", "1 failed", "command"):
            self.assertNotIn(secret, json.dumps(result))

    def test_no_evidence(self):
        result = screen(self.lines)
        self.assertEqual(result["counts"]["withheld"], 4)
        self.assertEqual(result["reason_counts"]["policy_unconfigured"], 4)
        self.assertEqual(result["reason_counts"]["permission_unknown"], 4)
        self.assertFalse(any("input_ref" in r for r in result["records"]))

    def test_missing_or_contradictory_arguments(self):
        vote = self.votes.pop()
        self.options["feedback"].update(
            task_checks=[dict(kind="test_suite", status="passed")],
            rewards=[
                dict(decision_seq=9, block=0, kind="process", source="rule", value=1)
            ],
        )
        self.decision("withheld", "arguments_unreviewed")
        self.votes.append(dict(vote, verdict="contradicted"))
        self.decision("excluded", "arguments_contradicted")
        self.votes.append(vote)
        self.decision("withheld", "arguments_conflict")

    def test_whole_decision_or_recovery_objection(self):
        self.votes.append(
            dict(self.votes[0], aspect="recovery", verdict="contradicted")
        )
        self.decision("withheld", "recovery_contradicted")
        self.votes[-1].update(aspect="decision", block=None)
        self.decision("excluded", "decision_contradicted")

    def test_rule_only_not_accepted(self):
        self.votes[0]["source"] = "rule"
        self.decision("withheld", "tool_selection_rule_only")

    def test_denial_precedes_pending(self):
        del self.options["requests"]
        self.decision("withheld", "request_unverified")
        access = self.options["review"]["reviews"][0]
        access.update(permission="denied", sensitivity="sensitive")
        row = self.decision("excluded", "permission_denied")
        self.assertIn("sensitive_data", row["reasons"])
        self.assertIn("request_unverified", row["reasons"])

    def test_required_rules(self):
        rule = self.options["policy"]["rules"][0]
        rule["params"]["names"] = ["read"]
        self.decision("excluded", "policy_veto")
        rule["mode"] = "advisory"
        self.decision("withheld", "policy_review")
        del self.options["scope"]
        with self.assertRaises(ValueError):
            screen(self.lines, **self.options)

    def test_bad_bindings_abort(self):
        for change in (
            dict(snapshot_ref="sha256:" + "0" * 64),
            dict(tools_ref="invalid"),
            dict(decision_seq=10),
            dict(text="private"),
            {},
        ):
            options = deepcopy(self.options)
            records = options["requests"]["records"]
            if change:
                records[0].update(change)
            else:
                records.append(records[0])
            with self.subTest(change=change), self.assertRaises(ValueError):
                screen(self.lines, **options)
        for key in ("requests", "feedback", "scope", "review"):
            options = deepcopy(self.options)
            options[key]["trace_id"] = "sha256:" + "0" * 64
            with self.subTest(key=key), self.assertRaises(ValueError):
                screen(self.lines, **options)

    def test_parallel_reversed_results_require_every_block(self):
        self.parallel_fixture()
        self.votes.append(dict(self.votes[0], block=1))
        self.decision("withheld", "arguments_unreviewed")
        self.votes.append(dict(self.votes[1], block=1))
        self.assertEqual(
            [(b["block"], b["result_seq"]) for b in self.decision()["blocks"]],
            [(0, 13), (1, 12)],
        )

    def test_later_result_is_not_history(self):
        original = self.decision()
        self.events[11]["data"]["message"]["content"][0]["text"] = "changed"
        self.rebind_fixture()
        self.assertEqual(original, self.decision())

    def test_mixed_output_and_changed_execution(self):
        self.events[10]["data"]["arguments"] = '{"command":"other"}'
        self.events[9]["data"]["message"]["content"].append(
            dict(type="text", text="extra")
        )
        self.rebind_fixture()
        row = self.decision("withheld", "mixed_target")
        self.assertIn("start_arguments_mismatch", row["reasons"])

    def test_schema_comes_from_the_active_header(self):
        params = self.events[3]["data"]["header"]["tools"][0]["parameters"]
        params["required"] = ["directory"]
        self.rebind_fixture()
        self.decision("excluded", "arguments_schema_mismatch")
        params["oneOf"] = []
        self.rebind_fixture()
        self.decision("withheld", "unsupported_parameters")

    def test_payload_without_verified_model_source_is_held(self):
        self.events[9]["data"]["message"]["source"]["model"] = " "
        self.rebind_fixture()
        self.decision("withheld", "model_source_unknown")

    def test_incomplete_execution_without_result(self):
        self.events = self.events[:11]
        del self.options["scope"]["stages"][2:]
        self.rebind_fixture()
        self.decision("withheld", "incomplete_execution")

    def test_only_whole_step_review_cannot_supply_either_label(self):
        self.votes[:] = [dict(self.votes[0], aspect="decision", block=None)]
        self.options["feedback"]["rewards"] = [
            dict(
                decision_seq=9,
                block=None,
                kind="process",
                source="human_review",
                value=1,
            )
        ]
        row = self.decision("withheld", "tool_selection_unreviewed")
        self.assertIn("arguments_unreviewed", row["reasons"])

    def test_duplicate_key_in_request_is_excluded(self):
        bad = '{"command":"a","command":"b"}'
        self.events[9]["data"]["message"]["content"][0]["arguments"] = bad
        self.events[10]["data"]["arguments"] = bad
        self.rebind_fixture()
        self.decision("excluded", "invalid_arguments")


class CandidateTests(SessionFixture):
    def test_unverified_is_reconstructed_only(self):
        report, rows = build_candidates(iter(self.lines))
        self.assertEqual(set(rows), {4, 9, 14, 19})
        self.assertFalse(report["training_eligible"])
        self.assertEqual(report["counts"]["candidate"], 4)
        self.assertEqual(report["pending_counts"]["permission_unknown"], 4)
        self.assertEqual(report["pending_counts"]["request_unverified"], 4)
        for row in report["records"]:
            self.assertEqual(row["request_evidence"], "reconstructed")
            self.assertEqual(row["reasons"], [])
        self.assertEqual(rows[9], build(self.lines, **self.options)[1][9])
        self.assertFalse(build(self.lines)[1])
        audit, subset = build_candidates(self.lines, decisions={9}, **self.options)
        self.assertEqual(list(subset), [9])
        self.assertEqual(audit["records"][0]["request_evidence"], "synthetic_fixture")
        self.assertEqual(audit["pending_counts"], {})
        self.assertNotIn("completion", json.dumps(audit))

    def test_restricted_decision_and_history(self):
        for key, value in (("permission", "denied"), ("sensitivity", "sensitive")):
            review = deepcopy(self.options["review"])
            review["reviews"][0][key] = value
            report, rows = build_candidates(self.lines, review=review)
            self.assertEqual(set(rows), {4})
            self.assertEqual(report["reason_counts"]["restricted_history"], 2)
            self.assertFalse(
                build_candidates(self.lines, decisions={14}, review=review)[1]
            )

    def test_negative_or_mismatched_evidence_still_blocks(self):
        self.votes[-1]["verdict"] = "contradicted"
        self.assertNotIn(
            9, build_candidates(self.lines, feedback=self.options["feedback"])[1]
        )
        self.options["policy"]["rules"][0]["params"]["names"] = ["read"]
        self.assertNotIn(
            9,
            build_candidates(
                self.lines, policy=self.options["policy"], scope=self.options["scope"]
            )[1],
        )
        self.proof["snapshot_ref"] = document_id("different")
        with self.assertRaises(ValueError):
            build_candidates(self.lines, requests=self.options["requests"])

    def test_only_history_may_contain_text_before_calls(self):
        blocks = self.events[4]["data"]["message"]["content"]
        blocks.insert(0, dict(type="text", text="Inspect before changing"))
        lines = [json.dumps(event) for event in self.events]
        report, rows = build_candidates(lines)
        self.assertNotIn(4, rows)
        self.assertIn("mixed_target", report["records"][0]["reasons"])
        message = rows[9]["prompt"][1]
        self.assertEqual(message["content"], "Inspect before changing")
        self.assertEqual(len(message["tool_calls"]), 1)
        blocks.reverse()
        self.assertNotIn(9, build_candidates([json.dumps(e) for e in self.events])[1])

    def test_invalid_execution_and_arguments(self):
        self.events[10]["data"]["arguments"] = '{"command":"other"}'
        self.assertNotIn(9, build_candidates([json.dumps(e) for e in self.events])[1])
        self.events[3]["data"]["header"]["tools"][0]["parameters"]["required"] = [
            "directory"
        ]
        self.assertNotIn(4, build_candidates([json.dumps(e) for e in self.events])[1])


class BuildTests(SessionFixture):
    def sample(self):
        report, samples = build(iter(self.lines), **self.options)
        self.assertEqual(list(samples), [9], report["counts"])
        self.assertEqual(report["records"][1]["sample_ref"], document_id(samples[9]))
        self.assertFalse(report["training_eligible"])
        return samples[9]

    def test_model_row_and_audit_are_separate(self):
        report, rows = build(iter(self.lines), **self.options)
        self.assertEqual(report["screen_counts"], dict(ready=1, withheld=3, excluded=0))
        self.assertEqual(report["counts"], dict(built=1, withheld=3, excluded=0))
        self.assertEqual(report["request_source"], "synthetic_fixture")
        self.assertEqual(rows[9], self.sample())
        self.assertEqual(set(rows[9]), {"prompt", "tools", "completion"})
        self.assertEqual(
            [m["role"] for m in rows[9]["prompt"]], ["user", "assistant", "tool"]
        )
        self.assertEqual(
            rows[9]["prompt"][2],
            dict(
                role="tool",
                tool_call_id="call_0",
                content="1 failed, 8 passed in 0.1s\n[exit code: 1]",
            ),
        )
        call = rows[9]["completion"][0]["tool_calls"][0]
        self.assertEqual(
            call,
            dict(
                id="call_1",
                type="function",
                function=dict(
                    name="bash", arguments='{"command": "cat /example/private.py"}'
                ),
            ),
        )
        for marker in ("command", "private", "pytest", "bash", "Inspect"):
            self.assertNotIn(marker, json.dumps(report))
        for marker in (
            "reward",
            "sha256:",
            "decision_seq",
            "updated",
            "9 passed",
            "source",
            "model_ref",
        ):
            self.assertNotIn(marker, json.dumps(rows))

    def test_mutating_future_or_scores_cannot_change_sample(self):
        before = self.sample()
        for i in (11, 21):
            self.events[i]["data"]["message"]["content"][0]["text"] = "future only"
        self.events[9]["data"]["stream"] = []
        self.options["feedback"]["rewards"] = [
            dict(
                decision_seq=9, block=0, kind="process", source="human_review", value=3
            )
        ]
        self.rebind_fixture()
        self.assertEqual(before, self.sample())
        self.events[6]["data"]["message"]["content"][0]["text"] = "earlier result"
        self.rebind_fixture()
        after = self.sample()
        self.assertNotEqual(before["prompt"], after["prompt"])
        self.assertEqual(before["completion"], after["completion"])

    def test_entire_active_tool_list_and_no_future_definition(self):
        tools = self.events[3]["data"]["header"]["tools"]
        tools.insert(
            0, dict(name="read", description="Read", parameters=dict(type="object"))
        )
        later = deepcopy(self.events[3])
        later.update(seq=23, time=123)
        later["data"]["reason"] = "change"
        later["data"]["header"]["tools"][0]["description"] = "later"
        self.events.append(later)
        self.rebind_fixture()
        sample = self.sample()
        self.assertEqual([t["function"] for t in sample["tools"]], tools)
        self.assertNotIn("later", json.dumps(sample))

    def test_rewrite_is_resolved_in_surface_order(self):
        # Replace the earlier user message after the tool has returned.
        replacement = deepcopy(self.events[2])
        replacement.update(
            surfaceOp=dict(op="replace", startSeq=2, endSeq=2),
            sourceEventSeqs=[2],
            seq=7,
            time=107,
        )
        replacement["data"].update(
            id="new-user", content=[dict(type="text", text="visible replacement")]
        )
        self.events[7] = replacement
        # The replacement was written after result 6. Do not claim its instruction preceded that result.
        for stage in self.options["scope"]["stages"][1:]:
            stage["objective_seq"] = 7
        del self.options["scope"]["stages"][1]["prior_result_seq"]
        self.rebind_fixture()
        sample = self.sample()
        self.assertEqual(
            sample["prompt"][0], dict(role="user", content="visible replacement")
        )
        self.assertNotIn("Inspect", json.dumps(sample))

    def test_parallel_step_keeps_original_order_and_all_blocks(self):
        self.parallel_fixture()
        self.votes.append(dict(self.votes[0], block=1))
        self.assertEqual(build(self.lines, **self.options)[1], {})
        self.votes.append(dict(self.votes[1], block=1))
        sample = self.sample()
        calls = sample["completion"][0]["tool_calls"]
        self.assertEqual([x["id"] for x in calls], ["call_1", "call_2"])
        self.assertEqual(
            [x["function"]["arguments"] for x in calls],
            [b["arguments"] for b in self.events[9]["data"]["message"]["content"]],
        )
        self.assertNotIn("pwd", json.dumps(sample["prompt"]))

    def test_no_implicit_approval_or_cached_row(self):
        self.sample()
        self.options["policy"]["rules"][0]["params"]["names"] = ["read"]
        report, samples = build(self.lines, **self.options)
        self.assertEqual(samples, {})
        self.assertIn("policy_veto", report["records"][1]["reasons"])
        self.assertEqual(build(self.lines)[1], {})
        with self.assertRaises(ValueError):
            build(self.lines + [" "], **self.options)

    def test_only_explicit_local_capture_joins_system_blocks(self):
        self.events[1]["data"]["message"]["content"] = [
            dict(type="text", text="Identity"),
            dict(type="text", text="Task"),
        ]
        self.events[6]["data"]["message"]["isError"] = True
        self.rebind_fixture()
        self.assertEqual(build(self.lines, **self.options)[1], {})
        proof = self.options["requests"]
        proof["projection"] = "dsh_ollama_local"
        with self.assertRaises(ValueError):
            build(self.lines, **self.options)
        proof["source"] = "provider_capture"
        prompt = build(self.lines, **self.options)[1][9]["prompt"]
        self.assertEqual(prompt[0]["content"], "Identity\n\nTask")
        self.assertTrue(prompt[-1]["is_error"])
        self.assertTrue(prompt[-1]["content"].startswith("[tool_error] "))
        proof["projection"] = "unknown"
        with self.assertRaises(ValueError):
            build(self.lines, **self.options)

    def test_dsh_request_preserves_system_text_and_neutral_error(self):
        self.events[1]["data"]["message"]["content"] = [
            dict(type="text", text="Identity"),
            dict(type="text", text="Task"),
        ]
        self.events[6]["data"]["message"]["isError"] = True
        self.rebind_fixture()
        self.options["requests"]["source"] = "dsh_runtime_capture"
        report, samples = build(self.lines, **self.options)
        self.assertEqual(report["request_source"], "dsh_runtime_capture")
        prompt = samples[9]["prompt"]
        self.assertEqual(prompt[0]["content"], "Identity\n\nTask")
        self.assertTrue(prompt[-1]["is_error"])
        self.assertFalse(prompt[-1]["content"].startswith("[tool_error] "))
        self.proof["snapshot_ref"] = "sha256:" + "0" * 64
        with self.assertRaises(ValueError):
            build(self.lines, **self.options)

    def test_unsupported_content_is_held_after_admission(self):
        self.events[2]["data"]["content"].append(dict(type="text", text="other"))
        self.rebind_fixture()
        report, samples = build(self.lines, **self.options)
        self.assertEqual(samples, {})
        self.assertEqual(report["counts"]["withheld"], 4)
        self.assertEqual(report["screen_counts"]["ready"], 1)
        self.assertEqual(report["reason_counts"]["unsupported_history_content"], 1)
        self.assertNotIn("sample_ref", report["records"][1])

    def test_distinct_prefixes_and_a_single_unrepresentable_history(self):
        self.votes.extend([dict(v, decision_seq=4) for v in self.votes])
        reviews = self.options["review"]["reviews"]
        reviews.append(dict(reviews[0], decision_seq=4))
        trace = analyze_context(self.lines)
        earlier = trace["transitions"][0]["state"]
        self.options["requests"]["records"].append(
            dict(
                decision_seq=4,
                snapshot_ref=earlier["snapshot_ref"],
                tools_ref=earlier["tools_ref"],
            )
        )
        report, samples = build(iter(self.lines), **self.options)
        self.assertEqual(list(samples), [4, 9])
        self.assertEqual(report["counts"]["built"], 2)
        self.assertEqual(len(samples[4]["prompt"]), 1)
        self.assertEqual(samples[4]["completion"][0], samples[9]["prompt"][1])
        # Only decision 9 sees this multi-block result. Decision 4 still has a valid target.
        self.events[6]["data"]["message"]["content"].append(
            dict(type="text", text="extra")
        )
        self.rebind_fixture()
        report, partial = build(iter(self.lines), **self.options)
        self.assertEqual(partial, {4: samples[4]})
        self.assertEqual(report["counts"], dict(built=1, withheld=3, excluded=0))

    def test_explicit_cli_preview_only(self):
        def run(*args):
            return subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sievol.next_tool_call",
                    "examples/recovery.jsonl",
                    "--policy",
                    "examples/sft/alignment-policy.json",
                    "--scope",
                    "examples/sft/repair-scope.json",
                    "--requests",
                    "examples/sft/next-tool-requests.json",
                    "--feedback",
                    "examples/sft/next-tool-feedback.json",
                    "--review",
                    "examples/sft/next-tool-review.json",
                    *args,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )

        audit = run("--build")
        self.assertEqual(json.loads(audit.stdout)["counts"]["built"], 1)
        self.assertNotIn("private", audit.stdout)
        self.assertEqual(json.loads(run("--preview", "9").stdout), self.sample())
        failed = run("--preview", "4")
        self.assertEqual(failed.returncode, 2)
        self.assertEqual(failed.stdout, "")
        self.assertNotIn("private", failed.stderr)


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.calls = [
            dict(type="tool-call", name="read", id=k, arguments="{}")
            for k in ("a", "b")
        ]
        self.tools = [
            dict(name="read", description="Read", parameters=dict(type="object"))
        ]
        self.history = [
            dict(role=r, content=[dict(type="text", text=r)])
            for r in ("system", "developer", "user")
        ]
        self.history.append(dict(role="assistant", content=self.calls))
        for key in ("b", "a"):
            self.history.append(
                dict(
                    role="tool",
                    toolCallId=key,
                    isError=key == "a",
                    content=[dict(type="text", text=key)],
                )
            )

    def test_parallel_history_reversed_and_ids_reused_in_new_group(self):
        row = compose(self.history, self.tools, self.calls)
        self.assertEqual(
            [m["role"] for m in row["prompt"][:3]], ["system", "developer", "user"]
        )
        self.assertEqual(
            [m["tool_call_id"] for m in row["prompt"][-2:]], ["call_1", "call_0"]
        )
        self.assertTrue(row["prompt"][-1]["is_error"])
        self.assertEqual(
            [c["id"] for c in row["completion"][0]["tool_calls"]], ["call_2", "call_3"]
        )
        row["tools"][0]["function"]["parameters"]["type"] = "number"
        self.assertEqual(self.tools[0]["parameters"]["type"], "object")

    def test_unpaired_or_ambiguous_history_is_not_silently_shortened(self):
        for history in (
            self.history[:-1],
            self.history[4:],
            self.history + [self.history[-1]],
            self.history[:-1] + self.history[:1],
        ):
            with self.assertRaises(Unrepresentable):
                compose(history, self.tools, self.calls)
        self.history[3]["content"] = [dict(type="text", text="mixed"), *self.calls]
        with self.assertRaisesRegex(Unrepresentable, "unsupported_call_content"):
            compose(self.history, self.tools, self.calls)

    def test_unmapped_tool_options_are_held(self):
        self.tools[0]["extra"] = "meaningful"
        with self.assertRaisesRegex(Unrepresentable, "unsupported_tool_definition"):
            compose(self.history, self.tools, self.calls)
