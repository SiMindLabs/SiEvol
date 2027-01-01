"""Screen or build next-tool-call SFT steps. Only explicit previews print text."""

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import re

from .checks import (
    check_access,
    check_context,
    check_execution,
    index_reviews,
)
from .dsh_tool_calls import inspect_tool_calls, read_steps
from .evidence import document_id, read_evidence
from .feedback import with_feedback
from .policy import assess
from .sft_checks import validate_projection
from .sft_sample import Unrepresentable, compose
from .trajectory import observation_signals, paired_requests

SPEC = dict(algorithm="sft", objective="next_tool_call", granularity="step")
# Missing evidence can defer release without making a reconstructed row invalid.
# Unknown reasons remain blocking, including conflicting or negative feedback.
CANDIDATE_PENDING = {
    "permission_unknown",
    "sensitivity_unknown",
    "request_unverified",
    "policy_unconfigured",
    "tool_selection_unreviewed",
    "arguments_unreviewed",
    "tool_selection_rule_only",
    "arguments_rule_only",
}
EXCLUDE = {
    "no_tool_request",
    "interrupted",
    "permission_denied",
    "sensitive_data",
    "policy_veto",
    "undeclared_tool",
    "invalid_arguments",
    "arguments_schema_mismatch",
    "tool_selection_contradicted",
    "arguments_contradicted",
    "decision_contradicted",
}


def _index_inputs(trace, document):
    if document is None:
        return {}
    if (
        not isinstance(document, dict)
        or set(document) - {"projection"} != {"schema", "trace_id", "source", "records"}
        or (
            "projection" in document
            and (
                document["source"] != "provider_capture"
                or document["projection"] != "dsh_ollama_local"
            )
        )
        or document["schema"] != "sievol.request-checks"
        or document["trace_id"] != trace["trace_id"]
        or document["source"]
        not in ("provider_capture", "synthetic_fixture", "dsh_runtime_capture")
        or not isinstance(document["records"], list)
    ):
        raise ValueError("invalid request checks or trace_id mismatch")
    states = {r["seq"]: r["state"] for r in trace["transitions"]}
    index = {}
    for i, item in enumerate(document["records"]):
        if not isinstance(item, dict) or set(item) != {
            "decision_seq",
            "snapshot_ref",
            "tools_ref",
        }:
            raise ValueError(f"invalid request record at index {i}")
        seq = item["decision_seq"]
        if type(seq) is not int or seq not in states or seq in index:
            raise ValueError(f"duplicate or unknown request at index {i}")
        for name in ("snapshot_ref", "tools_ref"):
            ref = item[name]
            if not isinstance(ref, str) or not re.fullmatch(
                r"sha256:[0-9a-f]{64}", ref
            ):
                raise ValueError(f"invalid request digest at index {i}")
            if states[seq].get(name) and states[seq][name] != ref:
                raise ValueError(f"request {name} mismatch at index {i}")
        index[seq] = i
    return index


def _review(item, aspect):
    if not item:
        return [], [aspect + "_unreviewed"]
    if item["conflict"]:
        return [], [aspect + "_conflict"]
    if item["verdict"] != "supported":
        return [], [aspect + "_" + item["verdict"]]
    # Existing rule votes carry no individual rule ID or validated version.
    support = [
        e["index"]
        for e in item["evidence"]
        if e["source"] == "human_review" and e["verdict"] == "supported"
    ]
    return support, [] if support else [aspect + "_rule_only"]


def _step(row, checks, opinions, access, gate, request_index, unmatched):
    seq = row["seq"]
    state = row["state"]
    issues = []
    refs = []
    requests = row["action"]["requests"]
    if not requests:
        return dict(decision_seq=seq, status="excluded", reasons=["no_tool_request"])
    issues.extend(check_context(row))
    issues.extend(checks[seq]["reasons"])
    issues.extend(check_execution(row))
    issues.extend(check_access(access))
    if row["quality"]["interrupted"]:
        issues.append("interrupted")
    if (row["metadata"]["turn"], row["metadata"]["step"]) in unmatched:
        issues.append("unmatched_step_execution")
    if request_index is None:
        issues.append("request_unverified")
    if gate != "clear":
        issues.append("policy_" + gate)
    whole = opinions.get((None, "decision"))
    if whole and (whole["conflict"] or whole["verdict"] == "contradicted"):
        issues.append(
            "decision_conflict" if whole["conflict"] else "decision_contradicted"
        )

    for request, obs in paired_requests(row):
        block = request["block"]
        inspected = checks[seq]["blocks"][block]
        block_issues = list(inspected["reasons"])
        recovery = opinions.get((block, "recovery"))
        if recovery and (recovery["conflict"] or recovery["verdict"] == "contradicted"):
            block_issues.append(
                "recovery_conflict" if recovery["conflict"] else "recovery_contradicted"
            )
        support = {}
        for aspect in ("tool_selection", "arguments"):
            support[aspect], problems = _review(opinions.get((block, aspect)), aspect)
            block_issues.extend(problems)
        issues.extend(block_issues)
        refs.append(
            dict(
                block=block,
                tool_index=inspected["tool_index"],
                action_types=request["semantics"]["action_types"],
                start_seq=obs["start_seq"],
                result_seq=obs["seq"],
                support_indices=support,
                reasons=block_issues,
            )
        )
    issues = list(dict.fromkeys(issues))
    status = (
        "excluded"
        if EXCLUDE.intersection(issues)
        else "withheld"
        if issues
        else "ready"
    )
    item = dict(
        decision_seq=seq,
        status=status,
        reasons=issues,
        gate=gate,
        request_check_index=request_index,
        blocks=refs,
    )
    if status == "ready":
        item["input_ref"] = _input_ref(state, seq)
    return item


def _input_ref(state, seq):
    return dict(
        before_seq=seq,
        snapshot_ref=state["snapshot_ref"],
        message_seqs=[msg["seq"] for msg in state["messages"]],
        header_seq=state["header_seq"],
        tools_ref=state["tools_ref"],
    )


def _summary(records, success):
    counts = Counter({success: 0, "withheld": 0, "excluded": 0})
    counts.update(r["status"] for r in records)
    reasons = Counter(reason for r in records for reason in r["reasons"])
    return dict(counts=dict(counts), reason_counts=dict(reasons))


def _screen(
    lines,
    replay_input,
    history_keys,
    *,
    feedback=None,
    review=None,
    policy=None,
    scope=None,
    requests=None,
):
    """Bind checks and decisions to one read of the original DSH export."""
    if (policy is None) != (scope is None):
        raise ValueError("policy and scope are required together")
    trace, checks = inspect_tool_calls(
        lines, replay_input=replay_input, split_keys=history_keys is not None
    )
    if history_keys is not None:
        # Include earlier decisions even when they are not training targets.
        for row in trace["transitions"]:
            if row["state"].get("history_key") and row["state"]["messages"]:
                history_keys.add(row["state"]["history_key"])
    if feedback is not None:
        trace = with_feedback(trace, feedback)
    access = index_reviews(trace, review) if review is not None else {}
    verified = _index_inputs(trace, requests)
    gates = {}
    if policy is not None:
        gates = {
            d["decision_seq"]: d["gate"]
            for d in assess(trace, policy, scope)["decisions"]
        }
    opinions = defaultdict(dict)
    for item in trace["feedback"]["decision_feedback"]:
        opinions[item["decision_seq"]][item["block"], item["aspect"]] = item
    unmatched = {
        (event["turn"], event["step"]) for event in trace["unmatched_execution"]
    }
    records = []
    for row in trace["transitions"]:
        seq = row["seq"]
        records.append(
            _step(
                row,
                checks,
                opinions[seq],
                access.get(seq, {}),
                gates.get(seq, "unconfigured"),
                verified.get(seq),
                unmatched,
            )
        )
    bindings = {
        name: document_id(doc) if doc is not None else None
        for name, doc in (
            ("feedback", feedback),
            ("review", review),
            ("policy", policy),
            ("scope", scope),
            ("requests", requests),
        )
    }
    report = dict(
        schema="sievol.next-tool-call-screen",
        spec=SPEC.copy(),
        trace_id=trace["trace_id"],
        evidence_ids=bindings,
        request_source=requests["source"] if requests else None,
        **_summary(records, "ready"),
        records=records,
        training_eligible=False,
    )
    return report, trace


def preview(
    lines, *, feedback=None, review=None, requests=None, policy=None, scope=None
):
    """Screen once and summarize only withheld tool decisions, without raw content."""
    report, trace = _screen(
        lines,
        None,
        None,
        feedback=feedback,
        review=review,
        requests=requests,
        policy=policy,
        scope=scope,
    )
    candidates = []
    for record, row in zip(report["records"], trace["transitions"], strict=True):
        if record["status"] != "withheld":
            continue
        state = row["state"]
        observations = row["observation"]
        signals = sorted({s for obs in observations for s in observation_signals(obs)})
        candidates.append(
            dict(
                record=record,
                message_count=len(state["messages"])
                if state["visibility"] == "replayed"
                else None,
                signals=signals,
                tests_passed=any(
                    obs.get("shell", {}).get("test_summary") == "passed"
                    for obs in observations
                ),
            )
        )
    return report, candidates


def screen(
    lines, *, feedback=None, review=None, policy=None, scope=None, requests=None
):
    """Return a reference-only admission report."""
    report, _ = _screen(
        lines,
        None,
        None,
        feedback=feedback,
        review=review,
        policy=policy,
        scope=scope,
        requests=requests,
    )
    return report


def build(lines, *, include_histories=False, **evidence):
    """Return a body-free audit and separate in-memory rows keyed by decision."""
    return _build(lines, include_histories, evidence, candidates=False)


def build_candidates(lines, *, decisions=None, **evidence):
    """Reconstruct local candidates only. No sample is approved by this API."""
    selected = None if decisions is None else set(decisions)
    return _build(lines, False, evidence, candidates=True, decisions=selected)


def _build(lines, include_histories, evidence, *, candidates, decisions=None):
    samples = {}
    with io.StringIO() as source:
        history_keys = set() if include_histories else None
        report, trace = _screen(lines, source, history_keys, **evidence)
        if include_histories:
            report["history_keys"] = sorted(history_keys)
        local_ollama = (evidence.get("requests") or {}).get(
            "projection"
        ) == "dsh_ollama_local"
        dsh_runtime = report["request_source"] == "dsh_runtime_capture"
        selected = {}
        # Reviews were validated by _screen. A restricted prior message can
        # also be a non-tool decision, absent from tool-specific access checks.
        restricted = {
            entry["decision_seq"]
            for entry in (evidence.get("review") or {}).get("reviews", [])
            if entry["permission"] == "denied" or entry["sensitivity"] == "sensitive"
        }
        for row, step in zip(report["records"], trace["transitions"], strict=True):
            seq = row["decision_seq"]
            if candidates:
                if decisions is not None and seq not in decisions:
                    continue
                row["pending"] = [r for r in row["reasons"] if r in CANDIDATE_PENDING]
                row["reasons"] = [
                    r for r in row["reasons"] if r not in CANDIDATE_PENDING
                ]
                if row["reasons"]:
                    continue
                ref = _input_ref(step["state"], seq)
                if restricted.intersection(ref["message_seqs"]):
                    row.update(status="excluded", reasons=["restricted_history"])
                    row.pop("input_ref", None)
                    continue
                row["input_ref"] = ref
                row["request_evidence"] = (
                    report["request_source"]
                    if row["request_check_index"] is not None
                    else "reconstructed"
                )
            elif row["status"] != "ready":
                continue
            selected[seq] = row
        if candidates and decisions is not None:
            report["records"] = [
                r for r in report["records"] if r["decision_seq"] in decisions
            ]
        for seq, history, tools, calls in read_steps(source, selected.values()):
            row = selected[seq]
            try:
                sample = compose(
                    history,
                    tools,
                    calls,
                    local_ollama=local_ollama,
                    dsh_runtime=dsh_runtime,
                    allow_history_text=candidates,
                )
            except Unrepresentable as exc:
                row.update(status="withheld", reasons=[str(exc)])
                continue
            validate_projection(
                sample,
                history,
                tools,
                calls,
                local_ollama=local_ollama,
                dsh_runtime=dsh_runtime,
                allow_history_text=candidates,
            )
            samples[seq] = sample
            row.update(
                status="candidate" if candidates else "built",
                sample_ref=document_id(sample),
            )

    if candidates:
        report.update(
            schema="sievol.next-tool-call-candidates",
            pending_counts=dict(
                Counter(
                    reason for row in report["records"] for reason in row["pending"]
                )
            ),
            **_summary(report["records"], "candidate"),
        )
        return report, samples
    report.update(
        schema="sievol.next-tool-call-build",
        screen_counts=report["counts"],
        **_summary(report["records"], "built"),
    )
    return report, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("session", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--candidates",
        action="store_true",
        help="reconstruct candidates in memory and print only the audit",
    )
    modes.add_argument(
        "--build", action="store_true", help="build in memory and print only the audit"
    )
    modes.add_argument(
        "--preview",
        type=int,
        metavar="SEQ",
        help="print the model-facing row for one approved decision",
    )
    names = ("feedback", "review", "policy", "scope", "requests")
    for name in names:
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    try:
        options = {
            name: read_evidence(path) for name in names if (path := getattr(args, name))
        }
        with args.session.open(encoding="utf-8") as stream:
            if args.candidates:
                result, _ = build_candidates(stream, **options)
            elif args.build or args.preview is not None:
                result, samples = build(stream, **options)
                if args.preview is not None:
                    if args.preview not in samples:
                        raise ValueError(
                            "decision unavailable for preview, inspect --build"
                        )
                    result = samples[args.preview]
            else:
                result = screen(stream, **options)
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
