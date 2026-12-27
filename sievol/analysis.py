"""Explicit, retrospective review extensions. No model inputs or reward writes."""

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
import re
from types import MappingProxyType

from .checks import (
    check_context,
    check_declared_tools,
    check_execution,
    execution_index,
    recheck_outcome,
)
from .trajectory import SCHEMA, Trajectory, observation_signals, paired_requests


@dataclass(frozen=True)
class Result:
    decision_seq: int
    block: int
    segment: int
    action_types: tuple[str, ...]
    signals: tuple[str, ...]
    # Only structure leaves the adapter. No operands or identity digests.
    file_accesses: tuple[str, ...] = ()
    connectors: tuple[str | None, ...] = ()


@dataclass(frozen=True)
class Evidence:
    results: Mapping[int, Result]
    paths: dict


@dataclass(frozen=True)
class Candidate:
    result_seq: int
    reason: str
    evidence: tuple[int, ...]


@dataclass(frozen=True)
class Analyzer:
    name: str
    analyze: Callable[[Evidence], Iterable[Candidate]]
    recovery_review: bool = True


def _results(report: Trajectory):
    if report["schema"] != SCHEMA:
        raise ValueError("expected a trajectory")
    results = {}
    segment = 0
    previous = None
    for row in report["transitions"]:
        if (
            not previous
            or previous["next_state"] != {"decision_seq": row["seq"]}
            or previous["metadata"]["turn"] != row["metadata"]["turn"]
        ):
            segment += 1
        previous = row
        if (
            row["quality"]["interrupted"]
            or row["quality"]["execution_complete"] is False
        ):
            previous = None
            continue
        for request, obs in paired_requests(row):
            seq = obs["seq"]
            if obs["start_seq"] is None or obs["status"] not in (
                "tool_error",
                "no_error_reported",
            ):
                continue
            if type(seq) is not int or seq in results or seq <= row["seq"]:
                raise ValueError("invalid or duplicate result reference")
            semantics = request["semantics"]
            results[seq] = Result(
                row["seq"],
                request["block"],
                segment,
                tuple(semantics["action_types"]),
                observation_signals(obs),
                tuple(h["access"] for h in semantics["file_hints"]),
                tuple(p["connector"] for p in semantics["action_evidence"]),
            )
    return MappingProxyType(results)


def _identifier(value):
    return isinstance(value, str) and re.fullmatch("[a-z][a-z0-9_]{0,63}", value)


def _valid(candidate, results):
    if (
        not isinstance(candidate, Candidate)
        or not _identifier(candidate.reason)
        or type(candidate.result_seq) is not int
        or not isinstance(candidate.evidence, tuple)
        or len(candidate.evidence) < 2
        or candidate.result_seq not in candidate.evidence
    ):
        return False
    last = None
    for seq in candidate.evidence:
        if type(seq) is not int or seq not in results:
            return False
        result = results[seq]
        if last is not None and (
            results[last].segment != result.segment or last >= result.decision_seq
        ):
            return False
        last = seq
    return True


RECHECK_OUTCOMES = frozenset(
    ("anomaly_observed", "no_anomaly_observed", "test_failed_to_passed", "unknown")
)


def _review_document(report, findings):
    trace_id = report["trace_id"]
    if not isinstance(trace_id, str) or not re.fullmatch(
        r"sha256:[0-9a-f]{64}", trace_id
    ):
        raise ValueError("invalid trace reference")
    return dict(
        schema="sievol.review-findings",
        trace_id=trace_id,
        findings=findings,
        training_eligible=False,
    )


def _verify_repeat(rows, executions, left, right):
    """Recheck the submitted coordinates against the original trajectory."""
    anchor = rows[left]
    start = anchor["observation"][0]["seq"]
    key = None
    for i in range(left, right + 1):
        row = rows[i]
        if (
            len(row["action"]["requests"]) != 1
            or row["quality"]["interrupted"]
            or not row["quality"]["execution_complete"]
            or check_execution(row)
            or check_declared_tools(row)
            or row["state"]["tools_ref"] != anchor["state"]["tools_ref"]
        ):
            raise ValueError("unverified recheck interval")
        seq = row["observation"][0]["seq"]
        fact = executions.get(seq)
        if (
            not fact
            or type(fact.get("request_ref")) is not int
            or fact["request_ref"] < 0
        ):
            raise ValueError("missing execution evidence")
        if i < right and seq >= rows[i + 1]["seq"]:
            raise ValueError("overlapping execution")
        if i in (left + 1, right) and (
            check_context(row)
            or not any(
                m["role"] == "tool" and m["seq"] == start
                for m in row["state"]["messages"]
            )
        ):
            raise ValueError("original result not visible")
        current = (row["action"]["requests"][0]["name"], fact["request_ref"])
        if i == left:
            key = current
        elif i < right and current == key:
            raise ValueError("earlier identical request")
        elif i == right and current != key:
            raise ValueError("different request")
    return recheck_outcome(anchor, rows[right], executions[start], executions[seq])


def delayed_rechecks(report: Trajectory, records) -> dict:
    """Bind two observations without attributing the change to an intervening action."""
    if not report["context_replayed"]:
        raise ValueError("replayed context required")
    results = _results(report)
    rows = report["transitions"]
    positions = {row["seq"]: i for i, row in enumerate(rows)}
    executions = execution_index(report)
    seen = set()
    findings = []
    for start, end, outcome in records:
        if (
            type(start) is not int
            or type(end) is not int
            or type(outcome) is not str
            or outcome not in RECHECK_OUTCOMES
            or start in seen
            or not _valid(Candidate(start, "recheck", (start, end)), results)
        ):
            raise ValueError("invalid recheck")
        before, after = results[start], results[end]
        if (
            not before.signals
            or positions[after.decision_seq] <= positions[before.decision_seq] + 1
            or outcome
            != _verify_repeat(
                rows,
                executions,
                positions[before.decision_seq],
                positions[after.decision_seq],
            )
        ):
            raise ValueError("invalid delayed recheck")
        seen.add(start)
        findings.append(
            dict(
                kind="delayed_recheck",
                decision_seq=before.decision_seq,
                recheck_seq=after.decision_seq,
                evidence=[start, end],
                outcome=outcome,
            )
        )
    return _review_document(report, findings)


INTERVAL_GAPS = frozenset(
    (
        "context_unavailable",
        "context_boundary",
        "overlapping_interval",
        "incomplete_execution",
        "hidden_anchor",
        "unverified_return",
        "missing_execution_proof",
        "ambiguous_siblings",
        "invalid_anchor",
        "different_request",
        "earlier_repeat",
    )
)


def _selected_request(row, seq, executions):
    """Bind by result coordinate even when sibling requests finish out of order."""
    [(request, observation)] = [
        (req, obs) for req, obs in paired_requests(row) if obs["seq"] == seq
    ]
    ref = executions[seq].get("request_ref")
    if type(ref) is not int or ref < 0:
        raise ValueError("missing request reference")
    return (request["name"], ref), dict(
        action=dict(requests=[request]), observation=[observation]
    )


def interval_findings(report: Trajectory, records) -> dict:
    """Accept only known delayed pairs. Determine the outcome from local evidence."""
    candidates = [
        c
        for c in report["path_analysis"].get("anomaly_rechecks", [])
        if c["intervening_outputs"] > 0
    ]
    rows = report["transitions"]
    positions = {row["seq"]: i for i, row in enumerate(rows)}
    results = _results(report)
    executions = execution_index(report)
    seen = set()
    findings = []
    for check, (start, end, gap) in zip(candidates, records, strict=True):
        if (
            type(start) is not int
            or type(end) is not int
            or start in seen
            or (start, end) != (check["from_result_seq"], check["to_result_seq"])
            or (gap is not None and (type(gap) is not str or gap not in INTERVAL_GAPS))
        ):
            raise ValueError("invalid review coordinates or gap")
        seen.add(start)
        first, last = check["from_decision_seq"], check["to_decision_seq"]
        left, right = positions[first], positions[last]
        item = dict(
            kind="interval_review",
            decision_seq=first,
            recheck_seq=last,
            evidence=[start, end],
            gap=gap,
            outcome=None,
        )
        if gap is None:
            if (
                not report["context_replayed"]
                or not _valid(Candidate(start, "recheck", (start, end)), results)
                or not results[start].signals
                or right - left - 1 != check["intervening_outputs"]
                or any(
                    check_context(row) or check_execution(row)
                    for row in rows[left : right + 1]
                )
                or not any(
                    m["role"] == "tool" and m["seq"] == start
                    for m in rows[right]["state"]["messages"]
                )
            ):
                raise ValueError("unverified review interval")
            a, before = _selected_request(rows[left], start, executions)
            b, after = _selected_request(rows[right], end, executions)
            if a != b:
                raise ValueError("different request")
            item["outcome"] = recheck_outcome(
                before, after, executions[start], executions[end]
            )
        findings.append(item)
    return _review_document(report, findings)


CHANGE_GAPS = frozenset(
    (
        "mixed_signals",
        "parallel_requests",
        "uncertain_execution",
        "multiple_changes",
        "other_possible_effect",
        "no_isolated_change",
    )
)


def inspection_findings(report: Trajectory, records, *, allow_gaps=False) -> dict:
    """Bind observation-only review hints, including returns without a recorded start."""
    if report["schema"] != SCHEMA:
        raise ValueError("expected a trajectory")
    windows = {
        (r["from_result_seq"], r["to_result_seq"]): r
        for r in report["path_analysis"].get("anomaly_rechecks", [])
    }
    targets = {
        obs["seq"]: (row["seq"], req["block"])
        for row in report["transitions"]
        if not row["quality"]["interrupted"]
        for req, obs in paired_requests(row)
        if obs["status"] in ("no_error_reported", "result_only")
        and req["semantics"]["action_types"] == ["modify"]
        and not observation_signals(obs)
        and not (
            allow_gaps
            and (
                obs.get("display_incomplete")
                or obs.get("shell", {}).get("clipped_hint")
            )
        )
    }
    findings = []
    for start, target, end in records:
        if type(start) is not int or type(end) is not int:
            raise ValueError("invalid inspection coordinate")
        window = windows.pop((start, end), None)
        if not window or (allow_gaps and not window["intervening_outputs"]):
            raise ValueError("unknown or duplicate inspection")
        if allow_gaps and type(target) is str and target in CHANGE_GAPS:
            findings.append(dict(kind="change_gap", evidence=[start, end], gap=target))
            continue
        if type(target) is not int or target not in targets:
            raise ValueError("invalid inspection target")
        if allow_gaps and (
            window["new_signals"]
            or set(window["signal_changes"].values()) != {"cleared"}
        ):
            raise ValueError("unresolved signals")
        seq, block = targets[target]
        if not start < seq < target < window["to_decision_seq"] < end:
            raise ValueError("inspection outside observation window")
        findings.append(
            dict(
                kind="inspect_request",
                decision_seq=seq,
                block=block,
                evidence=[start, target, end],
                from_decision_seq=window["from_decision_seq"],
                to_decision_seq=window["to_decision_seq"],
            )
        )
    return _review_document(report, findings)


def review_findings(report: Trajectory, candidates: Iterable[Candidate]) -> dict:
    """Publish trace-bound review suggestions without analyzer diagnostics or scores."""
    results = _results(report)
    findings = []
    seen = set()
    for item in candidates:
        if (
            not _valid(item, results)
            or item.reason != "recovery_candidate"
            or not item.evidence[0] < item.result_seq < item.evidence[-1]
            or item in seen
        ):
            raise ValueError("invalid or duplicate recovery finding")
        seen.add(item)
        target = results[item.result_seq]
        findings.append(
            dict(
                kind="recovery_candidate",
                decision_seq=target.decision_seq,
                block=target.block,
                result_seq=item.result_seq,
                evidence=list(item.evidence),
            )
        )
    findings.sort(key=lambda row: (row["result_seq"], row["evidence"]))
    return _review_document(report, findings)


def analyze_steps(report: Trajectory, analyzers, process):
    """Validate evidence coordinates and reference existing, gated recovery proposals."""
    results = _results(report)
    indices = {
        (p["decision_seq"], p["block"]): i
        for i, p in enumerate(process)
        if p["aspect"] == "recovery"
    }
    output = {}
    for analyzer in analyzers:
        if (
            not isinstance(analyzer, Analyzer)
            or not _identifier(analyzer.name)
            or analyzer.name in output
            or not callable(analyzer.analyze)
            or type(analyzer.recovery_review) is not bool
        ):
            raise ValueError("invalid or duplicate analyzer")
        seen = set()
        rows = []
        inputs = Evidence(results, deepcopy(report["path_analysis"]))
        for item in analyzer.analyze(inputs):
            if not _valid(item, results) or item in seen:
                raise ValueError("invalid or duplicate review candidate")
            seen.add(item)
            ref = results[item.result_seq]
            rows.append(
                dict(
                    decision_seq=ref.decision_seq,
                    block=ref.block,
                    result_seq=item.result_seq,
                    reason=item.reason,
                    evidence=list(item.evidence),
                    **({} if analyzer.recovery_review else {"recovery_review": False}),
                    process_index=indices.get((ref.decision_seq, ref.block))
                    if analyzer.recovery_review
                    else None,
                )
            )
        output[analyzer.name] = sorted(
            rows, key=lambda x: (x["result_seq"], x["reason"], x["evidence"])
        )
    return output
