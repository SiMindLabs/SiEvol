"""Explicit, retrospective review extensions. No model inputs or reward writes."""

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
import re
from types import MappingProxyType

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
