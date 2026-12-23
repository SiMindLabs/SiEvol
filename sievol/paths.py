"""Retrospective execution evidence, isolated from decision state and action hints."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass

from .resources import ResourceHistory
from .trajectory import observation_signals
from .semantics import Attempt, annotate


@dataclass(frozen=True)
class HistoryBoundary:
    """A gap or source change across which we must not infer continuity."""

    seq: int


def _completed(decision, starts, results):
    """Return a batch of unambiguous attempts. Never link parallel siblings."""
    targets = Counter(r.match.target for r in decision.requests if r.match)
    batch = []
    for request in decision.requests:
        key = decision.turn, decision.step, request.call_id
        start, result = starts.get(key), results.get(key)
        match = request.match
        if match is None or match.opaque:
            # An unscoped mutation could supersede anything being tracked.
            if request.intent.potential_effect != "read_only":
                return None
            continue
        if (
            (match.target is not None and targets[match.target] != 1)
            or not start
            or start.match != match
            or not result
            or result.status not in ("tool_error", "no_error_reported")
        ):
            return None
        batch.append((request, result))
    return batch


def _compare(prior, request, result, observations, recoveries):
    """A relationship is a hypothesis. Only a complete read can check a write."""
    current = request.match
    evidence = annotate(request.intent, request.name, current, prior)
    kind = evidence["recovery_strategy"]
    previous = observations[prior.result_seq]
    link = {"from_result_seq": prior.result_seq, "to_result_seq": result.seq}
    if kind in ("retry_candidate", "repair_candidate", "switch_tool_candidate"):
        recoveries[result.seq] = {
            "failure_result_seq": prior.result_seq,
            "attempt_result_seq": result.seq,
            "check_result_seq": None,
            "status": "attempt_failed"
            if result.status == "tool_error"
            else "unverified",
        }
        if (
            kind == "retry_candidate"
            and result.failure_signal is not None
            and previous.failure_signal == result.failure_signal
        ):
            link["no_progress_candidate"] = "same_error"
    elif evidence["rule"] == "read_after_write":
        kind = "readback_candidate"
        expected = prior.key.expected_lines
        observed = result.readback
        check = "unverified"
        if (
            expected is not None
            and not current.partial_read
            and observed is not None
            and observed.target == current.target
            and result.status == "no_error_reported"
        ):
            check = "text_match" if observed.lines == expected else "text_mismatch"
        link["check"] = check
        if prior.result_seq in recoveries:
            recoveries[prior.result_seq].update(
                check_result_seq=result.seq, status=check
            )
    elif (
        request.intent.operation == "read"
        and prior.name == request.name
        and current == prior.key
        and not current.partial_read
        and result.readback is not None
        and result.readback.target == current.target
        and previous.readback == result.readback
    ):
        kind = "repeat_read_candidate"
        link["no_progress_candidate"] = "unchanged_text"
    else:
        return None
    return {**link, "kind": kind}


def analyze_paths(decisions, starts, results, barriers):
    """Track the last observation per target within an uninterrupted turn."""
    observations = {obs.seq: obs for obs in results.values()}
    links = []
    recoveries = {}
    history = {}
    resources = ResourceHistory()
    cuts = sorted(barriers)
    previous = None
    for index, decision in enumerate(decisions):
        boundary = decision.state.step_start_seq
        # A result received after the next model step starts is ambiguous.
        next_boundary = None
        if index + 1 < len(decisions):
            following = decisions[index + 1]
            next_boundary = following.state.step_start_seq
            if next_boundary is None:
                next_boundary = following.seq
        if (
            previous is None
            or previous.turn != decision.turn
            or decision.step != previous.step + 1
            or boundary is None
            or bisect_right(cuts, previous.seq) != bisect_right(cuts, decision.seq)
        ):
            history.clear()
            resources.reset()
        previous = decision
        batch = _completed(decision, starts, results)
        if (
            batch is None
            or boundary is None
            or decision.interrupted
            or any(
                (next_boundary is not None and result.seq >= next_boundary)
                or bisect_right(cuts, decision.seq) != bisect_right(cuts, result.seq)
                for _, result in batch
            )
        ):
            history.clear()
            resources.reset()
            continue
        resources.observe_batch(batch)
        for request, result in batch:
            target = request.match.target
            if target is None:
                continue
            prior = history.get(target)
            if prior and prior.result_seq < boundary:
                link = _compare(prior, request, result, observations, recoveries)
                if link:
                    links.append(link)
            history[target] = Attempt(
                request.name,
                request.intent.operation,
                request.match,
                result.seq,
                result.status,
            )
    return {
        "schema": "sievol.paths",
        "candidate_links": links,
        "resource_links": resources.links,
        "state_changes": resources.changes,
        "version_conflicts": resources.conflicts,
        "recoveries": list(recoveries.values()),
        "declared_links": [],
        "reported_failure_origins": [],
        "failures_without_reported_cause": sorted(
            seq for seq, result in observations.items() if result.status == "tool_error"
        ),
    }


def with_dependencies(report, document):
    """Attach reviewer/runtime declarations to this exact export, never to state."""
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", "trace_id", "links"}
        or document["schema"] != "sievol.dependencies"
        or document["trace_id"] != report["trace_id"]
        or not isinstance(document["links"], list)
    ):
        raise ValueError("invalid dependency document or trace_id mismatch")

    # Use step boundaries in both the light and replayed decision contracts.
    results = {}
    signals = set()
    tool_errors = set()
    for row in report["transitions"]:
        state = row["state"]
        boundary = state["step_start_seq"]
        for observation in row["observation"]:
            if observation["start_seq"] is not None and observation["status"] in (
                "tool_error",
                "no_error_reported",
            ):
                results[observation["seq"]] = boundary
                if observation["status"] == "tool_error":
                    tool_errors.add(observation["seq"])
                if observation_signals(observation):
                    signals.add(observation["seq"])

    seen = set()
    causes = {}
    for index, link in enumerate(document["links"]):
        if not isinstance(link, dict) or set(link) != {
            "from_result_seq",
            "to_result_seq",
            "kind",
        }:
            raise ValueError(f"invalid dependency fields at link {index}")
        source, target = link["from_result_seq"], link["to_result_seq"]
        if (
            type(source) is not int
            or type(target) is not int
            or source not in results
            or target not in results
            or results[target] is None
            or source >= results[target]
            or (source, target) in seen
        ):
            raise ValueError(
                f"unknown, non-prior or duplicate dependency at link {index}"
            )
        seen.add((source, target))
        if link["kind"] == "reported_failure_cause":
            if target not in signals:
                raise ValueError(f"target has no anomaly at link {index}")
            causes.setdefault(target, set()).add(source)
        elif link["kind"] != "dependency":
            raise ValueError(f"invalid dependency kind at link {index}")

    # Earlier-only references form a DAG. Traverse only explicitly reported
    # causes. An ordinary dependency cannot propagate a failure attribution.
    origins = {}
    for target in sorted(causes):
        origins[target] = {
            root for source in causes[target] for root in origins.get(source, (source,))
        }

    paths = report["path_analysis"]
    # Replacing an existing review must also restore any retracted causes.
    failures = tool_errors | set(paths["failures_without_reported_cause"])
    return {
        **report,
        "path_analysis": {
            **paths,
            "declared_links": [dict(link) for link in document["links"]],
            "reported_failure_origins": [
                {"failure_result_seq": target, "upstream_result_seqs": sorted(sources)}
                for target, sources in origins.items()
            ],
            "failures_without_reported_cause": sorted(failures - causes.keys()),
        },
    }


def adjacent_file_hints(decisions, rows, starts, results):
    """Compare requested file operands across linked steps, never inferred effects."""
    previous = {}
    comparisons = {}
    links = []
    for decision, row in zip(decisions, rows, strict=True):
        current = {}
        if not decision.interrupted and row["quality"]["execution_complete"]:
            by_block = {o["block"]: o for o in row["observation"]}
            for request in decision.requests:
                observation = by_block[request.block]
                start = starts.get((decision.turn, decision.step, request.call_id))
                if not start or not request.match or start.match != request.match:
                    current.clear()
                    break
                for index, hint in enumerate(request.intent.files):
                    if not hint.absolute:
                        continue
                    # Repeated operands or competing parallel requests are ambiguous.
                    if hint.identity in current or hint.access == "destination":
                        current[hint.identity] = None
                        continue
                    result = results[decision.turn, decision.step, request.call_id]
                    if (
                        result.status == "no_error_reported"
                        and result.shell
                        and result.shell.display_key
                    ):
                        comparisons[result.seq] = (
                            request.match.arguments,
                            result.shell.display_key,
                        )
                    current[hint.identity] = dict(
                        result_seq=observation["seq"],
                        hint_index=index,
                        command_index=hint.command_index,
                        access=hint.access,
                    )
            for key, target in current.items():
                source = previous.get(key)
                if source and target:
                    link = {
                        "from": source,
                        "to": target,
                        "evidence": "same_absolute_path",
                    }
                    a = comparisons.get(source["result_seq"])
                    b = comparisons.get(target["result_seq"])
                    if (
                        a
                        and b
                        and a[0] == b[0]
                        and source["access"] == target["access"] == "read"
                    ):
                        link["same_request_display"] = (
                            "identical" if a[1] == b[1] else "different"
                        )
                    links.append(link)
        previous = current if row["next_state"] else {}
    return links


def review_paths(decisions, results, barriers):
    """Retrospective coordinates only. A later output need not have seen a return."""
    if not any(result.status == "result_only" for result in results.values()):
        return {}
    cuts = sorted([*barriers, *(d.seq for d in decisions if d.interrupted)])
    positions = [d.seq for d in decisions]
    followups = []
    candidates = []
    latest = {}
    for decision in decisions:
        if decision.interrupted:
            continue
        segment = bisect_right(cuts, decision.seq)
        for request in decision.requests:
            key = decision.turn, decision.step, request.call_id
            result = results.get(key)
            # Only exact tool and input equality, including execution options.
            # Overlapping requests supersede the reference without a retry claim.
            if request.match is not None and request.arguments_valid is True:
                identity = (
                    decision.turn,
                    segment,
                    request.name,
                    request.match.arguments,
                )
                prior = latest.get(identity)
                if prior is not None and prior.seq < decision.seq:
                    candidates.append(
                        dict(
                            from_result_seq=prior.seq,
                            to_decision_seq=decision.seq,
                            block=request.block,
                            basis="same_tool_and_arguments",
                            hypothesis="repeat_candidate",
                        )
                    )
                latest[identity] = (
                    result if result and result.status == "result_only" else None
                )
            if not result or result.status != "result_only":
                continue
            # A parallel sibling emitted before this result cannot be its follow-up.
            index = bisect_right(positions, result.seq)
            if index == len(decisions):
                continue
            target = decisions[index]
            if (
                target.turn != decision.turn
                or bisect_right(cuts, target.seq) != segment
            ):
                continue
            followups.append(
                dict(
                    request_seq=decision.seq,
                    result_seq=result.seq,
                    first_later_output_seq=target.seq,
                )
            )
    return {"review": {"observed_order": followups, "hypotheses": candidates}}
