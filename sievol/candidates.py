"""Build reference-only tool-selection SFT candidates, one per model output."""

from .checks import (
    check_access,
    check_context,
    check_declared_tools,
    check_execution,
    has_consistent_feedback,
    index_reviews,
)
from .evidence import document_id
from .trajectory import SCHEMA, paired_requests


def _selection_reasons(row, review, selections, unmatched_steps):
    """Only evaluate evidence relevant to the full ordered tool-selection target."""
    if not row["action"]["requests"]:
        return ["no_tool_request"]
    reasons = check_context(row)
    reasons.extend(check_declared_tools(row))
    if row["quality"]["interrupted"]:
        reasons.append("interrupted")
    reasons.extend(check_access(review))
    reasons.extend(check_execution(row))
    if (row["metadata"]["turn"], row["metadata"]["step"]) in unmatched_steps:
        reasons.append("unmatched_step_execution")
    for action in row["action"]["requests"]:
        item = selections.get((row["seq"], action["block"]))
        if not item:
            reasons.append("selection_unreviewed")
        elif not has_consistent_feedback(item):
            reasons.append("selection_inconsistent")
        elif item["conflict"]:
            reasons.append("selection_conflict")
        elif item["verdict"] != "supported":
            reasons.append("selection_" + item["verdict"])
    return list(dict.fromkeys(reasons))


def _candidate(row, selections):
    state = row["state"]
    evidence = []
    for (action, observation), index in zip(
        paired_requests(row), row["evidence"]["declared_tool_indices"], strict=True
    ):
        item = selections[row["seq"], action["block"]]
        evidence.append(
            {
                "block": action["block"],
                "tool_index": index,
                "start_seq": observation["start_seq"],
                "result_seq": observation["seq"],
                "support_indices": [
                    e["index"] for e in item["evidence"] if e["verdict"] == "supported"
                ],
            }
        )
    # Explicit allowlist. Do not copy transitions, observations or future labels.
    return {
        "decision_seq": row["seq"],
        "input_ref": {
            "snapshot_ref": state["snapshot_ref"],
            "message_seqs": [message["seq"] for message in state["messages"]],
            "header_seq": state["header_seq"],
            "tools_ref": state["tools_ref"],
            "tool_count": state["tool_count"],
        },
        "target": [action["name"] for action in row["action"]["requests"]],
        "evidence": evidence,
        "training_eligible": False,
    }


def resolve_repeated_inputs(candidates, input_key):
    """Compare eligible outputs only. Never use excluded labels to resolve a tie."""
    groups = {}
    for candidate in candidates:
        groups.setdefault(input_key(candidate), []).append(candidate)

    for group in groups.values():
        conflict = any(item["target"] != group[0]["target"] for item in group)
        for index, item in enumerate(group):
            reason = "duplicate_candidate" if index else None
            yield item, "conflicting_targets" if conflict else reason


def screen_candidates(report, review):
    """Apply evidence and access checks before comparing any inputs."""
    if report.get("schema") != SCHEMA or not report.get("trace_id"):
        raise ValueError("candidates require a trace-bound decision report")
    reviews = index_reviews(report, review) if review is not None else {}
    feedback = report["feedback"]
    selections = {
        (item["decision_seq"], item["block"]): item
        for item in feedback["decision_feedback"]
        if feedback["feedback_id"] and item["aspect"] == "tool_selection"
    }
    unmatched_steps = {
        (event["turn"], event["step"]) for event in report["unmatched_execution"]
    }
    candidates, exclusions = [], {}
    for row in report["transitions"]:
        seq = row["seq"]
        reasons = _selection_reasons(
            row, reviews.get(seq, {}), selections, unmatched_steps
        )
        if reasons:
            exclusions[seq] = reasons
        else:
            candidates.append(_candidate(row, selections))

    return candidates, exclusions


def tool_selection_candidates(report, review=None):
    """Consume a SiEvol decision report. Missing reviews only yield exclusions."""

    def input_key(item):
        refs = item["input_ref"]
        return refs["snapshot_ref"], refs["tools_ref"]

    screened, exclusions = screen_candidates(report, review)
    candidates = []
    for item, reason in resolve_repeated_inputs(screened, input_key):
        if reason:
            exclusions[item["decision_seq"]] = [reason]
        else:
            candidates.append(item)
    excluded = [
        {"decision_seq": seq, "reasons": exclusions[seq]} for seq in sorted(exclusions)
    ]
    return {
        "schema": "sievol.tool-selection-candidates",
        "source": report["source"],
        "trace_id": report["trace_id"],
        "feedback_id": report["feedback"]["feedback_id"],
        "review_id": document_id(review) if review is not None else None,
        "counts": {
            "decisions": len(report["transitions"]),
            "candidates": len(candidates),
            "excluded": len(excluded),
        },
        "candidates": candidates,
        "excluded": excluded,
    }
