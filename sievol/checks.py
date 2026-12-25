"""Independent evidence checks. Each consumer chooses which facts it needs."""

from .feedback import summarize_verdicts
from .trajectory import observation_signals, paired_requests


def index_reviews(report, document):
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", "trace_id", "reviews"}
        or document["schema"] != "sievol.candidate-review"
        or document["trace_id"] != report["trace_id"]
        or not isinstance(document["reviews"], list)
    ):
        raise ValueError("invalid candidate review or trace_id mismatch")
    decisions = {row["seq"] for row in report["transitions"]}
    reviews = {}
    for index, item in enumerate(document["reviews"]):
        if not isinstance(item, dict) or set(item) != {
            "decision_seq",
            "permission",
            "sensitivity",
        }:
            raise ValueError(f"invalid review fields at index {index}")
        seq = item["decision_seq"]
        if (
            type(seq) is not int
            or seq not in decisions
            or seq in reviews
            or item["permission"] not in ("allowed", "denied", "unknown")
            or item["sensitivity"] not in ("cleared", "sensitive", "unknown")
        ):
            raise ValueError(f"invalid or duplicate review at index {index}")
        reviews[seq] = item
    return reviews


def check_access(review):
    reasons = []
    if review.get("permission") != "allowed":
        reasons.append(
            "permission_denied"
            if review.get("permission") == "denied"
            else "permission_unknown"
        )
    if review.get("sensitivity") != "cleared":
        reasons.append(
            "sensitive_data"
            if review.get("sensitivity") == "sensitive"
            else "sensitivity_unknown"
        )
    return reasons


def _prior(value, seq):
    return type(value) is int and 0 <= value < seq


def check_context(row):
    """History rewrites can reorder references, but cannot introduce future events."""
    state, seq = row["state"], row["seq"]
    if state["visibility"] != "replayed":
        return ["context_unavailable"]
    reasons = []
    messages = [message["seq"] for message in state["messages"]]
    if (
        not messages
        or not state["snapshot_ref"]
        or type(state["before_seq"]) is not int
        or state["before_seq"] != seq
        or not all(_prior(ref, seq) for ref in messages)
        or len(set(messages)) != len(messages)
    ):
        reasons.append("missing_context")
    if not _prior(state["step_start_seq"], seq):
        reasons.append("missing_step_boundary")
    return reasons


def check_declared_tools(row):
    """Static declarations should map each name and index to one another."""
    state = row["state"]
    if state["visibility"] != "replayed":
        return ["context_unavailable"]
    count = state["tool_count"]
    if (
        not state["tools_ref"]
        or not _prior(state["header_seq"], row["seq"])
        or type(count) is not int
        or count < 1
    ):
        return ["missing_tools"]
    if state["tool_scope"] != "static":
        return ["uncertain_tool_set"]
    indices = row["evidence"]["declared_tool_indices"]
    if len(indices) != len(row["action"]["requests"]) or not all(
        _prior(i, count) for i in indices
    ):
        return ["undeclared_tool"]
    by_name, by_index = {}, {}
    for action, index in zip(row["action"]["requests"], indices, strict=True):
        name = action["name"]
        if (
            by_name.setdefault(name, index) != index
            or by_index.setdefault(index, name) != name
        ):
            return ["inconsistent_tool_mapping"]
    return []


def check_execution(row):
    """Check within-call chronology without imposing an order on parallel results."""
    seen = set()
    reasons = []
    previous_block = -1
    try:
        pairs = paired_requests(row)
    except ValueError:
        return ["inconsistent_observation"]
    for action, observation in pairs:
        block = action["block"]
        if type(block) is not int or block <= previous_block:
            reasons.append("inconsistent_request")
        else:
            previous_block = block
        start = observation["start_seq"]
        result = observation["seq"]
        if (
            start is None
            or result is None
            or observation["status"] not in ("tool_error", "no_error_reported")
        ):
            reasons.append("incomplete_execution")
        elif (
            type(start) is not int
            or type(result) is not int
            or not row["seq"] < start < result
            or start in seen
            or result in seen
        ):
            reasons.append("inconsistent_execution")
        else:
            seen.update((start, result))
    return reasons


def execution_index(report):
    """Result coordinates must identify a single execution within this trace."""
    executions = {}
    for fact in report["path_analysis"].get("executed_requests", []):
        seq = fact["result_seq"]
        if type(seq) is not int or seq in executions:
            raise ValueError("invalid execution reference")
        executions[seq] = fact
    return executions


def observation_marker(obs, execution=None):
    """Missing output is not evidence of a clean run. Preserve explicit errors."""
    if observation_signals(obs):
        return "anomaly_observed"
    if (
        obs["status"] != "no_error_reported"
        or obs.get("display_incomplete")
        or (execution is not None and execution.get("display_incomplete") is not False)
        or obs.get("shell", {}).get("clipped_hint")
    ):
        return "unknown"
    return "no_anomaly_observed"


def test_reading(obs):
    """Accept only unambiguous test summaries consistent with the recorded exit."""
    shell = obs.get("shell", {})
    if (
        obs["status"] != "no_error_reported"
        or obs.get("display_incomplete")
        or shell.get("clipped_hint")
        or shell.get("timeout_hint")
    ):
        return None
    summary = shell.get("test_summary")
    if summary == "passed" and not observation_signals(obs):
        return "passed"
    if summary == "failed" and shell.get("exit_code") != 0:
        return "failed"
    return None


def recheck_outcome(before, after, first, last):
    """Classify a verified pair, independently of task completion or attribution."""
    marker = observation_marker(after["observation"][0], last)
    if marker != "no_anomaly_observed":
        return marker
    if (
        first.get("display_incomplete") is False
        and first.get("test_comparable") is True
        and last.get("test_comparable") is True
        and all(
            set(row["action"]["requests"][0]["semantics"]["action_types"]) == {"verify"}
            for row in (before, after)
        )
        and test_reading(before["observation"][0]) == "failed"
        and test_reading(after["observation"][0]) == "passed"
    ):
        return "test_failed_to_passed"
    return marker


def has_consistent_feedback(item):
    """Verify the aggregate against its references, without judging task value."""
    evidence = item["evidence"]
    indices = set()
    for entry in evidence:
        index = entry["index"]
        if (
            type(index) is not int
            or index < 0
            or index in indices
            or entry["source"] not in ("human_review", "rule")
            or entry["verdict"] not in ("supported", "contradicted", "unknown")
        ):
            return False
        indices.add(index)
    verdict, conflict = summarize_verdicts(evidence)
    return (
        bool(evidence) and item["verdict"] == verdict and item["conflict"] is conflict
    )
