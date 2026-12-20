"""Compare requested actions with an explicitly scoped objective, before execution."""

from .trajectory import Action, State

# Generic execution and unknown actions can never establish intent.
ACTION_TYPES = frozenset(
    "inspect explore search modify install build diagnose verify ask send present update_goal".split()
)


def valid_rubric(params):
    if set(params) != {"expected", "forbidden"}:
        return False
    for names in params.values():
        if (
            not isinstance(names, list)
            or not all(isinstance(n, str) and n in ACTION_TYPES for n in names)
            or len(set(names)) != len(names)
        ):
            return False
    return bool(params["expected"]) and set(params["expected"]).isdisjoint(
        params["forbidden"]
    )


def _missing(state, seq, objective_seq, prior_result_seq):
    if objective_seq is None:
        return "missing_objective"
    if state["visibility"] != "replayed" or state["before_seq"] != seq:
        return "unverified_context"
    messages = state["messages"]
    if any(m["seq"] >= seq for m in messages):
        return "invalid_context_boundary"
    users = [m["seq"] for m in messages if m["role"] == "user"]
    if objective_seq not in users:
        return "objective_not_visible"
    if users[-1] != objective_seq:
        return "newer_user_message"
    if prior_result_seq is not None:
        start = next(i for i, m in enumerate(messages) if m["seq"] == objective_seq)
        if not any(
            m["role"] == "tool" and m["seq"] == prior_result_seq
            for m in messages[start + 1 :]
        ):
            return "prior_result_not_visible"
    return None


def compare_actions(
    state: State, action: Action, seq, objective_seq, prior_result_seq, params
):
    """No observations, rewards, future states or task outcome enter this comparison."""
    evidence = dict(
        objective_seq=objective_seq, prior_result_seq=prior_result_seq, parts=[]
    )
    missing = _missing(state, seq, objective_seq, prior_result_seq)
    if missing:
        return "unknown", dict(evidence, reason=missing)
    for request in action["requests"]:
        for part in request["semantics"]["action_evidence"]:
            kind = part["type"]
            if not request["arguments_valid_json"]:
                match = "uncertain"
            elif kind in params["forbidden"]:
                match = "forbidden"
            elif kind in params["expected"]:
                match = "expected"
            else:
                match = "uncertain"
            evidence["parts"].append(
                dict(
                    block=request["block"],
                    command_index=part["command_index"],
                    connector=part["connector"],
                    action_type=kind,
                    rule=part["rule"],
                    match=match,
                )
            )
    matches = {p["match"] for p in evidence["parts"]}
    if "forbidden" in matches:
        return "contradicted", dict(evidence, reason="forbidden_action_requested")
    if not action["requests"]:
        return "unknown", dict(evidence, reason="no_tool_request")
    if matches == {"expected"} and all(
        r["semantics"]["action_evidence"] for r in action["requests"]
    ):
        return "supported", dict(evidence, reason="all_actions_expected")
    return "unknown", dict(evidence, reason="unresolved_action")
