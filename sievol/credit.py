"""Associate reviewed recovery scores with specific actions, never distribute task reward."""

from collections import Counter

from .trajectory import paired_requests


def _pattern(chain):
    kinds = [step["kind"] for step in chain["followups"]]
    if chain["outcome"] in ("recheck_passed", "recheck_failed"):
        return chain["outcome"]
    if chain["loop_candidate"]:
        return "loop_candidate"
    if chain["outcome"] == "retry_with_signal":
        return "retry_with_signal"
    if "modification" in kinds:
        if any(
            k in ("inspection", "diagnosis_candidate")
            and "modification" in kinds[i + 1 :]
            for i, k in enumerate(kinds)
        ):
            return "inspect_then_modify"
        return "modification"
    return "other_followup"


def assign_credit(report, process):
    locations = {}
    for row in report["transitions"]:
        for request, obs in paired_requests(row):
            if obs["seq"] is not None:
                locations[obs["seq"]] = dict(
                    decision_seq=row["seq"],
                    block=request["block"],
                    result_seq=obs["seq"],
                )
    reviewed = {
        (p["decision_seq"], p["block"]): i
        for i, p in enumerate(process)
        if p["aspect"] == "recovery"
    }
    credited = set()

    def step(seq, kind):
        location = locations[seq]
        index = reviewed.get((location["decision_seq"], location["block"]))
        score = process[index] if index is not None else None
        if score and score["value"] is not None:
            credited.add(index)
        return dict(
            **location,
            kind=kind,
            process_index=index,
            value=score["value"] if score else None,
            reason=score["reason"] if score else "needs_step_review",
        )

    windows = []
    paths = report["path_analysis"]
    for chain in paths["shell_chains"]:
        if not chain["followups"]:
            continue
        windows.append(
            dict(
                anchor=locations[chain["anchor_result_seq"]],
                pattern=_pattern(chain),
                test_match=chain.get("test_match"),
                steps=[step(s["result_seq"], s["kind"]) for s in chain["followups"]],
            )
        )
    for attempt in paths["recoveries"]:
        steps = [step(attempt["attempt_result_seq"], "repair_attempt")]
        if attempt["check_result_seq"] is not None:
            steps.append(step(attempt["check_result_seq"], "readback"))
        windows.append(
            dict(
                anchor=locations[attempt["failure_result_seq"]],
                pattern=attempt["status"],
                test_match=None,
                steps=steps,
            )
        )
    windows.sort(key=lambda w: w["anchor"]["result_seq"])
    return dict(
        windows=windows,
        patterns=dict(Counter(w["pattern"] for w in windows)),
        credited_process_indices=sorted(credited),
    )


def summarize_credit(records):
    groups = {}
    for item in records:
        if not item["anomalies"]:
            continue
        key = {1: "passed", -1: "failed", None: "withheld"}[item["outcome"]["value"]]
        group = groups.setdefault(
            key,
            dict(
                sessions=0,
                anomalies=0,
                linked_sessions=0,
                windows=0,
                patterns=Counter(),
                sessions_by_pattern=Counter(),
            ),
        )
        credit = item["credit"]
        group["sessions"] += 1
        group["anomalies"] += item["anomalies"]
        group["linked_sessions"] += bool(credit["windows"])
        group["windows"] += len(credit["windows"])
        group["patterns"].update(credit["patterns"])
        group["sessions_by_pattern"].update(credit["patterns"].keys())
    return groups


def review_packet(record):
    """A blind feedback template for linked steps. No scores, outcomes or prior labels."""
    targets = {}
    groups = [w["steps"] for w in record["credit"]["windows"]]
    groups.extend(record.get("analysis", {}).values())
    for group in groups:
        for item in group:
            if not item.get("recovery_review", True):
                continue
            key = item["decision_seq"], item["block"]
            targets[key] = dict(
                decision_seq=key[0],
                block=key[1],
                aspect="recovery",
                source="human_review",
                verdict="unknown",
            )
    return dict(
        schema="sievol.feedback",
        trace_id=record["trace_id"],
        task_checks=[],
        decision_checks=[targets[k] for k in sorted(targets)],
    )
