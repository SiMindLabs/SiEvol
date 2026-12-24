"""Reference-only failure review. Separate observations, claims and decision labels."""

from collections import Counter, defaultdict
from copy import deepcopy

from .evidence import document_id
from .trajectory import SCHEMA, observation_signals, paired_requests


def _claims(report, document, targets):
    grouped = defaultdict(list)
    if document is None:
        return grouped
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", "trace_id", "claims"}
        or document["schema"] != "sievol.attributions"
        or document["trace_id"] != report["trace_id"]
        or not isinstance(document["claims"], list)
    ):
        raise ValueError("invalid attribution document or trace_id mismatch")
    for index, item in enumerate(document["claims"]):
        if (
            not isinstance(item, dict)
            or set(item) != {"result_seq", "cause", "source"}
            or type(item["result_seq"]) is not int
            or item["result_seq"] not in targets
            or item["source"] not in ("human_review", "runtime", "rule")
            or item["cause"]
            not in ("model_decision", "tool", "environment", "expected", "unknown")
        ):
            raise ValueError(f"invalid attribution at index {index}")
        grouped[item["result_seq"]].append(
            {"index": index, "source": item["source"], "cause": item["cause"]}
        )
    return grouped


def _hints(obs):
    # These conventional exit codes are only display hints, never assignments of blame.
    shell = obs.get("shell", {})
    hints = []
    code = shell.get("exit_code")
    if code == 127:
        hints.append("command_not_found_candidate")
    if code == 126:
        hints.append("cannot_execute_candidate")
    if shell.get("timeout_hint") or code == 124:
        hints.append("timeout_candidate")
    return hints


def bad_cases(report, attributions=None):
    if report.get("schema") != SCHEMA or not report.get("trace_id"):
        raise ValueError("bad cases require a trace-bound trajectory")
    paths = report["path_analysis"]
    chains = {c["anchor_result_seq"]: c for c in paths["shell_chains"]}
    recoveries = defaultdict(list)
    for attempt in paths["recoveries"]:
        recoveries[attempt["failure_result_seq"]].append(dict(attempt))
    origins = {
        item["failure_result_seq"]: item["upstream_result_seqs"]
        for item in paths["reported_failure_origins"]
    }
    later = {
        item["result_seq"]: item["first_later_output_seq"]
        for item in paths.get("review", {}).get("observed_order", [])
    }
    delayed = {
        item["terminal_result_seq"]: item["pending_result_seq"]
        for item in paths.get("delayed_results", [])
    }
    rechecks = {r["from_result_seq"]: r for r in paths.get("anomaly_rechecks", [])}
    cases = []
    locations = {}
    for row in report["transitions"]:
        for request, obs in paired_requests(row):
            seq = obs["seq"]
            if seq is None:
                continue
            location = dict(
                decision_seq=row["seq"], block=request["block"], result_seq=seq
            )
            locations[seq] = location
            signals = observation_signals(obs)
            if not signals:
                continue
            chain = chains.get(seq)
            if seq in delayed:
                scope = "delayed_result"
            elif "shell" not in obs and not chain:
                scope = "other_tool"
            elif obs["status"] == "result_only":
                scope = "shell_result"
            elif len(row["action"]["requests"]) > 1:
                scope = "parallel_bash"
            else:
                scope = "bash_chain" if chain else "unlinked_bash"
            cases.append(
                dict(
                    **location,
                    signals=list(signals),
                    scope=scope,
                    anomaly_recheck=deepcopy(rechecks.get(seq)),
                    pending_result_seq=delayed.get(seq),
                    first_later_output_seq=later.get(seq),
                    hints=_hints(obs),
                    exit_code=obs.get("shell", {}).get("exit_code"),
                    reported_origins=[dict(locations[r]) for r in origins.get(seq, [])],
                    recovery_attempts=recoveries[seq],
                    chain_outcome=chain["outcome"] if chain else None,
                    followup_result_seqs=[s["result_seq"] for s in chain["followups"]]
                    if chain
                    else [],
                    loop_candidate=bool(chain and chain["loop_candidate"]),
                )
            )
    claims = _claims(report, attributions, {case["result_seq"] for case in cases})
    by_decision = defaultdict(list)
    for case in cases:
        evidence = claims[case["result_seq"]]
        known = {item["cause"] for item in evidence if item["cause"] != "unknown"}
        cause = next(iter(known)) if len(known) == 1 else "unknown"
        case.update(
            reported_cause=cause, cause_conflict=len(known) > 1, claim_evidence=evidence
        )
        by_decision[case["decision_seq"]].append(case)
    # A reviewer can reject a decision even when the tool did not report an error.
    reviews = []
    for review in report["feedback"]["decision_feedback"]:
        if review["verdict"] != "contradicted" and not review["conflict"]:
            continue
        relevant = [
            case
            for case in by_decision[review["decision_seq"]]
            if review["block"] is None or review["block"] == case["block"]
        ]
        candidate = not review["conflict"] and all(
            not case["cause_conflict"]
            and not case["reported_origins"]
            and case["reported_cause"] in ("unknown", "model_decision")
            for case in relevant
        )
        reviews.append(
            dict(
                decision_seq=review["decision_seq"],
                block=review["block"],
                aspect=review["aspect"],
                conflict=review["conflict"],
                evidence_indices=[e["index"] for e in review["evidence"]],
                negative_review_candidate=candidate,
            )
        )
    return dict(
        schema="sievol.bad-cases",
        trace_id=report["trace_id"],
        feedback_id=report["feedback"]["feedback_id"],
        attribution_id=document_id(attributions) if attributions is not None else None,
        declared_links_id=document_id(paths["declared_links"]),
        task_outcome=report["task_outcome"],
        failed_task_check_indices=[
            i
            for i, c in enumerate(report["feedback"]["task_checks"])
            if c["status"] == "failed"
        ],
        counts=dict(
            cases=len(cases),
            scopes=dict(Counter(c["scope"] for c in cases)),
            signals=dict(Counter(s for c in cases for s in c["signals"])),
            hints=dict(Counter(h for c in cases for h in c["hints"])),
            reported_causes=dict(Counter(c["reported_cause"] for c in cases)),
            with_reported_origins=sum(bool(c["reported_origins"]) for c in cases),
            conflicts=sum(c["cause_conflict"] for c in cases),
            negative_review_candidates=sum(
                r["negative_review_candidate"] for r in reviews
            ),
        ),
        cases=cases,
        decision_reviews=reviews,
        training_eligible=False,
    )
