"""Offline scoring proposals. Keep policy inputs and explicit rewards immutable."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Callable

from .analysis import analyze_steps
from .bad_cases import bad_cases
from .credit import assign_credit
from .evidence import document_id
from .policy import assess, apply_gate
from .trajectory import Transition, paired_requests


@dataclass(frozen=True)
class Metric:
    """Trusted, local, decision-level check returning a verdict or None to skip."""

    name: str
    check: Callable[[Transition], str | None]


_VERDICTS = ("supported", "contradicted", "unknown")


def _judge_votes(document, report, targets):
    """Validate a single offline model/rubric run, without accepting free text."""
    if document is None:
        return
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", "trace_id", "model", "rubric", "checks"}
        or document["schema"] != "sievol.judge"
        or document["trace_id"] != report["trace_id"]
        or not isinstance(document["checks"], list)
        or not all(
            isinstance(document[k], str) and document[k].strip()
            for k in ("model", "rubric")
        )
    ):
        raise ValueError("invalid judge document or trace_id mismatch")
    seen = set()
    for i, item in enumerate(document["checks"]):
        if not isinstance(item, dict) or set(item) != {
            "decision_seq",
            "block",
            "aspect",
            "verdict",
        }:
            raise ValueError(f"invalid judge fields at index {i}")
        seq, block, aspect = item["decision_seq"], item["block"], item["aspect"]
        if (
            type(seq) is not int
            or seq not in targets
            or item["verdict"] not in _VERDICTS
            or aspect not in ("decision", "tool_selection", "arguments", "recovery")
            or (
                block is not None
                if aspect == "decision"
                else type(block) is not int or block not in targets[seq]
            )
        ):
            raise ValueError(f"invalid judge evidence at index {i}")
        key = seq, block, aspect
        if key in seen:
            raise ValueError(f"duplicate judge evidence at index {i}")
        seen.add(key)
        yield key, dict(source="judge", index=i, verdict=item["verdict"])


def _process_votes(report, judge, metrics):
    votes = defaultdict(list)
    targets = {}
    for row in report["transitions"]:
        if row["quality"]["interrupted"]:
            continue
        seq = row["seq"]
        targets[seq] = set()
        for action, _ in paired_requests(row):
            block = action["block"]
            targets[seq].add(block)
            if action["arguments_valid_json"] is False:
                votes[seq, block, "arguments"].append(
                    dict(source="invalid_json", verdict="contradicted")
                )
        for metric in metrics:
            verdict = metric.check(deepcopy(row))
            if verdict is None:
                continue
            if verdict not in _VERDICTS:
                raise ValueError("invalid custom metric verdict")
            votes[seq, None, "custom." + metric.name].append(
                dict(source="custom_rule", verdict=verdict)
            )
    for item in report["feedback"]["decision_feedback"]:
        key = item["decision_seq"], item["block"], item["aspect"]
        votes[key].extend(dict(e) for e in item["evidence"])
    for key, vote in _judge_votes(judge, report, targets):
        votes[key].append(vote)
    return votes


def _process_score(evidence, cases, existing):
    known = {e["verdict"] for e in evidence if e["verdict"] != "unknown"}
    if len(known) > 1:
        return None, "conflict"
    if not known:
        return None, "unknown"
    if not any(e["source"] != "judge" and e["verdict"] != "unknown" for e in evidence):
        return None, "judge_only"
    if existing:
        return None, "explicit_reward"
    value = 1 if "supported" in known else -1
    if value < 0 and any(
        c["cause_conflict"]
        or c["reported_origins"]
        or c["reported_cause"] not in ("unknown", "model_decision")
        for c in cases
    ):
        return None, "attribution_review"
    return value, "direct_evidence"


def _confidence(value, reason, evidence):
    """Evidence strength only. Never infer a calibrated probability."""
    if value is None:
        return "advisory" if reason == "judge_only" else "withheld"
    if any(
        item["source"] == "human_review" and item["verdict"] != "unknown"
        for item in evidence
    ):
        return "reviewed"
    return "rule_based"


def _outcome(report):
    rows = report["transitions"]
    tasks = report["feedback"]["task_checks"]
    result = dict(
        decision_seq=None,
        value=None,
        reason="incomplete_checks",
        evidence=[dict(index=i, **task) for i, task in enumerate(tasks)],
    )
    if report["task_outcome"] == "unknown":
        return result
    if (
        not rows
        or len({r["metadata"]["turn"] for r in rows}) != 1
        or rows[-1]["done"] not in ("completed", "error")
        or rows[-1]["quality"]["interrupted"]
    ):
        return dict(result, reason="ambiguous_terminal")
    last = rows[-1]
    result.update(
        decision_seq=last["seq"], turn_end_seq=last["evidence"]["turn_end_seq"]
    )
    if last["reward"] and last["reward"]["outcome"]:
        return dict(result, reason="explicit_reward")
    return dict(
        result,
        value=1 if report["task_outcome"] == "passed" else -1,
        reason=report["feedback"]["task_rule"],
    )


def evaluate(
    report,
    *,
    judge=None,
    attributions=None,
    metrics=(),
    policy=None,
    scope=None,
    evaluators=(),
    analyzers=(),
):
    """Produce per-aspect process scores and a separate task-level proposal."""
    analyzers = tuple(analyzers)
    metrics = tuple(metrics)
    if not all(
        isinstance(m, Metric)
        and isinstance(m.name, str)
        and re.fullmatch("[a-z][a-z0-9_]{0,63}", m.name)
        and callable(m.check)
        for m in metrics
    ) or len({m.name for m in metrics}) != len(metrics):
        raise ValueError("invalid or duplicate metric")
    evaluators = tuple(evaluators)
    if (policy is None) != (scope is None) or (evaluators and policy is None):
        raise ValueError("policy and scope are required together")
    review = bad_cases(report, attributions)
    assessment = (
        assess(report, policy, scope, evaluators) if policy is not None else None
    )
    cases = defaultdict(list)
    for case in review["cases"]:
        cases[case["decision_seq"]].append(case)
    rows = {row["seq"]: row for row in report["transitions"]}
    test_reports = []
    for row in rows.values():
        for obs in row["observation"]:
            shell = obs.get("shell", {})
            status = shell.get("test_summary")
            if status in ("passed", "failed"):
                test_reports.append(
                    dict(
                        decision_seq=row["seq"],
                        block=obs["block"],
                        result_seq=obs["seq"],
                        status=status,
                        source="display_text",
                        tool_status=obs["status"],
                        exit_code=shell["exit_code"],
                    )
                )
    process = []
    for (seq, block, aspect), evidence in _process_votes(
        report, judge, metrics
    ).items():
        related = [c for c in cases[seq] if block is None or c["block"] == block]
        explicit = rows[seq]["reward"]
        existing = explicit and any(
            block is None or e["block"] in (None, block) for e in explicit["process"]
        )
        value, reason = _process_score(evidence, related, existing)
        process.append(
            dict(
                decision_seq=seq,
                block=block,
                aspect=aspect,
                value=value,
                reason=reason,
                confidence=_confidence(value, reason, evidence),
                evidence=evidence,
                related_result_seqs=[c["result_seq"] for c in related],
            )
        )
    outcome = _outcome(report)
    outcome["confidence"] = (
        "acceptance_based" if outcome["value"] is not None else "withheld"
    )
    if assessment is not None:
        gates = {d["decision_seq"]: d["gate"] for d in assessment["decisions"]}
        for proposal in process:
            apply_gate(proposal, gates[proposal["decision_seq"]])
        apply_gate(outcome, assessment["gate"])
    paths = report["path_analysis"]
    checks = []
    for chain in paths["shell_chains"]:
        if chain["outcome"] in ("recheck_failed", "recheck_passed"):
            checks.append(
                dict(
                    anchor_result_seq=chain["anchor_result_seq"],
                    check_result_seq=chain["followups"][-1]["result_seq"],
                    status=chain["outcome"],
                )
            )
    for link in paths["candidate_links"]:
        if link.get("check") in ("text_match", "text_mismatch"):
            checks.append(
                dict(
                    anchor_result_seq=link["from_result_seq"],
                    check_result_seq=link["to_result_seq"],
                    status=link["check"],
                )
            )
    return dict(
        schema="sievol.reward-proposals",
        **({"policy": assessment} if assessment is not None else {}),
        trace_id=report["trace_id"],
        feedback_id=review["feedback_id"],
        attribution_id=review["attribution_id"],
        declared_links_id=review["declared_links_id"],
        judge_id=document_id(judge) if judge is not None else None,
        custom_metrics=[m.name for m in metrics],
        process=process,
        credit=assign_credit(report, process),
        **(
            {"analysis": analyze_steps(report, analyzers, process)} if analyzers else {}
        ),
        outcome=outcome,
        test_reports=test_reports,
        local_checks=checks,
        anomalies=review["cases"],
        case_counts=review["counts"],
        counts=dict(
            process_scores=sum(p["value"] is not None for p in process),
            outcome_scores=int(outcome["value"] is not None),
            process_reasons=dict(Counter(p["reason"] for p in process)),
            test_reports=len(test_reports),
            local_checks=len(checks),
            anomalies=len(review["cases"]),
        ),
        training_eligible=False,
    )
