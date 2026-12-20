"""Retrospective checks for a whole task and independently reviewed decisions."""

import math
import re

from .evidence import document_id
from .trajectory import SCHEMA


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _task_check(check, index):
    if isinstance(check, dict):
        kind = check.get("kind")
        if kind in ("test_suite", "human_review"):
            if set(check) == {"kind", "status"} and check["status"] in (
                "passed",
                "failed",
                "unknown",
            ):
                return dict(check)
        elif kind == "artifact_sha256" and set(check) == {"kind", "expected", "actual"}:
            expected, actual = check["expected"], check["actual"]
            if _digest(expected) and (actual is None or _digest(actual)):
                status = "unknown"
                if actual is not None:
                    status = "passed" if expected == actual else "failed"
                return {"kind": kind, "status": status}
    raise ValueError(f"invalid task check at index {index}")


def _acceptance(checks):
    # Every listed criterion is required. Empty evidence cannot pass vacuously.
    statuses = {check["status"] for check in checks}
    if "failed" in statuses:
        return "failed", "required_check_failed"
    if statuses == {"passed"}:
        return "passed", "all_required_checks_passed"
    return "unknown", "incomplete_checks" if checks else "no_checks"


def summarize_verdicts(evidence):
    """Unknown reviews abstain. Opposite verdicts remain a conflict."""
    known = {item["verdict"] for item in evidence} - {"unknown"}
    return (next(iter(known)) if len(known) == 1 else "unknown", len(known) > 1)


def _decision_feedback(rows, checks):
    if not checks:
        return []
    targets = {
        row["seq"]: {action["block"] for action in row["action"]["requests"]}
        for row in rows
        if not row["quality"]["interrupted"]
    }
    groups = {}
    for index, check in enumerate(checks):
        if not isinstance(check, dict) or set(check) != {
            "decision_seq",
            "block",
            "aspect",
            "source",
            "verdict",
        }:
            raise ValueError(f"invalid decision check fields at index {index}")
        seq, block, aspect = check["decision_seq"], check["block"], check["aspect"]
        if type(seq) is not int or seq not in targets:
            raise ValueError(f"unknown or interrupted decision at index {index}")
        if aspect == "decision":
            if block is not None:
                raise ValueError(
                    f"whole decision requires a null block at index {index}"
                )
        elif (
            aspect not in ("tool_selection", "arguments", "recovery")
            or type(block) is not int
            or block not in targets[seq]
        ):
            raise ValueError(f"invalid aspect or tool block at index {index}")
        source, verdict = check["source"], check["verdict"]
        if source not in ("human_review", "rule") or verdict not in (
            "supported",
            "contradicted",
            "unknown",
        ):
            raise ValueError(f"invalid decision evidence at index {index}")
        groups.setdefault((seq, block, aspect), []).append(
            {"index": index, "source": source, "verdict": verdict}
        )

    feedback = []
    for (seq, block, aspect), evidence in groups.items():
        verdict, conflict = summarize_verdicts(evidence)
        feedback.append(
            {
                "decision_seq": seq,
                "block": block,
                "aspect": aspect,
                "verdict": verdict,
                "conflict": conflict,
                "evidence": evidence,
            }
        )
    return feedback


def _evaluation(tasks, decisions, feedback_id):
    """Keep task acceptance and decision reviews separate from reward signals."""
    outcome, rule = _acceptance(tasks)
    return {
        "task_outcome": outcome,
        "feedback": {
            "schema": "sievol.evaluation",
            "feedback_id": feedback_id,
            "task_checks": tasks,
            "task_rule": rule,
            "decision_feedback": decisions,
        },
    }


def unreviewed():
    return _evaluation([], [], None)


def _attach_rewards(rows, rewards):
    """Only explicit, trace-bound numeric signals are rewards. Never infer a score."""
    if not isinstance(rewards, list):
        raise ValueError("invalid rewards")
    targets = {row["seq"]: row for row in rows}
    grouped = {}
    seen = set()
    for index, item in enumerate(rewards):
        if not isinstance(item, dict) or set(item) != {
            "decision_seq",
            "block",
            "kind",
            "value",
            "source",
        }:
            raise ValueError(f"invalid reward fields at index {index}")
        seq, block = item["decision_seq"], item["block"]
        kind, source, value = item["kind"], item["source"], item["value"]
        if (
            type(seq) is not int
            or seq not in targets
            or kind not in ("process", "outcome")
            or source not in ("human_review", "rule", "environment", "reward_model")
            or type(value) not in (int, float)
            or (type(value) is float and not math.isfinite(value))
        ):
            raise ValueError(f"invalid reward at index {index}")
        row = targets[seq]
        if kind == "outcome":
            if block is not None or row["done"] not in ("completed", "error"):
                raise ValueError(
                    f"outcome reward requires a terminal decision at index {index}"
                )
        elif row["quality"]["interrupted"] or (
            block is not None
            and (
                type(block) is not int
                or not any(a["block"] == block for a in row["action"]["requests"])
            )
        ):
            raise ValueError(f"invalid process reward target at index {index}")
        key = seq, block, kind, source
        if key in seen:
            raise ValueError(f"duplicate reward at index {index}")
        seen.add(key)
        scores = grouped.setdefault(seq, {"process": [], "outcome": []})
        scores[kind].append(
            {"index": index, "block": block, "source": source, "value": value}
        )
    return [{**row, "reward": grouped.get(row["seq"])} for row in rows]


def with_feedback(report, document):
    """Replace any earlier evaluation of this exact export without mutating it."""
    if (
        report.get("schema") != SCHEMA
        or not isinstance(document, dict)
        or set(document) - {"rewards"}
        != {"schema", "trace_id", "task_checks", "decision_checks"}
        or document["schema"] != "sievol.feedback"
        or not report.get("trace_id")
        or document["trace_id"] != report["trace_id"]
        or not isinstance(document["task_checks"], list)
        or not isinstance(document["decision_checks"], list)
    ):
        raise ValueError("invalid feedback document or trace_id mismatch")
    tasks = [_task_check(item, i) for i, item in enumerate(document["task_checks"])]
    decisions = _decision_feedback(report["transitions"], document["decision_checks"])
    rows = _attach_rewards(report["transitions"], document.get("rewards", []))
    return {
        **report,
        "transitions": rows,
        **_evaluation(tasks, decisions, document_id(document)),
    }
