"""Scoped decision assessments. Policy documents select trusted checks, never code."""

import re
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Literal

from .alignment import compare_actions, valid_rubric
from .evidence import document_id
from .trajectory import Transition


@dataclass(frozen=True)
class Context:
    domain: str
    task: str
    stage: str
    objective_seq: int | None = None
    prior_result_seq: int | None = None


@dataclass(frozen=True)
class Finding:
    verdict: Literal["supported", "contradicted", "unknown"]
    basis: Literal["fact", "inference", "review"]
    blocks: tuple[int, ...] = ()


@dataclass(frozen=True)
class Evaluator:
    name: str
    check: Callable[[Transition, Context, dict], Finding]
    validate: Callable[[dict], bool]


def _names(params):
    values = params.get("names")
    return (
        set(params) == {"names"}
        and isinstance(values, list)
        and bool(values)
        and all(isinstance(v, str) and v and v.strip() == v for v in values)
        and len(values) == len(set(values))
    )


def _allowed(row, context, params):
    requests = row["action"]["requests"]
    denied = tuple(a["block"] for a in requests if a["name"] not in params["names"])
    return Finding(
        "contradicted" if denied else "supported",
        "fact",
        denied or tuple(a["block"] for a in requests),
    )


def _limit(row, context, params):
    blocks = tuple(a["block"] for a in row["action"]["requests"])
    return Finding(
        "supported" if len(blocks) <= params["limit"] else "contradicted",
        "fact",
        blocks,
    )


def _intent(row, context, params):
    # Absence of a semantic hint cannot establish the absence of an effect.
    requests = row["action"]["requests"]
    hits = tuple(
        a["block"]
        for a in requests
        if set(a["semantics"]["action_types"]).intersection(params["names"])
    )
    return Finding("supported" if hits else "unknown", "inference", hits)


@dataclass(frozen=True, kw_only=True)
class _AlignmentFinding(Finding):
    alignment: dict


def _alignment(row, context, params):
    verdict, details = compare_actions(
        row["state"],
        row["action"],
        row["seq"],
        context.objective_seq,
        context.prior_result_seq,
        params,
    )
    return _AlignmentFinding(
        verdict,
        "inference",
        tuple(dict.fromkeys(p["block"] for p in details["parts"])),
        alignment=details,
    )


BUILTINS = (
    Evaluator("objective_alignment", _alignment, valid_rubric),
    Evaluator("allowed_tools", _allowed, _names),
    Evaluator(
        "max_requests",
        _limit,
        lambda p: set(p) == {"limit"} and type(p["limit"]) is int and p["limit"] >= 0,
    ),
    Evaluator("action_hint", _intent, _names),
)


def _name(value):
    return (
        isinstance(value, str)
        and re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", value) is not None
    )


def _valid_anchors(item):
    before = item["decision_seq"]
    for key in ("prior_result_seq", "objective_seq"):
        if key in item:
            if type(item[key]) is not int or not 0 <= item[key] < before:
                return False
            before = item[key]
    return "prior_result_seq" not in item or "objective_seq" in item


def _contexts(report, scope):
    if (
        not isinstance(scope, dict)
        or set(scope) != {"schema", "trace_id", "domain", "task", "stages"}
        or scope["schema"] != "sievol.scope"
        or scope["trace_id"] != report["trace_id"]
        or not _name(scope["domain"])
        or not _name(scope["task"])
        or not isinstance(scope["stages"], list)
    ):
        raise ValueError("invalid scope or trace_id mismatch")
    contexts = {}
    for item in scope["stages"]:
        if (
            not isinstance(item, dict)
            or set(item) - {"objective_seq", "prior_result_seq"}
            != {"decision_seq", "stage"}
            or type(item["decision_seq"]) is not int
            or not _valid_anchors(item)
            or item["decision_seq"] in contexts
            or not _name(item["stage"])
        ):
            raise ValueError("invalid or duplicate stage assignment")
        contexts[item["decision_seq"]] = Context(
            scope["domain"],
            scope["task"],
            item["stage"],
            item.get("objective_seq"),
            item.get("prior_result_seq"),
        )
    if set(contexts) != {r["seq"] for r in report["transitions"]}:
        raise ValueError("scope must cover exactly the trace decisions")
    return contexts


def _rules(policy, evaluators):
    registry = {}
    for provider in (*BUILTINS, *evaluators):
        if (
            not isinstance(provider, Evaluator)
            or not _name(provider.name)
            or provider.name in registry
            or not callable(provider.check)
            or not callable(provider.validate)
        ):
            raise ValueError("invalid or duplicate evaluator")
        registry[provider.name] = provider
    if (
        not isinstance(policy, dict)
        or set(policy) != {"schema", "rules"}
        or policy["schema"] != "sievol.policy"
        or not isinstance(policy["rules"], list)
        or not policy["rules"]
    ):
        raise ValueError("invalid policy")
    seen = set()
    for i, rule in enumerate(policy["rules"]):
        if (
            not isinstance(rule, dict)
            or set(rule)
            != {
                "id",
                "domain",
                "task",
                "stage",
                "dimension",
                "mode",
                "evaluator",
                "params",
            }
            or not all(_name(rule[k]) for k in ("id", "dimension", "evaluator"))
            or rule["id"] in seen
            or rule["evaluator"] not in registry
            or not all(
                rule[k] == "*" or _name(rule[k]) for k in ("domain", "task", "stage")
            )
            or rule["mode"] not in ("required", "advisory")
            or (
                rule["evaluator"] == "objective_alignment"
                and rule["mode"] != "advisory"
            )
            or not isinstance(rule["params"], dict)
            or registry[rule["evaluator"]].validate(deepcopy(rule["params"]))
            is not True
        ):
            raise ValueError(f"invalid policy rule at index {i}")
        seen.add(rule["id"])
        yield rule, registry[rule["evaluator"]]


def review_dimensions(report, policy, scope, evaluators=()):
    """List the rubric independently of stage matches and evaluator predictions."""
    _contexts(report, scope)
    return sorted(
        {
            rule["dimension"]
            for rule, _ in _rules(policy, evaluators)
            if all(rule[k] in ("*", scope[k]) for k in ("domain", "task"))
        }
    )


def _decision(row, ctx, rules):
    evidence = defaultdict(list)
    has_required = False
    blocked = []
    pending = []
    blocks = {a["block"] for a in row["action"]["requests"]}
    for rule, provider in rules:
        if any(
            rule[k] not in ("*", getattr(ctx, k)) for k in ("domain", "task", "stage")
        ):
            continue
        if row["quality"]["interrupted"]:
            result = Finding("unknown", "fact")
        else:
            result = provider.check(deepcopy(row), ctx, deepcopy(rule["params"]))
        if (
            not isinstance(result, Finding)
            or result.verdict not in ("supported", "contradicted", "unknown")
            or result.basis not in ("fact", "inference", "review")
            or not isinstance(result.blocks, tuple)
            or any(type(b) is not int or b not in blocks for b in result.blocks)
            or len(set(result.blocks)) != len(result.blocks)
        ):
            raise ValueError("invalid evaluator finding")
        evidence[rule["dimension"]].append(
            dict(
                rule_id=rule["id"],
                evaluator=provider.name,
                mode=rule["mode"],
                verdict=result.verdict,
                basis=result.basis,
                blocks=list(result.blocks),
                **(
                    {"alignment": result.alignment}
                    if isinstance(result, _AlignmentFinding)
                    else {}
                ),
            )
        )
        if rule["mode"] == "required":
            has_required = True
            if result.verdict == "unknown" or result.basis == "inference":
                pending.append(rule["id"])
            elif result.verdict == "contradicted":
                blocked.append(rule["id"])
    dimensions = {}
    for name, items in evidence.items():
        known = {v["verdict"] for v in items if v["verdict"] != "unknown"}
        verdict = "conflict" if len(known) > 1 else next(iter(known), "unknown")
        bases = {v["basis"] for v in items if v["verdict"] == verdict}
        confidence = (
            "withheld"
            if verdict in ("unknown", "conflict")
            else "reviewed"
            if "review" in bases
            else "rule_based"
            if "fact" in bases
            else "inferred"
        )
        dimensions[name] = dict(verdict=verdict, confidence=confidence, evidence=items)
        if verdict == "conflict":
            pending.extend(v["rule_id"] for v in items if v["rule_id"] not in pending)
    gate = "veto" if blocked else "review" if pending or not has_required else "clear"
    return dict(
        decision_seq=row["seq"],
        stage=ctx.stage,
        gate=gate,
        blocked_by=blocked,
        pending=pending,
        dimensions=dimensions,
    )


def assess(report, policy, scope, evaluators=()):
    contexts = _contexts(report, scope)
    rules = list(_rules(policy, evaluators))
    rows = [
        _decision(row, contexts[row["seq"]], rules) for row in report["transitions"]
    ]
    gates = {row["gate"] for row in rows}
    gate = (
        "veto"
        if "veto" in gates
        else "review"
        if "review" in gates or not rows
        else "clear"
    )
    return dict(
        policy_id=document_id(policy),
        scope_id=document_id(scope),
        domain=scope["domain"],
        task=scope["task"],
        gate=gate,
        decisions=rows,
    )


def apply_gate(proposal, gate):
    """Only filter proposed rewards. Never erase the underlying observations or votes."""
    if gate != "clear" and proposal["value"] is not None:
        proposal.update(value=None, reason="policy_" + gate, confidence="withheld")
