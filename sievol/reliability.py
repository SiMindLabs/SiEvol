"""Blind, offline comparison of step predictions with held-out annotations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .dsh import DSH
from .evaluation import evaluate
from .evidence import document_id, read_evidence
from .policy import review_dimensions

REFERENCE = "sievol.step-reference"
_VOTES = ("supported", "contradicted")


def _key(item):
    return item["decision_seq"], item["block"], item["aspect"]


def _targets(report, dimensions):
    """Include unscored steps so missing predictions cannot inflate coverage."""
    for row in report["transitions"]:
        if row["quality"]["interrupted"]:
            continue
        yield row["seq"], None, "decision"
        for request in row["action"]["requests"]:
            for aspect in ("tool_selection", "arguments", "recovery"):
                yield row["seq"], request["block"], aspect
        for name in dimensions:
            yield row["seq"], None, "policy." + name


def _packet(report, policy, scope, evaluators):
    dimensions = (
        review_dimensions(report, policy, scope, evaluators)
        if policy is not None
        else ()
    )
    return dict(
        trace_id=report["trace_id"],
        scope_id=document_id(scope) if scope is not None else None,
        labels=[
            dict(decision_seq=seq, block=block, aspect=aspect, verdict=None)
            for seq, block, aspect in _targets(report, dimensions)
        ],
    )


def _predict(report, judge, policy, scope, evaluators):
    result = evaluate(
        report, judge=judge, policy=policy, scope=scope, evaluators=evaluators
    )
    assessment = result.get("policy")
    forecasts = {
        "process": {
            _key(item): {1: "supported", -1: "contradicted", None: None}[item["value"]]
            for item in result["process"]
        }
    }
    if judge is not None:
        forecasts["judge"] = {_key(item): item["verdict"] for item in judge["checks"]}
    if assessment:
        forecasts["policy"] = {
            (step["decision_seq"], None, "policy." + name): dim["verdict"]
            for step in assessment["decisions"]
            for name, dim in step["dimensions"].items()
        }
    return forecasts


def _validate(template, reference):
    if (
        not isinstance(reference, dict)
        or set(reference) != {"schema", "records"}
        or reference["schema"] != REFERENCE
        or not isinstance(reference["records"], list)
    ):
        raise ValueError("expected a sievol.step-reference document")
    remaining = {p["trace_id"]: p for p in template["records"]}
    for record in reference["records"]:
        if (
            not isinstance(record, dict)
            or set(record) != {"trace_id", "scope_id", "labels"}
            or not isinstance(record["trace_id"], str)
            or record["trace_id"] not in remaining
            or not isinstance(record["labels"], list)
        ):
            raise ValueError("invalid, duplicate or unexpected reference trace")
        expected = remaining.pop(record["trace_id"])
        if record["scope_id"] != expected["scope_id"]:
            raise ValueError("reference scope mismatch")
        keys = {_key(item) for item in expected["labels"]}
        for label in record["labels"]:
            if (
                not isinstance(label, dict)
                or set(label) != {"decision_seq", "block", "aspect", "verdict"}
                or type(label["decision_seq"]) is not int
                or (label["block"] is not None and type(label["block"]) is not int)
                or not isinstance(label["aspect"], str)
                or label["verdict"] not in (*_VOTES, "unknown", None)
                or _key(label) not in keys
            ):
                raise ValueError("invalid, duplicate or unexpected reference label")
            keys.remove(_key(label))
        if keys:
            raise ValueError("missing targets, leave unreviewed verdicts null")
    if remaining:
        raise ValueError("missing reference traces")


def _ratio(n, d):
    return n / d if d else None


def _summary(counts):
    # A positive detection flags a violation. Keep abstentions outside the matrix.
    tp, fp, tn, fn = (counts[name] for name in ("tp", "fp", "tn", "fn"))
    decided = tp + fp + tn + fn
    abstained = counts["abstain_supported"] + counts["abstain_contradicted"]
    known = decided + abstained
    return dict(
        targets=sum(counts.values()),
        unreviewed=counts["unreviewed"],
        unknown=counts["unknown"],
        known=known,
        decided=decided,
        abstained=abstained,
        abstain_supported=counts["abstain_supported"],
        abstain_contradicted=counts["abstain_contradicted"],
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        coverage=_ratio(decided, known),
        abstention_rate=_ratio(abstained, known),
        accuracy_when_decided=_ratio(tp + tn, decided),
        false_positive_rate_when_decided=_ratio(fp, fp + tn),
        false_negative_rate_when_decided=_ratio(fn, fn + tp),
        detection_recall=_ratio(tp, tp + fn + counts["abstain_contradicted"]),
    )


def _bucket(expected, predicted):
    if expected is None:
        return "unreviewed"
    if expected == "unknown":
        return "unknown"
    if predicted not in _VOTES:
        return "abstain_" + expected
    if expected == "contradicted":
        return "tp" if predicted == expected else "fn"
    return "tn" if predicted == expected else "fp"


def _compare(reference, predictions):
    counts = defaultdict(lambda: defaultdict(Counter))
    review = []
    for packet in reference["records"]:
        trace = packet["trace_id"]
        for name, forecast in predictions[trace].items():
            for item in packet["labels"]:
                aspect = item["aspect"]
                if aspect.startswith("policy.") != (name == "policy"):
                    continue
                predicted = forecast.get(_key(item))
                bucket = _bucket(item["verdict"], predicted)
                counts[name][aspect][bucket] += 1
                if bucket in ("fp", "fn", "abstain_contradicted", "abstain_supported"):
                    review.append(
                        dict(
                            trace_id=trace,
                            source=name,
                            category=bucket,
                            **item,
                            predicted=predicted,
                        )
                    )
    return dict(
        schema="sievol.reliability",
        reference_id=document_id(reference),
        sessions=len(reference["records"]),
        training_eligible=False,
        sources={
            name: dict(
                overall=_summary(sum(aspects.values(), Counter())),
                by_aspect={key: _summary(c) for key, c in sorted(aspects.items())},
            )
            for name, aspects in counts.items()
        },
        review=review,
    )


def _index(document, kind, group_fields):
    """Bind one input per trace. Never pool different models or task domains."""
    if document is None:
        return None
    if not isinstance(document, dict):
        raise ValueError(f"invalid {kind} input")
    records = [document]
    if document.get("schema") == f"sievol.{kind}-set":
        records = document.get("records")
        if (
            set(document) != {"schema", "records"}
            or not isinstance(records, list)
            or not records
        ):
            raise ValueError(f"invalid {kind} set")
    index = {}
    for record in records:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("trace_id"), str)
            or record["trace_id"] in index
            or record.get("schema") != f"sievol.{kind}"
        ):
            raise ValueError(f"invalid or duplicate {kind} record")
        if any(record.get(k) != records[0].get(k) for k in group_fields):
            raise ValueError(f"inconsistent {kind} group")
        index[record["trace_id"]] = record
    return index


def _take(index, trace):
    if index is None:
        return None
    if trace not in index:
        raise ValueError("missing input for trace")
    return index.pop(trace)


def run(
    session,
    *,
    reference=None,
    judge=None,
    policy=None,
    scope=None,
    evaluators=(),
    adapter=DSH,
):
    """Build a blank template or score held-out labels after replay without feedback."""
    evaluators = tuple(evaluators)
    if (policy is None) != (scope is None) or (evaluators and policy is None):
        raise ValueError("policy and scope are required together")
    scopes = _index(scope, "scope", ("domain", "task"))
    judges = _index(judge, "judge", ("model",))
    if reference is None and judge is not None:
        raise ValueError("judge input is only used with a reference")
    paths = sorted(session.glob("*.jsonl")) if session.is_dir() else [session]
    packets = {}
    predictions = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            report = adapter.analyze_for_policy(
                stream, policy if reference is not None else None
            )
        trace = report["trace_id"]
        if trace in packets:
            raise ValueError("duplicate trace in evaluation set")
        context = _take(scopes, trace)
        packets[trace] = _packet(report, policy, context, evaluators)
        if reference is not None:
            predictions[trace] = _predict(
                report, _take(judges, trace), policy, context, evaluators
            )
    if scopes or judges:
        raise ValueError("extra input for unknown trace")
    if not any(p["labels"] for p in packets.values()):
        raise ValueError("no step targets")
    template = dict(schema=REFERENCE, records=[packets[t] for t in sorted(packets)])
    if reference is None:
        return template
    _validate(template, reference)
    result = _compare(reference, predictions)
    result.update(
        judge_id=document_id(judge) if judge is not None else None,
        policy_id=document_id(policy) if policy is not None else None,
        scope_id=document_id(scope) if scope is not None else None,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="DSH JSONL or directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--template", action="store_true", help="emit blind label coordinates"
    )
    mode.add_argument("--reference", type=Path, help="held-out step labels")
    parser.add_argument("--judge", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--scope", type=Path)
    args = parser.parse_args()
    try:
        inputs = {
            name: read_evidence(path)
            for name in ("reference", "judge", "policy", "scope")
            if (path := getattr(args, name)) is not None
        }
        print(json.dumps(run(args.session, **inputs), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
