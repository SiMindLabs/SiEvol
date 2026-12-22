"""Queue only next-tool-call decisions that human review alone can unblock."""

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path

from .evidence import document_id, read_evidence
from .next_tool_call import screen
from .sft_dataset import read_request, read_sessions

ASPECTS = ("tool_selection", "arguments")
ACCESS = {"permission": ("allowed", "denied"), "sensitivity": ("cleared", "sensitive")}
REVIEWABLE = {k + "_unknown" for k in ACCESS} | {
    aspect + "_" + reason
    for aspect in ASPECTS
    for reason in ("rule_only", "unreviewed", "unknown")
}


def inspect(path):
    config, frozen = read_request(path)
    counts = Counter(ready=0, excluded=0, blocked=0, review=0)
    reasons = Counter()
    items, sessions, bindings = [], [], {}
    for i, session, evidence in read_sessions(path, config):
        with session.open(encoding="utf-8") as stream:
            report = screen(stream, **evidence)
        trace = report["trace_id"]
        if trace in bindings:
            raise ValueError("duplicate trace_id in review request")
        bindings[trace] = [i, report["evidence_ids"]]
        sessions.append((session, trace, evidence))
        for row in report["records"]:
            status = row["status"]
            if status != "withheld":
                counts[status] += 1
                continue
            missing = set(row["reasons"]) - REVIEWABLE
            if missing:
                counts["blocked"] += 1
                reasons.update(missing)
                continue
            counts["review"] += 1
            slots = {k: "unknown" for k in ACCESS if k + "_unknown" in row["reasons"]}
            blocks = []
            for block in row["blocks"]:
                fields = {
                    k: "unknown" for k in ASPECTS if not block["support_indices"][k]
                }
                if fields:
                    blocks.append(
                        dict(
                            block=block["block"],
                            tool_index=block["tool_index"],
                            answers=fields,
                        )
                    )
            items.append(
                dict(
                    session=i,
                    trace_id=trace,
                    decision_seq=row["decision_seq"],
                    access=slots,
                    blocks=blocks,
                )
            )
    return dict(
        schema="sievol.sft-review",
        binding=document_id([config, frozen, bindings]),
        counts=dict(counts),
        blocked_reasons=dict(sorted(reasons.items())),
        items=items,
    ), (config, frozen, sessions)


def _answers(expected, filled):
    # Coordinates, evidence binding, missing-field sets and order are immutable.
    if not isinstance(filled.get("items"), list) or len(filled["items"]) != len(
        expected["items"]
    ):
        raise ValueError("invalid review items")
    blank = deepcopy(filled)
    for item in blank["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("blocks"), list):
            raise ValueError("invalid review item")
        for slot in [
            item.get("access"),
            *(
                b.get("answers") if isinstance(b, dict) else None
                for b in item["blocks"]
            ),
        ]:
            if not isinstance(slot, dict):
                raise ValueError("invalid answer fields")
            for k, v in slot.items():
                if v not in ("unknown", *ACCESS.get(k, ("supported", "contradicted"))):
                    raise ValueError("invalid review answer")
                slot[k] = "unknown"
    # Preserve JSON number types (false must not match 0).
    if document_id(blank) != document_id(expected):
        raise ValueError("review coordinates or input evidence changed")
    return filled["items"]


def merge_review(evidence, item):
    trace, seq = item["trace_id"], item["decision_seq"]
    access = {k: v for k, v in item["access"].items() if v != "unknown"}
    if access:
        doc = evidence.setdefault(
            "review", dict(schema="sievol.candidate-review", trace_id=trace, reviews=[])
        )
        entry = next((r for r in doc["reviews"] if r["decision_seq"] == seq), None)
        if entry is None:
            entry = dict(decision_seq=seq, permission="unknown", sensitivity="unknown")
            doc["reviews"].append(entry)
        entry.update(access)
    for block in item["blocks"]:
        for aspect, verdict in block["answers"].items():
            if verdict == "unknown":
                continue
            doc = evidence.setdefault(
                "feedback",
                dict(
                    schema="sievol.feedback",
                    trace_id=trace,
                    task_checks=[],
                    decision_checks=[],
                ),
            )
            doc["decision_checks"].append(
                dict(
                    decision_seq=seq,
                    block=block["block"],
                    aspect=aspect,
                    source="human_review",
                    verdict=verdict,
                )
            )


def _write(path, doc):
    with path.open("x", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")


def apply_review(path, filled, out):
    expected, (config, frozen, sessions) = inspect(path)
    for item in _answers(expected, filled):
        merge_review(sessions[item["session"]][2], item)
    totals = Counter()
    files = {}
    for i, (session, trace, evidence) in enumerate(sessions):
        with session.open(encoding="utf-8") as stream:
            report = screen(stream, **evidence)
        if report["trace_id"] != trace:
            raise ValueError("session changed during review")
        totals.update(report["counts"])
        entry = config["sessions"][i]
        entry["session"] = os.path.relpath(session.resolve(), out.resolve())
        for key, doc in evidence.items():
            entry[key] = f"{i}-{key}.json"
            files[entry[key]] = doc
    if frozen is not None:
        config["frozen_split"] = "frozen.json"
        files["frozen.json"] = frozen
    out.mkdir(mode=0o700)
    for name, doc in files.items():
        _write(out / name, doc)
    _write(out / "request.json", config)
    return dict(counts=dict(totals), training_eligible=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("request", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--template", type=Path)
    mode.add_argument("--apply", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if bool(args.apply) != bool(args.out):
        parser.error("--apply and --out are required together")
    try:
        if args.apply:
            result = apply_review(args.request, read_evidence(args.apply), args.out)
        else:
            result, _ = inspect(args.request)
            if args.template:
                _write(args.template, result)
            result.pop("items")
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
