"""Group related traces before comparing complete ordered tool-call targets."""

from collections import defaultdict
import re

from .candidates import resolve_repeated_inputs
from .evidence import document_id
from .sft_split import _components, _eval_groups


def _digest(value):
    return isinstance(value, str) and re.fullmatch("sha256:[0-9a-f]{64}", value)


def _locked(split):
    if split is None:
        return {}
    body = {k: v for k, v in split.items() if k != "split_id"}
    if (
        set(body) != {"schema", "sources"}
        or body["schema"] != "sievol.next-tool-call-split"
        or document_id(body) != split.get("split_id")
        or not isinstance(body["sources"], dict)
    ):
        raise ValueError("invalid frozen split")
    for trace, row in body["sources"].items():
        if (
            not _digest(trace)
            or not isinstance(row, dict)
            or set(row) != {"task", "histories", "side"}
            or not _digest(row["task"])
            or row["side"] not in ("train", "eval")
            or not isinstance(row["histories"], list)
            or not all(_digest(k) for k in row["histories"])
        ):
            raise ValueError("invalid frozen source")
    if {r["side"] for r in body["sources"].values()} != {"train", "eval"}:
        raise ValueError("incomplete frozen split")
    return body["sources"]


def _groups(sources):
    tasks = {t: r["task"] for t, r in sources.items()}
    inputs = {
        (t, i): (key, None)
        for t, r in sources.items()
        for i, key in enumerate(r["histories"])
    }
    return _components(tasks, inputs)


def _check_disjoint(sources):
    owners = {}
    for row in sources.values():
        for key in (row["task"], *row["histories"]):
            if owners.setdefault(key, row["side"]) != row["side"]:
                raise ValueError("train/eval task or history overlap")


def partition(sources, samples, seed, percent, frozen=None):
    """Return a reusable lock, stable retained coordinates, and exclusion reasons."""
    old = _locked(frozen)
    _check_disjoint(old)
    current = {
        t: dict(task=r["task"], histories=set(r["histories"]))
        for t, r in sources.items()
    }
    for (trace, _), sample in samples.items():
        # Also connect neutral histories after remapping call IDs and stripping metadata.
        current[trace]["histories"].add(document_id(sample["prompt"]))
    for trace, row in current.items():
        if trace in old:
            if old[trace]["task"] != row["task"]:
                raise ValueError("frozen trace changed task group")
            row["histories"].update(old[trace]["histories"])
        row["histories"] = sorted(row["histories"])
    groups = _groups({**old, **current})
    locked_eval = {groups[t] for t, r in old.items() if r["side"] == "eval"}
    quarantined = {t for t in current if t not in old and groups[t] in locked_eval}
    rejected = {}
    candidates = []
    for key, sample in sorted(samples.items()):
        if key[0] in quarantined:
            rejected[key] = "frozen_eval_overlap"
            continue
        candidates.append(
            dict(
                key=key,
                input=document_id([sample["prompt"], sample["tools"]]),
                target=document_id(sample["completion"]),
            )
        )
    retained = []
    for item, reason in resolve_repeated_inputs(candidates, lambda r: r["input"]):
        if reason:
            rejected[item["key"]] = reason
        else:
            retained.append(item["key"])

    active = {groups[t] for t, _ in retained}
    evaluation = _eval_groups(active, seed, percent) if not old else locked_eval
    locked = dict(old)
    for trace, row in current.items():
        if trace in quarantined:
            continue
        side = (
            old[trace]["side"]
            if trace in old
            else ("eval" if groups[trace] in evaluation else "train")
        )
        locked[trace] = dict(row, side=side)
    _check_disjoint(locked)
    by_side = defaultdict(list)
    for key in sorted(retained):
        by_side[locked[key[0]]["side"]].append(key)
    split = dict(schema="sievol.next-tool-call-split", sources=locked)
    split["split_id"] = document_id(split)
    return split, {side: by_side[side] for side in ("train", "eval")}, rejected
