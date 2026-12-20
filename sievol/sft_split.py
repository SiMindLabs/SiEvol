"""Rebuild screened SFT candidates and partition related sessions together."""

from .candidates import resolve_repeated_inputs, screen_candidates
from .dsh_context import analyze_context
from .evidence import document_id, read_evidence
from .feedback import with_feedback


def _sessions(directory, entries):
    for index, item in enumerate(entries):
        if (
            not isinstance(item, dict)
            or set(item) != {"session", "task_group", "feedback", "review"}
            or any(
                not isinstance(v, str) or not v.strip() or v != v.strip()
                for v in item.values()
            )
        ):
            raise ValueError(f"invalid split session at index {index}")
        try:
            with (directory / item["session"]).open(encoding="utf-8") as stream:
                report = analyze_context(
                    stream, report_unavailable=True, split_keys=True
                )
            report = with_feedback(report, read_evidence(directory / item["feedback"]))
            review = read_evidence(directory / item["review"])
        except OSError:
            raise ValueError(f"cannot read files for split session {index}") from None
        except ValueError as exc:
            raise ValueError(f"split session {index}: {exc}") from None
        yield item["task_group"], report, review


def split_from_file(path):
    spec = read_evidence(path)
    if (
        set(spec) != {"schema", "seed", "eval_percent", "sessions"}
        or spec["schema"] != "sievol.sft-split-request"
        or not isinstance(spec["sessions"], list)
        or not spec["sessions"]
    ):
        raise ValueError("invalid SFT split request")
    return build_split(
        _sessions(path.parent, spec["sessions"]), spec["seed"], spec["eval_percent"]
    )


def _components(tasks, inputs):
    """Join task groups transitively on shared histories, even with different tools."""
    parent = {task: task for task in tasks.values()}

    def root(task):
        while parent[task] != task:
            parent[task] = parent[parent[task]]
            task = parent[task]
        return task

    owners = {}
    for (trace, _), (history, _) in inputs.items():
        task = tasks[trace]
        a, b = root(task), root(owners.setdefault(history, task))
        parent[max(a, b)] = min(a, b)
    return {trace: root(task) for trace, task in tasks.items()}


def _eval_groups(groups, seed, percent):
    # Do not manufacture a held-out set by splitting the only independent group.
    if len(groups) < 2:
        return set()
    ranked = sorted(groups, key=lambda group: document_id([seed, group]))
    size = (len(ranked) * percent + 50) // 100
    return set(ranked[: max(1, min(size, len(ranked) - 1))])


def _identity(item):
    return item["trace_id"], item["decision_seq"]


def _check_partition(train, evaluation, tasks, inputs):
    # Recheck the original identifiers independently of the component assignments.
    train_tasks = {tasks[item["trace_id"]] for item in train}
    train_histories = {inputs[_identity(item)][0] for item in train}
    for item in evaluation:
        if (
            tasks[item["trace_id"]] in train_tasks
            or inputs[_identity(item)][0] in train_histories
        ):
            raise ValueError("task or context overlap between train and eval")


def build_split(sessions, seed, eval_percent):
    """Consume sessions one at a time. Only screened references enter grouping."""
    if (
        type(seed) is not int
        or type(eval_percent) is not int
        or not 0 < eval_percent < 100
    ):
        raise ValueError("invalid split seed or eval_percent")
    sources, tasks, inputs, exclusions = {}, {}, {}, {}
    screened = []
    for group, report, review in sessions:
        if not isinstance(group, str) or not group or group != group.strip():
            raise ValueError("invalid task_group")
        trace = report["trace_id"]
        if trace in sources:
            raise ValueError("duplicate trace_id in split request")
        candidates, rejected = screen_candidates(report, review)
        tasks[trace] = document_id(group)
        sources[trace] = {
            "source": report["source"],
            "trace_id": trace,
            "task_group_ref": tasks[trace],
            "feedback_id": report["feedback"]["feedback_id"],
            "review_id": document_id(review),
        }
        exclusions.update({(trace, seq): reasons for seq, reasons in rejected.items()})
        states = {row["seq"]: row["state"] for row in report["transitions"]}
        for item in candidates:
            seq = item["decision_seq"]
            state = states[seq]
            if not state.get("history_key") or not state.get("tools_key"):
                raise ValueError("missing normalized input references")
            inputs[trace, seq] = state["history_key"], state["tools_key"]
            screened.append({"trace_id": trace, **item})

    if not sources:
        raise ValueError("empty split request")
    # Compare before dropping local collisions. A third copy must not resurrect
    # a target that conflicts with two earlier decisions from another session.
    components = _components(tasks, inputs)
    retained = []
    for item, reason in resolve_repeated_inputs(
        sorted(screened, key=_identity), lambda c: inputs[_identity(c)]
    ):
        if reason:
            exclusions[_identity(item)] = [reason]
        else:
            retained.append(item)

    active = {components[item["trace_id"]] for item in retained}
    held_out = _eval_groups(active, seed, eval_percent)
    train, evaluation = [], []
    for item in retained:
        group = components[item["trace_id"]]
        destination = evaluation if group in held_out else train
        destination.append(item)
    _check_partition(train, evaluation, tasks, inputs)
    for trace, source in sources.items():
        source["component_ref"] = components[trace]

    result = {
        "schema": "sievol.tool-selection-split",
        "seed": seed,
        "eval_percent": eval_percent,
        "status": "split" if held_out else "insufficient_groups",
        "training_eligible": False,
        "counts": {
            "sessions": len(sources),
            "decisions": len(retained) + len(exclusions),
            "active_groups": len(active),
            "eval_groups": len(held_out),
            "train": len(train),
            "eval": len(evaluation),
            "excluded": len(exclusions),
        },
        "sources": [sources[trace] for trace in sorted(sources)],
        "train": train,
        "eval": evaluation,
        "excluded": [
            {"trace_id": trace, "decision_seq": seq, "reasons": reasons}
            for (trace, seq), reasons in sorted(exclusions.items())
        ],
    }
    return {**result, "split_id": document_id(result)}
