"""Inspect requests and resolve approved DSH views from the same local replay."""

import io

from .checks import check_declared_tools
from .dsh_context import analyze_context
from .tool_arguments import check_arguments, strict_json
from .trajectory import paired_requests


def _strict_lines(lines):
    # Check original fields before any V3 conversion or JS object projection.
    for line in lines:
        if line.strip():
            strict_json(line)
        yield line


def _inspect(row, events):
    issues = check_declared_tools(row)
    tools = None if issues else events[row["state"]["header_seq"]]["header"]["tools"]
    content = events[row["seq"]]["message"]["content"]
    if len(content) != len(row["action"]["requests"]):
        issues.append("mixed_target")
    if not row["metadata"]["model_ref"]:
        issues.append("model_source_unknown")
    blocks = {}
    for i, (req, obs) in enumerate(paired_requests(row)):
        block = req["block"]
        start = events.get(obs["start_seq"])
        index = None
        params = None
        if tools is not None:
            index = row["evidence"]["declared_tool_indices"][i]
            declaration = tools[index]
            if declaration["name"] != req["name"]:
                raise ValueError("tool declaration mismatch")
            params = declaration["parameters"]
        reasons = check_arguments(
            content[block]["arguments"], start["arguments"] if start else None, params
        )
        blocks[block] = dict(tool_index=index, reasons=reasons)
    return dict(reasons=issues, blocks=blocks)


def inspect_tool_calls(lines, *, replay_input=None, split_keys=False):
    """Read once. Use the same interpreted event stream for replay and argument checks."""
    source = replay_input if replay_input is not None else io.StringIO()
    trace = analyze_context(
        _strict_lines(lines),
        report_unavailable=True,
        replay_input=source,
        verify_source=True,
        split_keys=split_keys,
    )
    source.seek(0)
    events = {}
    for line in source:
        if line.strip():
            event = strict_json(line)
            if event["type"] in (
                "request/header",
                "assistant/message",
                "tool/call",
            ):
                events[event["seq"]] = event["data"]
    checks = {
        row["seq"]: _inspect(row, events)
        for row in trace["transitions"]
        if row["action"]["requests"]
    }
    return trace, checks


def read_steps(source, approved):
    """Resolve screened coordinates in the exact stream verified by DSH."""
    approved = list(approved)
    needed = set()
    for row in approved:
        ref = row["input_ref"]
        needed.update(ref["message_seqs"])
        needed.update((ref["header_seq"], row["decision_seq"]))
    if not needed:
        return

    source.seek(0)
    events = {}
    for line in source:
        if line.strip():
            event = strict_json(line)
            if event["seq"] in needed:
                events[event["seq"]] = event
    if events.keys() != needed:
        raise ValueError("missing screened event")

    for row in approved:
        ref = row["input_ref"]
        seq = row["decision_seq"]
        history = []
        for pos in ref["message_seqs"]:
            event = events[pos]
            message = (
                event["data"]
                if event["type"] == "user/message"
                else event["data"]["message"]
            )
            role = (
                "tool"
                if event["type"] == "tool/result"
                else event["type"].split("/")[0]
            )
            if pos >= seq or message.get("role") != role:
                raise ValueError("invalid history role or boundary")
            history.append(
                {
                    key: message[key]
                    for key in ("role", "content", "toolCallId", "isError")
                    if key in message
                }
            )

        header = events[ref["header_seq"]]
        target = events[seq]["data"]["message"]
        if (
            seq != ref["before_seq"]
            or header["type"] != "request/header"
            or header["seq"] >= seq
            or events[seq]["type"] != "assistant/message"
            or target.get("role") != "assistant"
        ):
            raise ValueError("invalid tool or target boundary")
        tools = header["data"]["header"]["tools"]
        calls = target["content"]
        if [b["block"] for b in row["blocks"]] != list(range(len(calls))) or any(
            call["type"] != "tool-call"
            or call["name"] != tools[b["tool_index"]]["name"]
            for b, call in zip(row["blocks"], calls, strict=True)
        ):
            raise ValueError("screened tool requests changed")
        yield seq, history, tools, calls
