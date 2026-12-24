"""Read one ordered JSONL stream of DSH SessionEvent objects."""

import json
import os
import subprocess
from collections import Counter
from itertools import chain
from pathlib import Path

from .adapter import TraceAdapter
from .decision import Decision, Request, StateRef
from .dsh_tools import classify, failure_signal, match_key, output_resources, readback
from .evidence import digest, document_id, reject_constant
from .paths import HistoryBoundary
from .shell import requests_pytest
from .shell_result import shell_result
from .trace import ToolAction, ToolObservation, project
from .trajectory import TurnEnd


_TURN_END = {
    "completed": "completed",
    "blocked": "error",
    "error": "error",
    "aborted": "truncated",
    "interrupted": "truncated",
    "forked": "truncated",
    "max-tokens": "truncated",
}


class DshRuntimeUnavailable(ValueError):
    """A missing dependency prevents local decoding or replay."""


class DshConversionError(ValueError):
    """An older export cannot be converted with the original coordinates."""


def field(obj, key, kind):
    value = obj.get(key)
    if type(value) is not kind or (kind is str and not value.strip()):
        raise ValueError(f"invalid {key}")
    if kind is int and value < 0:
        raise ValueError(f"negative {key}")
    return value


def parse_arguments(data):
    args = data.get("arguments")
    if not isinstance(args, str):
        raise ValueError("expected raw argument string")
    try:
        parsed = json.loads(args, parse_constant=reject_constant)
    except ValueError:
        return False, None
    return True, parsed if isinstance(parsed, dict) else None


def parse_decision(seq, data, boundaries):
    turn, step = field(data, "turn", int), field(data, "step", int)
    message = field(data, "message", dict)
    content = field(message, "content", list)
    source = message.get("source")
    model_ref = None
    if (
        isinstance(source, dict)
        and source.get("kind") == "model"
        and all(
            isinstance(source.get(k), str) and source[k].strip()
            for k in ("provider", "model")
        )
    ):
        model_ref = document_id([source["provider"], source["model"]])
    requests = []
    for index, block in enumerate(content):
        if not isinstance(block, dict):
            raise ValueError("invalid assistant block")
        if field(block, "type", str) == "tool-call":
            name = field(block, "name", str)
            valid, args = parse_arguments(block)
            requests.append(
                Request(
                    index,
                    field(block, "id", str),
                    name,
                    valid,
                    classify(name, args),
                    match_key(name, args),
                    input_key=digest(block["arguments"]) if args is not None else None,
                )
            )
    interrupted = data.get("interrupted", False)
    if type(interrupted) is not bool:
        raise ValueError("invalid interrupted flag")
    return Decision(
        seq,
        turn,
        step,
        StateRef(boundaries.get((turn, step))),
        tuple(requests),
        interrupted,
        model_ref,
    )


def parse_tool(seq, kind, data, pending):
    turn = field(data, "turn", int)
    step = field(data, "step", int)
    if kind == "tool/call":
        name = field(data, "name", str)
        valid, args = parse_arguments(data)
        action = ToolAction(
            seq,
            turn,
            step,
            field(data, "callId", str),
            name,
            valid,
            match_key(name, args),
            name == "bash"
            and args is not None
            and requests_pytest(args.get("command")),
            input_key=digest(data["arguments"]) if args is not None else None,
        )
        pending[turn, step, action.call_id] = action
        return action

    message = field(data, "message", dict)
    error = message.get("isError", False)
    if type(error) is not bool or ("error" in data and not error):
        raise ValueError("inconsistent tool error flag")
    call_id = field(message, "toolCallId", str)
    if "source" in message and field(message, "source", dict).get("callId") != call_id:
        raise ValueError("conflicting tool call IDs")
    status = "tool_error" if error else "no_error_reported"
    if "error" in data:
        code = field(field(data, "error", dict), "code", str)
        status = {
            "TOOL_NOT_STARTED": "not_started",
            "TOOL_OUTCOME_UNKNOWN": "outcome_unknown",
        }.get(code, status)
    start = pending.pop((turn, step, call_id), None)
    observed = (
        readback(data.get("meta"))
        if not error and start and start.name == "read"
        else None
    )
    return ToolObservation(
        seq,
        turn,
        step,
        call_id,
        status,
        observed,
        failure_signal(data) if status == "tool_error" else None,
        output_resources(start, data, observed) if not error else (),
        shell_result(message.get("content"), test_requested=start.test_requested)
        if start
        and start.name == "bash"
        and status in ("tool_error", "no_error_reported")
        else None,
    )


def read_events(lines, counts, *, include_decisions=False):
    boundaries = {}
    last_step = {}
    closed = set()
    previous = -1
    current_results = {}
    pending = {}
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line, parse_constant=reject_constant)
            if not isinstance(obj, dict):
                raise ValueError("expected event object")
            seq = field(obj, "seq", int)
            if seq <= previous:
                raise ValueError("seq must increase within one session")
            kind = field(obj, "type", str)
            contiguous = seq == previous + 1
            if include_decisions and (
                seq != previous + 1
                or kind
                in (
                    "user/message",
                    "working-directory/change",
                    "session/end-seed",
                    "turn/start",
                    "turn/end",
                    "request/header",
                    "compaction/start",
                )
                or isinstance(obj.get("surfaceOp"), dict)
            ):
                yield HistoryBoundary(seq)
            previous = seq
            counts["events"] += 1
            if kind in ("tool/call", "tool/result"):
                event = parse_tool(seq, kind, field(obj, "data", dict), pending)
                if kind == "tool/result":
                    # A surface rewrite changes model-visible text only.
                    op = obj.get("surfaceOp", "append")
                    identity = (event.turn, event.step, event.call_id, event.status)
                    if isinstance(op, dict) and op.get("op") == "replace":
                        start = field(op, "startSeq", int)
                        if (
                            start != field(op, "endSeq", int)
                            or current_results.get(start) != identity
                        ):
                            raise ValueError("invalid result replacement")
                        del current_results[start]
                        current_results[seq] = identity
                        counts["result_rewrites"] += 1
                        continue
                    if op != "append":
                        raise ValueError("invalid result surfaceOp")
                    current_results[seq] = identity
                yield event
            else:
                counts["other_events"] += 1
                if not include_decisions:
                    continue
                if kind == "step/start":
                    data = field(obj, "data", dict)
                    key = field(data, "turn", int), field(data, "step", int)
                    if key in boundaries:
                        raise ValueError("duplicate step boundary")
                    boundaries[key] = seq
                    last_step[key[0]] = key[1]
                elif kind == "turn/end":
                    data = field(obj, "data", dict)
                    turn = field(data, "turn", int)
                    if turn in closed:
                        raise ValueError("duplicate turn end")
                    closed.add(turn)
                    reason = field(field(data, "reason", dict), "kind", str)
                    yield TurnEnd(
                        seq,
                        turn,
                        last_step.get(turn),
                        _TURN_END.get(reason, "unknown"),
                        reason if reason in _TURN_END else "unknown",
                        contiguous,
                    )
                elif kind == "assistant/message":
                    if obj.get("surfaceOp", "append") != "append":
                        raise ValueError("unsupported assistant surface operation")
                    decision = parse_decision(seq, field(obj, "data", dict), boundaries)
                    if decision.turn in closed:
                        raise ValueError("decision after turn end")
                    yield decision
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from None
    if previous < 0:
        raise ValueError("empty session")


def _session_events(lines):
    """Use the released V3 decoder only for explicitly framed historical logs."""
    stream = iter(lines)
    for line in stream:
        if not line.strip():
            yield line
            continue
        try:
            first = json.loads(line)
        except ValueError:
            first = None  # Normal event reader provides line-numbered diagnostics.
        if not isinstance(first, dict) or first.get("type") != "session":
            yield line
            yield from stream
            return
        if first.get("version") != 3:
            raise ValueError("unsupported DSH session header version")
        source = "".join(s.rstrip("\r\n") + "\n" for s in chain([line], stream))
        converter = Path(__file__).resolve().parents[1] / "tools/dsh-v3.mjs"
        try:
            result = subprocess.run(
                ["node", str(converter)],
                input=source.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            raise DshRuntimeUnavailable("DSH V3 conversion requires Node.js") from None
        if result.returncode == 2:
            raise DshRuntimeUnavailable(
                "install the optional DSH V3 migration package (README.md)"
            )
        if result.returncode or not result.stdout.endswith(b"\n"):
            raise DshConversionError(
                "DSH V3 conversion failed or event coordinates changed"
            )
        yield from result.stdout.decode("utf-8").removesuffix("\n").split("\n")
        return


def analyze(lines):
    counts = Counter(events=0, other_events=0)
    rows, unstarted = project(read_events(_session_events(lines), counts))
    counts["not_started"] = len(unstarted)
    counts["calls"] = len(rows)
    counts.update(row["observation"]["status"] for row in rows)
    counts["invalid_arguments"] = sum(
        not row["action"]["arguments_valid_json"] for row in rows
    )
    return {
        "schema": "sievol.tool-trace",
        "source": "dsh",
        "task_outcome": "unknown",
        "counts": dict(counts),
        "calls": rows,
        "unstarted_requests": unstarted,
    }


def decode_events(lines):
    return read_events(lines, Counter(), include_decisions=True)


REPLAY = Path(__file__).resolve().parents[1] / "tools/dsh-context.mjs"


def _replay(source, *, split_keys, verify_source):
    command = [os.environ.get("SIEVOL_NODE", "node"), str(REPLAY)]
    if verify_source:
        command.append("--verify-source")
    if split_keys:
        command.append("--split-keys")
    try:
        replay = subprocess.run(
            command,
            input=source.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        raise DshRuntimeUnavailable("context replay requires Node.js") from None
    if replay.returncode == 2:
        raise DshRuntimeUnavailable(
            "install the optional DSH packages under local/dsh (README.md)"
        )
    if replay.returncode:
        if replay.returncode == 1:
            # Allow the candidate audit to list exclusions, never partial snapshots.
            return None
        raise ValueError(
            "DSH replay failed: use a complete, contiguous SessionEvent log "
            "without unsupported message projections"
        )
    return json.loads(replay.stdout)


DSH = TraceAdapter("dsh", decode_events, prepare=_session_events, replay=_replay)
analyze_decisions = DSH.analyze_decisions
