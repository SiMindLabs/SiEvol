"""Offline Codex rollout reader. Only response items represent model actions."""

import json
import re

from .adapter import TraceAdapter
from .decision import Decision, Request, StateRef
from .evidence import _unique_fields, digest, reject_constant
from .resources import GoalSnapshot
from .paths import HistoryBoundary
from .semantics import Intent, UNMAPPED_TOOL
from .shell import bash_intent, bash_match
from .shell_result import ShellResult
from .trace import ToolObservation
from .trajectory import TurnEnd

_CALLS = {"function_call", "custom_tool_call"}
_OUTPUTS = {kind + "_output": kind for kind in _CALLS}
_ENDS = {"task_complete": "completed", "turn_aborted": "truncated"}
_TOOLS = {
    "apply_patch": Intent("write", "execute", "state_change", "codex.patch"),
    "view_image": Intent("read", "explore", "read_only", "codex.image"),
    "update_plan": Intent("update_goal", "plan", "state_change", "codex.plan"),
    "request_user_input": Intent("ask", "clarify", "interaction", "codex.ask"),
    "request_user_input_async": Intent("ask", "clarify", "interaction", "codex.ask"),
}


def _text(item, key):
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value


def _plan_snapshot(plan):
    if not isinstance(plan, list) or not plan:
        return None
    steps = {}
    for item in plan:
        if not isinstance(item, dict):
            return None
        name, status = item.get("step"), item.get("status")
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in steps
            or status not in ("pending", "in_progress", "completed")
        ):
            return None
        steps[name] = status == "completed"
    return GoalSnapshot(digest(list(steps)), tuple(steps.values()))


def _arguments(item):
    try:
        return json.loads(
            item.get("arguments"),
            object_pairs_hook=_unique_fields,
            parse_constant=reject_constant,
        )
    except (TypeError, ValueError):
        return None


def _request(item):
    call_id, name = _text(item, "call_id"), _text(item, "name")
    intent = _TOOLS.get(name, UNMAPPED_TOOL)
    if item["type"] == "custom_tool_call":
        # Free-form input (including JavaScript) is never a JSON argument object.
        return Request(0, call_id, name, None, intent)
    args = _arguments(item)
    if not isinstance(args, dict):
        return Request(
            0, call_id, name, False, intent if name == "update_plan" else UNMAPPED_TOOL
        )
    input_key = digest(item["arguments"])
    if name == "update_plan":
        return Request(
            0,
            call_id,
            name,
            True,
            intent,
            declared_goal=_plan_snapshot(args.get("plan")),
            input_key=input_key,
        )
    if name == "write_stdin":
        handle = args.get("session_id")
        if type(handle) is int and handle >= 0:
            return Request(
                0,
                call_id,
                name,
                True,
                intent,
                operation_ref=f"process/{handle}",
                passive_query=args.get("chars") == "",
                input_key=input_key,
            )
    if name == "exec_command" and args.get("shell") in (
        None,
        "bash",
        "sh",
        "zsh",
        "/bin/bash",
        "/bin/sh",
        "/bin/zsh",
    ):
        return Request(
            0,
            call_id,
            name,
            True,
            bash_intent(args.get("cmd"), rule_prefix="codex"),
            bash_match(args, command_field="cmd"),
            input_key=input_key,
        )
    return Request(0, call_id, name, True, intent, input_key=input_key)


def _records(lines):
    recognized = False
    for seq, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            event = json.loads(
                line, object_pairs_hook=_unique_fields, parse_constant=reject_constant
            )
            if not isinstance(event, dict) or not isinstance(
                event.get("payload"), dict
            ):
                raise ValueError
            category = _text(event, "type")
            payload = event["payload"]
            if (
                category in ("turn_context", "event_msg")
                and payload.get("turn_id") is not None
            ):
                _text(payload, "turn_id")
            kind = (
                _text(payload, "type")
                if category in ("event_msg", "response_item")
                else None
            )
        except ValueError:
            raise ValueError(f"line {seq + 1}: invalid Codex event") from None
        recognized |= category in ("response_item", "session_meta", "turn_context")
        yield seq, category, kind, payload
    if not recognized:
        raise ValueError("expected a Codex rollout")


# Only the anchored runtime envelope is evidence. Never scan command output.
_RUNNING_HEADER = re.compile(
    r"Chunk ID: [0-9a-f]{6,64}\r?\nWall time: [0-9]+(?:\.[0-9]+)? seconds\r?\n"
    r"Process running with session ID ([0-9]{1,20})\r?\nOriginal token count: [0-9]+\r?\n"
    r"Output:(?:\r?\n|$)"
)
_EXIT_HEADER = re.compile(
    r"Chunk ID: [0-9a-f]{6,64}\r?\nWall time: [0-9]+(?:\.[0-9]+)? seconds\r?\n"
    r"Process exited with code (-?[0-9]{1,3})\r?\nOriginal token count: [0-9]+\r?\n"
    r"Output:(?:\r?\n|$)"
)


def _shell_result(match, output, exits, key):
    if (
        not match
        or match[1] != "function_call"
        or match[2] not in ("exec_command", "write_stdin")
    ):
        return None
    header = _EXIT_HEADER.match(output) if isinstance(output, str) else None
    code = int(header[1]) if header else None
    source = "codex_output_header"
    if key in exits:
        recorded = exits.pop(key)
        if recorded is None or (code is not None and code != recorded):
            return None
        code = recorded
        source = "codex_command"
    if code is None:
        return None
    return ShellResult(
        dict(
            source=source,
            exit_code=code,
            timeout_hint=False,
            clipped_hint=False,
            test_summary="unknown",
        ),
        None,
    )


def decode_events(lines, *, observe=None):
    # A response item is the smallest independently addressable output. Never
    # infer response grouping or a model invocation boundary from adjacent lines.
    turn, step = 1, 0
    active = None
    seen_turns = set()
    pending = {}
    exits = {}
    for seq, category, kind, item in _records(lines):
        if observe is not None:
            observe(seq, category, kind, item)
        if category == "event_msg" and kind == "task_started":
            if step or active is not None:
                turn += 1
            step = 0
            active = item.get("turn_id")
            if active:
                seen_turns.add(active)
            pending.clear()
            exits.clear()
            yield HistoryBoundary(seq)
            continue
        if category == "event_msg" and kind in _ENDS:
            closing = item.get("turn_id")
            if closing and closing != active:
                if closing in seen_turns:
                    # A delayed notification must never close the newer turn.
                    continue
                if active:
                    raise ValueError(f"line {seq + 1}: inconsistent turn end")
            yield HistoryBoundary(seq)
            yield TurnEnd(
                seq,
                turn,
                step or None,
                _ENDS[kind],
                kind,
                kind == "turn_aborted" or not pending,
            )
            turn += 1
            step = 0
            active = None
            pending.clear()
            exits.clear()
            continue
        if category == "turn_context":
            context_turn = item.get("turn_id")
            if context_turn and active and context_turn != active:
                turn += 1
                step = 0
                pending.clear()
                exits.clear()
                yield HistoryBoundary(seq)
            active = context_turn or active
            if active:
                seen_turns.add(active)
            continue
        if category == "compacted" or (
            category == "event_msg" and kind == "thread_rolled_back"
        ):
            pending.clear()
            exits.clear()
            yield HistoryBoundary(seq)
            continue
        if category == "event_msg" and kind == "item_completed":
            # CommandExecution can describe a nested tool. Only an exact pending
            # exec_command ID can supply exit evidence for the top-level request.
            command = item.get("item")
            if (
                not isinstance(command, dict)
                or command.get("type") != "CommandExecution"
            ):
                continue
            key = command.get("id")
            code = command.get("exit_code")
            if (
                isinstance(key, str)
                and key in pending
                and pending[key][1:3] == ("function_call", "exec_command")
                and (not active or item.get("turn_id", active) == active)
                and type(code) is int
            ):
                exits[key] = code if key not in exits else None
            continue
        if category != "response_item":
            continue
        if kind == "message" and item.get("role") != "assistant":
            if item.get("role") in ("user", "developer", "system"):
                yield HistoryBoundary(seq)
            continue
        # Hosted calls are not projected as decisions. Do not skip over them
        # when looking for the next output in the retrospective view.
        if kind and kind.endswith("_call") and kind not in _CALLS:
            yield HistoryBoundary(seq)
            continue
        if kind not in _CALLS and kind not in _OUTPUTS and kind != "message":
            continue
        meta = item.get("internal_chat_message_metadata_passthrough")
        if (
            active
            and isinstance(meta, dict)
            and meta.get("turn_id") not in (None, active)
        ):
            raise ValueError(f"line {seq + 1}: inconsistent turn")
        if kind in _OUTPUTS:
            # Missing IDs stay in the reserved orphan step, never paired by order.
            key = item.get("call_id")
            if not isinstance(key, str) or not key.strip():
                key = None
            match = pending.get(key)
            if match and match[1] != _OUTPUTS[kind]:
                raise ValueError(f"line {seq + 1}: mismatched result type")
            if "output" not in item or not isinstance(item["output"], (str, list)):
                raise ValueError(f"line {seq + 1}: missing tool output")
            # Orphans have a separate coordinate and cannot attach to a later request.
            location = pending.pop(key)[0] if match else 0
            output = item["output"]
            running = (
                _RUNNING_HEADER.match(output)
                if match
                and match[1] == "function_call"
                and (match[2] == "exec_command" or match[3] is not None)
                and isinstance(output, str)
                else None
            )
            if running and key in exits:
                exits[key] = None
                running = None
            shell = _shell_result(match, output, exits, key)
            yield ToolObservation(
                seq,
                turn,
                location,
                key if match else f"orphan:{seq}",
                "result_only",
                shell=shell,
                pending_ref=f"process/{running[1]}" if running else None,
                terminal=shell is not None,
            )
            continue
        step += 1
        requests = ()
        if kind in _CALLS:
            request = _request(item)
            if request.call_id in pending:
                raise ValueError(f"line {seq + 1}: duplicate pending call")
            if request.name == "write_stdin" and not request.operation_ref:
                # An unidentifiable interaction may have changed a running task.
                yield HistoryBoundary(seq)
            pending[request.call_id] = (step, kind, request.name, request.operation_ref)
            requests = (request,)
        yield Decision(
            seq,
            turn,
            step,
            StateRef(None),
            requests,
            item.get("status") in ("incomplete", "interrupted", "cancelled"),
        )


CODEX = TraceAdapter("codex", decode_events)
