"""Project an approved prefix and one ordered tool request into a neutral SFT row."""

from copy import deepcopy
import json

from .tool_arguments import strict_json


class Unrepresentable(ValueError):
    """A reviewed step cannot be represented faithfully in this format."""


def _text(blocks):
    if (
        len(blocks) != 1
        or set(blocks[0]) != {"type", "text"}
        or blocks[0]["type"] != "text"
        or not isinstance(blocks[0]["text"], str)
    ):
        raise Unrepresentable("unsupported_history_content")
    return blocks[0]["text"]


def _assistant(blocks, offset):
    calls = []
    pending = {}
    for block in blocks:
        if (
            set(block) != {"type", "id", "name", "arguments"}
            or block["type"] != "tool-call"
        ):
            raise Unrepresentable("unsupported_call_content")
        raw_id = block["id"]
        if raw_id in pending:
            raise Unrepresentable("duplicate_call_id")
        try:
            arguments = strict_json(block["arguments"])
        except (ValueError, RecursionError):
            raise Unrepresentable("invalid_call_arguments") from None
        if not isinstance(arguments, dict):
            raise Unrepresentable("invalid_call_arguments")
        call_id = f"call_{offset + len(calls)}"
        pending[raw_id] = call_id
        calls.append(
            dict(
                id=call_id,
                type="function",
                function=dict(name=block["name"], arguments=block["arguments"]),
            )
        )
    if not calls:
        raise Unrepresentable("empty_call_group")
    return dict(role="assistant", tool_calls=calls), pending


def _prompt(history, local_ollama, dsh_runtime, allow_history_text):
    prompt = []
    pending = {}
    offset = 0
    for message in history:
        role = message["role"]
        blocks = message["content"]
        if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
            raise Unrepresentable("unsupported_history_content")
        if role == "tool":
            call_id = pending.pop(message.get("toolCallId"), None)
            if call_id is None:
                raise Unrepresentable("orphan_tool_result")
            item = dict(role="tool", tool_call_id=call_id, content=_text(blocks))
            if message.get("isError"):
                item["is_error"] = True
                if local_ollama:
                    item["content"] = "[tool_error] " + item["content"]
        elif pending:
            raise Unrepresentable("missing_tool_result")
        elif role == "assistant" and any(b.get("type") == "tool-call" for b in blocks):
            # A single leading text block can be preserved without reordering calls.
            if allow_history_text and blocks[0].get("type") == "text":
                item, pending = _assistant(blocks[1:], offset)
                item["content"] = _text(blocks[:1])
            else:
                item, pending = _assistant(blocks, offset)
            offset += len(pending)
        elif role == "system" and (local_ollama or dsh_runtime) and blocks:
            item = dict(role=role, content="\n\n".join(_text([b]) for b in blocks))
        elif role in ("system", "developer", "user", "assistant"):
            item = dict(role=role, content=_text(blocks))
        else:
            raise Unrepresentable("unsupported_history_role")
        prompt.append(item)
    if pending or not prompt:
        raise Unrepresentable("missing_tool_result" if pending else "empty_history")
    return prompt, offset


def compose(
    history,
    tools,
    calls,
    *,
    local_ollama=False,
    dsh_runtime=False,
    allow_history_text=False,
):
    """No review, outcome, later action or execution event is an input here."""
    prompt, offset = _prompt(history, local_ollama, dsh_runtime, allow_history_text)
    definitions = []
    for tool in tools:
        if set(tool) != {"name", "description", "parameters"}:
            raise Unrepresentable("unsupported_tool_definition")
        definitions.append(dict(type="function", function=deepcopy(tool)))
    completion, _ = _assistant(calls, offset)
    sample = dict(prompt=prompt, tools=definitions, completion=[completion])
    # Avoid lossy coercion of high-precision schema numbers or invalid Unicode.
    try:
        json.dumps(sample, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise Unrepresentable("unsupported_sample_encoding") from None
    return sample
