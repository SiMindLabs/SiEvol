"""Verify the neutral row against its approved, ordered source view."""

from .evidence import document_id
from .tool_arguments import check_arguments


def _require(condition):
    if not condition:
        raise ValueError("SFT row does not match the approved projection")


def validate_projection(
    sample,
    history,
    tools,
    calls,
    *,
    local_ollama=False,
    dsh_runtime=False,
    allow_history_text=False,
):
    """Check every field independently of the builder, including target boundaries."""
    _require(
        isinstance(sample, dict) and set(sample) == {"prompt", "tools", "completion"}
    )
    _require(all(isinstance(items, list) for items in sample.values()))
    _require(len(sample["tools"]) == len(tools) > 0)
    definitions = {}
    for actual, source in zip(sample["tools"], tools, strict=True):
        _require(set(source) == {"name", "description", "parameters"})
        _require(source["name"] not in definitions)
        definitions[source["name"]] = source["parameters"]
        _require(
            document_id(actual) == document_id(dict(type="function", function=source))
        )

    pending = {}
    number = 0

    def verify_calls(actual, blocks, target=False):
        nonlocal number
        _require(
            isinstance(actual, dict)
            and set(actual) == {"role", "tool_calls"}
            and actual["role"] == "assistant"
            and isinstance(actual["tool_calls"], list)
        )
        _require(len(actual["tool_calls"]) == len(blocks) > 0)
        for call, block in zip(actual["tool_calls"], blocks, strict=True):
            _require(block["type"] == "tool-call" and block["id"] not in pending)
            name, arguments = block["name"], block["arguments"]
            if target:
                _require(name in definitions)
            _require(
                not check_arguments(
                    arguments, None, definitions[name] if target else None
                )
            )
            label = f"call_{number}"
            _require(
                call
                == dict(
                    type="function",
                    id=label,
                    function=dict(name=name, arguments=arguments),
                )
            )
            pending[block["id"]] = label
            number += 1

    _require(len(sample["prompt"]) == len(history) > 0)
    for message, source in zip(sample["prompt"], history, strict=True):
        role = source["role"]
        blocks = source["content"]
        _require(role == "tool" or not pending)
        if (
            allow_history_text
            and role == "assistant"
            and len(blocks) > 1
            and blocks[0]["type"] == "text"
            and blocks[1]["type"] == "tool-call"
        ):
            _require(
                set(blocks[0]) == {"type", "text"}
                and isinstance(blocks[0]["text"], str)
            )
            _require(message.get("content") == blocks[0]["text"])
            verify_calls(
                {k: v for k, v in message.items() if k != "content"}, blocks[1:]
            )
            continue
        if role == "assistant" and blocks and blocks[0]["type"] == "tool-call":
            verify_calls(message, blocks)
            continue
        _require(
            blocks
            and all(
                set(b) == {"type", "text"}
                and b["type"] == "text"
                and isinstance(b["text"], str)
                for b in blocks
            )
        )
        _require(
            len(blocks) == 1 or ((local_ollama or dsh_runtime) and role == "system")
        )
        expected = dict(role=role, content="\n\n".join(b["text"] for b in blocks))
        if role == "tool":
            _require(source["toolCallId"] in pending)
            expected["tool_call_id"] = pending.pop(source["toolCallId"])
            if source.get("isError"):
                expected["is_error"] = True
                if local_ollama:
                    expected["content"] = "[tool_error] " + blocks[0]["text"]
        else:
            _require(role in ("system", "developer", "user", "assistant"))
        _require(document_id(message) == document_id(expected))

    _require(not pending and len(sample["completion"]) == 1)
    verify_calls(sample["completion"][0], calls, target=True)
