"""DSH-specific tool vocabulary. Inspect argument structure without running tools."""

import json
import re

from .evidence import _unique_fields, digest as _digest, reject_constant
from .resources import GoalSnapshot, Resource
from .semantics import UNMAPPED_TOOL, Intent, MatchKey
from .shell import bash_intent, bash_match
from .trace import Readback


def _unknown(rule: str) -> Intent:
    return Intent("unknown", "unknown", "unknown", rule)


# Exact model-facing names. Private plugins and namespaced MCP tools require
# their own mappings; matching a suffix such as "_read" would be misleading.
_READ = Intent("read", "explore", "read_only", "dsh.file_read")
_WRITE = Intent("write", "execute", "state_change", "dsh.file_write")
_SEARCH = Intent("search", "explore", "read_only", "dsh.workspace_search")
_SHELL = Intent("execute", "execute", "unknown", "dsh.shell")
_TOOLS = {
    "read": _READ,
    "read_image": Intent("read", "explore", "unknown", "dsh.image"),
    "write": _WRITE,
    "edit": _WRITE,
    "apply_patch": _WRITE,
    "glob": _SEARCH,
    "grep": _SEARCH,
    "lsp": _SEARCH,
    "web_search": Intent("search", "explore", "external_request", "dsh.web_search"),
    "web_fetch": Intent("read", "explore", "external_request", "dsh.web_fetch"),
    "bash": _SHELL,
    "pwsh": _SHELL,
    "ask_user_question": Intent("ask", "clarify", "interaction", "dsh.ask"),
    "session_send_message": Intent(
        "send", "communicate", "external_message", "dsh.send"
    ),
    "present": Intent("present", "deliver", "state_change", "dsh.present"),
    "get_goal": Intent("read", "explore", "read_only", "dsh.get_goal"),
    "create_goal": Intent("update_goal", "plan", "state_change", "dsh.create_goal"),
}

# Deliberately narrow. Shell commands can have arbitrary side effects, even tests.
_TEST_COMMAND = re.compile(
    r"(?:pytest|python(?:3(?:\.\d+)?)? -m (?:pytest|unittest)|npm test|go test|cargo test)"
    r"(?: [a-zA-Z0-9_./:=+-]+)*"
)


def classify(name: str, args: dict | None) -> Intent:
    if args is None:
        return _unknown("invalid_arguments")
    if name == "str_replace_editor":
        command = args.get("command")
        if command == "view":
            return Intent("read", "explore", "read_only", "dsh.editor_view")
        if command in ("create", "str_replace", "insert"):
            return Intent("write", "execute", "state_change", "dsh.editor_write")
        return _unknown("unknown_editor_command")
    if name == "update_goal":
        action = args.get("action")
        if action == "complete":
            return Intent(
                "update_goal", "terminate", "state_change", "dsh.goal_complete"
            )
        if action in ("edit", "pause", "resume", "blocked"):
            return Intent("update_goal", "plan", "state_change", "dsh.goal_update")
        return _unknown("unknown_goal_action")
    if name == "bash":
        return bash_intent(args.get("command"), rule_prefix="dsh")
    if name == "pwsh":
        command = args.get("command")
        if isinstance(command, str) and _TEST_COMMAND.fullmatch(command.strip()):
            return Intent("execute", "verify", "unknown", "dsh.test_command")
    return _TOOLS.get(name, UNMAPPED_TOOL)


def _identifier(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _url(value):
    return _identifier(value) and re.fullmatch(r"https?://[^/\s]+(?:/[^\s]*)?", value)


def _resource(kind, value, version=None):
    return Resource(kind, _digest([kind, value]), version)


def _goal(value, revision):
    if _identifier(value) and type(revision) is int and revision > 0:
        return _resource("goal", value, _digest(revision))
    return None


def match_key(name: str, args: dict | None) -> MatchKey | None:
    """Map trusted tool shapes to typed resources. No path or URL resolution."""
    if args is None:
        return None
    if name == "bash":
        return bash_match(args)
    if name == "str_replace_editor" and classify(name, args).operation == "write":
        return MatchKey(None, _digest(args), opaque=True)
    if name in ("glob", "grep") and _identifier(args.get("pattern")):
        return MatchKey(None, _digest(args))
    if name == "web_search":
        queries = args.get("queries")
        if (
            isinstance(queries, list)
            and queries
            and all(_identifier(q) for q in queries)
        ):
            return MatchKey(None, _digest(args))
    if name == "web_fetch" and _url(args.get("url")):
        source = _resource("url", args["url"])
        return MatchKey(source.identity, _digest(args), inputs=(source,))
    if name == "present" and isinstance(args.get("files"), list):
        files = args["files"]
        if files and all(
            isinstance(f, dict) and _identifier(f.get("path")) for f in files
        ):
            inputs = tuple(dict.fromkeys(_resource("file", f["path"]) for f in files))
            return MatchKey(None, _digest(args), inputs=inputs)
    if name == "get_goal" and not args:
        return MatchKey(None, _digest(args), snapshot_kind="goal")
    if name == "update_goal" and classify(name, args).operation != "unknown":
        goal = _goal(args.get("goal_id"), args.get("revision"))
        if goal:
            return MatchKey(
                goal.identity,
                _digest(args),
                inputs=(goal,),
                mutates=True,
                snapshot_kind="goal",
            )
    if name not in ("read", "write", "edit") or not args:
        return None
    path = args.get("file_path")
    if (
        not _identifier(path)
        or path == "/"
        or (name != "read" and not path.startswith("/"))
    ):
        return None
    if name == "write":
        if set(args) != {"file_path", "content"} or not isinstance(
            args["content"], str
        ):
            return None
    elif name == "edit":
        if args.keys() - {"file_path", "old_string", "new_string", "replace_all"}:
            return None
        if not all(isinstance(args.get(k), str) for k in ("old_string", "new_string")):
            return None
        if "replace_all" in args and type(args["replace_all"]) is not bool:
            return None
    elif args.keys() - {"file_path", "limit", "offset"} or any(
        type(args[k]) is not int or args[k] < 1
        for k in ("offset", "limit")
        if k in args
    ):
        return None
    expected = None
    if name == "write":
        # DSH displays numbered lines, strips CR and omits a final LF.
        lines = args["content"].split("\n")
        if lines[-1] == "":
            lines.pop()
        expected = _digest([line.removesuffix("\r") for line in lines])
    partial = name == "read" and (args.get("offset", 1) != 1 or "limit" in args)
    file = _resource("file", path)
    # A relative name may consume a search result but cannot establish
    # file identity for a retry, repair or readback check.
    target = file.identity if path.startswith("/") else None
    return MatchKey(
        target, _digest(args), expected, partial, inputs=(file,), mutates=name != "read"
    )


def readback(meta) -> Readback | None:
    """Accept only an entire numbered DSH file window, never rendered prose."""
    if not isinstance(meta, dict):
        return None
    path, offset = meta.get("path"), meta.get("offset")
    lines, total = meta.get("lines"), meta.get("totalLines")
    if (
        not isinstance(path, str)
        or type(offset) is not int
        or offset != 1
        or type(total) is not int
        or not isinstance(lines, list)
        or total != len(lines)
        or meta.get("truncatedByBytes")
        or meta.get("truncated")
    ):
        return None
    texts = []
    for index, line in enumerate(lines, 1):
        if (
            not isinstance(line, dict)
            or type(line.get("number")) is not int
            or line["number"] != index
            or line.get("truncated")
        ):
            return None
        text = line.get("text")
        if (
            not isinstance(text, str)
            or "\n" in text
            or re.search(r"\.\.\. \(line truncated to [0-9]+ chars\)$", text)
        ):
            return None
        texts.append(text)
    return Readback(_resource("file", path).identity, _digest(texts))


def failure_signal(data) -> bytes | None:
    """Only compare errors with a code or nonempty text. Never export the payload."""
    code = data.get("error", {}).get("code")
    content = data["message"].get("content")
    if not code and not (
        isinstance(content, list)
        and any(
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
            and block["text"].strip()
            for block in content
        )
    ):
        return None
    return _digest([data.get("error"), content])


def output_resources(start, data, observed) -> tuple[Resource, ...]:
    """Interpret results only under the tool that actually started."""
    if not start or not start.match:
        return ()
    name = start.name
    meta = data.get("meta")
    if name == "read" and observed and not start.match.partial_read:
        if start.match.target is None or start.match.target == observed.target:
            return (Resource("file", observed.target, observed.lines),)
    if name in ("get_goal", "update_goal"):
        content = data["message"].get("content")
        if not isinstance(content, list) or len(content) != 1:
            return ()
        block = content[0]
        if (
            not isinstance(block, dict)
            or block.get("type") != "text"
            or not isinstance(block.get("text"), str)
        ):
            return ()
        try:
            value = json.loads(
                block["text"],
                object_pairs_hook=_unique_fields,
                parse_constant=reject_constant,
            )
        except ValueError:
            return ()
        goal = value.get("goal") if isinstance(value, dict) else None
        if isinstance(goal, dict):
            resource = _goal(goal.get("id"), goal.get("revision"))
            if resource and (
                name == "get_goal" or resource.identity == start.match.target
            ):
                objective, phase = goal.get("objective"), goal.get("phase")
                if _identifier(objective) and phase in ("active", "complete"):
                    snapshot = GoalSnapshot(
                        _digest([goal["id"], objective]),
                        (phase == "complete",),
                        goal["revision"],
                    )
                    return (
                        Resource(
                            resource.kind, resource.identity, resource.version, snapshot
                        ),
                    )
                return (resource,)
        return ()
    if not isinstance(meta, dict):
        return ()
    if name == "web_search" and isinstance(meta.get("sources"), list):
        return tuple(
            _resource("url", item["url"])
            for item in meta["sources"]
            if isinstance(item, dict) and _url(item.get("url"))
        )
    if (
        name == "glob"
        and meta.get("shape") == "paths"
        and isinstance(meta.get("paths"), list)
    ):
        return tuple(
            _resource("file", path) for path in meta["paths"] if _identifier(path)
        )
    if (
        name == "grep"
        and meta.get("shape") == "matches"
        and isinstance(meta.get("files"), list)
    ):
        return tuple(
            _resource("file", item["path"])
            for item in meta["files"]
            if isinstance(item, dict) and _identifier(item.get("path"))
        )
    return ()
