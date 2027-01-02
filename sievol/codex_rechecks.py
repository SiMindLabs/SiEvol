"""Offline Codex test rechecks. Retain categories and coordinates, never source text."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
import re

from .codex import _arguments, decode_events
from .decision import build_trajectory
from .evidence import document_id
from .shell import _commands, _PYTHON
from .shell_result import pytest_counts


@dataclass(frozen=True)
class TestRechecks:
    trace_id: str
    histories: tuple[str, ...]
    observations: tuple[dict, ...]
    withheld: dict[str, int]


def _pytest(command):
    if not isinstance(command, str) or len(command) > 65536 or "pytest" not in command:
        return False
    try:
        last = False
        for argv, writes, body, connector, files in _commands(command):
            if connector not in ("entry", "on_success") or writes or body is not None:
                return False
            if argv[:2] == ["uv", "run"]:
                argv = argv[2:]
            if not argv or last:
                return False
            name = PurePosixPath(argv[0]).name
            last = name == "pytest" or bool(
                _PYTHON.fullmatch(name) and argv[1:3] == ["-m", "pytest"]
            )
        return bool(last)
    except ValueError:
        return False


def _result(text):
    if (
        " in " not in text
        or "tokens truncated" in text
        or "output truncated" in text.lower()
    ):
        return None
    counts = pytest_counts(text.splitlines())
    if not counts or set(counts) - {"passed", "failed", "error", "warning"}:
        return None
    n = sum(v for k, v in counts.items() if k != "warning")
    if not n:
        return None
    failed = bool(counts.get("failed") or counts.get("error"))
    issue = re.search(
        r"(?m)^(?:E +|[\w./_-]+:\d+: )?(AssertionError|AttributeError|TypeError|KeyError|ValueError|ImportError|ModuleNotFoundError|FileNotFoundError|NameError|IndexError|RuntimeError):",
        text,
    )
    category = (
        issue[1].lower()
        if issue
        else "assertionerror"
        if re.search(r"(?m)^E +assert ", text)
        else "unclassified"
    )
    return n, failed, category


def _source(path):
    if isinstance(path, str):
        path = path.replace("\\", "/")
    if not isinstance(path, str) or re.search(
        r"(?i)(^|/)(tests?|__tests__)(/|$)|(^|/)(test_|conftest)|[._](test|spec)[._]",
        path,
    ):
        return False
    return PurePosixPath(path).suffix in {
        ".py",
        ".js",
        ".ts",
        ".go",
        ".rs",
        ".java",
        ".cpp",
        ".sh",
        ".mjs",
    }


_CUES = {
    "assertion": r"\bassert|pytest\.raises",
    "skip": r"\b(skip|xfail|skipif)\b",
    "import": r"\bimport ",
    "signature": r"\bdef ",
    "branch": r"\b(if|elif|else)\b",
    "return": r"\breturn\b",
    "mock": r"\b(mock|monkeypatch|patch|fixture)\b",
}


def _edits(item):
    changes = item.get("changes")
    if (
        item.get("status") != "completed"
        or not isinstance(changes, dict)
        or not changes
    ):
        return None
    cues = set()
    for path, change in changes.items():
        if (
            not isinstance(change, dict)
            or not _source(path)
            or (change.get("move_path") and not _source(change["move_path"]))
        ):
            return None
        diff = change.get("unified_diff") or change.get("content")
        if not isinstance(diff, str) or not diff:
            return None
        lines = [
            line
            for line in diff.splitlines()
            if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
        ]
        if change.get("type") == "update" and not lines:
            return None
        for line in lines:
            cues.update(
                name for name, pattern in _CUES.items() if re.search(pattern, line)
            )
    return cues


def read_rechecks(lines):
    """Bind edits and reported test outcomes to one immutable trajectory snapshot."""
    calls, results, patches = {}, {}, {}
    receipts = defaultdict(list)
    histories = set()

    def observe(seq, category, kind, item):
        if category == "event_msg" and kind == "item_completed":
            event = item.get("item")
            if not isinstance(event, dict):
                return
            if event.get("type") == "FileChange" and isinstance(event.get("id"), str):
                receipts[event["id"]].append((seq, _edits(event)))
            elif event.get("type") == "UserMessage":
                content = event.get("content")
                if isinstance(content, list):
                    text = "".join(
                        x["text"]
                        for x in content
                        if isinstance(x, dict) and isinstance(x.get("text"), str)
                    ).strip()
                    if len(text) >= 64:
                        histories.add(document_id(text))
        if category != "response_item":
            return
        if kind == "function_call" and item.get("name") == "exec_command":
            args = _arguments(item)
            if isinstance(args, dict) and _pytest(args.get("cmd")):
                calls[seq] = document_id(args)
        elif kind == "custom_tool_call" and item.get("name") == "apply_patch":
            patches[seq] = item.get("call_id")
        elif kind == "function_call_output" and isinstance(item.get("output"), str):
            if result := _result(item["output"]):
                results[seq] = result

    trace = build_trajectory(
        lines,
        source="codex",
        decode=lambda stream: decode_events(stream, observe=observe),
    )
    exits = {
        o["seq"]: o["shell"]["exit_code"]
        for row in trace["transitions"]
        for o in row["observation"]
        if o.get("shell")
    }
    positions = list(patches)
    starts = {}
    rows = []
    withheld = Counter()
    for edge in sorted(
        trace["path_analysis"]["anomaly_rechecks"], key=lambda e: e["to_decision_seq"]
    ):
        a, x = edge["from_decision_seq"], edge["from_result_seq"]
        b, y = edge["to_decision_seq"], edge["to_result_seq"]
        if a not in calls or calls[a] != calls.get(b) or not a < x < b < y:
            continue
        if x not in results or y not in results:
            withheld["missing_summary"] += 1
            continue
        n, failed, issue = results[x]
        m, again, _ = results[y]
        if (
            not failed
            or not exits.get(x)
            or y not in exits
            or exits[y] is None
            or bool(exits[y]) != again
        ):
            withheld["inconsistent_exit"] += 1
            continue
        start = starts.get((a, x), a)
        starts[b, y] = start
        if n != m:
            withheld["changed_test_count"] += 1
            continue
        edits = positions[bisect_right(positions, x) : bisect_right(positions, b - 1)]
        cues = set()
        for p in edits:
            matches = [v for i, v in receipts[patches[p]] if p < i < b]
            if len(matches) != 1 or matches[0] is None:
                break
            cues.update(matches[0])
        else:
            if edits:
                rows.append(
                    dict(
                        decision_seq=b,
                        result_seq=y,
                        anchor_result_seq=x,
                        chain_start=start,
                        command_digest=calls[b],
                        patch_seqs=edits,
                        previous_error=issue,
                        change_cues=sorted(cues),
                        prior_retry=start != a,
                        observed="fail" if again else "pass",
                    )
                )
                continue
        withheld["missing_or_mixed_edit"] += 1
    return TestRechecks(
        trace["trace_id"], tuple(sorted(histories)), tuple(rows), dict(withheld)
    )
