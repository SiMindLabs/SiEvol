"""Read DSH Bash display markers. Tool output is untrusted, never an oracle."""

import hashlib
import re
from dataclasses import dataclass
from typing import TypedDict

_EXIT = re.compile(r"\[exit code: ([0-9]{1,3})\]")
_TIMEOUT = re.compile(r"Your command timed out after [0-9]+(?:\.[0-9]+)? seconds?\b")
_COUNTS = re.compile(
    r"([0-9]{1,9} (?:passed|failed|errors?|skipped|warnings?|xfailed|xpassed|deselected)"
    r"(?:, [0-9]{1,9} (?:passed|failed|errors?|skipped|warnings?|xfailed|xpassed|deselected))*)"
    r" in [0-9]+(?:\.[0-9]+)?s"
)


class ShellEvidence(TypedDict):
    source: str
    exit_code: int | None
    timeout_hint: bool
    clipped_hint: bool
    test_summary: str


@dataclass(frozen=True)
class ShellResult:
    evidence: ShellEvidence
    # Only for comparing displayed results of identical requests within this trace.
    display_key: bytes | None
    empty: bool = False


def pytest_counts(lines):
    """Return counts only for one unambiguous pytest summary."""
    summary = None
    for line in lines:
        if len(line) > 512:
            continue
        match = _COUNTS.fullmatch(line.strip("= "))
        if not match:
            continue
        if summary is not None:
            return None
        counts = {}
        for entry in match[1].split(", "):
            value, kind = entry.split()
            kind = kind.removesuffix("s")
            if kind in counts:
                return None
            counts[kind] = int(value)
        summary = counts
    return summary


def _test_summary(lines):
    counts = pytest_counts(lines)
    if counts:
        if counts.get("failed") or counts.get("error"):
            return "failed"
        if counts.get("passed"):
            return "passed"
    return "unknown"


def shell_result(content, *, test_requested=False):
    if not isinstance(content, list) or len(content) != 1:
        return None
    block = content[0]
    if not isinstance(block, dict) or block.get("type") != "text":
        return None
    text = block.get("text")
    if not isinstance(text, str) or len(text) > 1_000_000:
        return None
    lines = text.rstrip("\r\n").splitlines()
    timeout = bool(_TIMEOUT.match(text))
    clipped = "<response clipped>" in text
    code = None
    markers = [line for line in lines if line.startswith("[exit code:")]
    if len(markers) == 1 and lines[-1] == markers[0]:
        match = _EXIT.fullmatch(markers[0])
        if match and int(match[1]) <= 255:
            code = int(match[1])
    evidence = ShellEvidence(
        source="display_text",
        exit_code=code,
        timeout_hint=timeout,
        clipped_hint=clipped,
        test_summary="unknown"
        if clipped or timeout or not test_requested
        else _test_summary(lines),
    )
    key = None
    if text.strip() and not clipped and not timeout and not markers:
        key = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
    return ShellResult(evidence, key, empty=not text.strip())
