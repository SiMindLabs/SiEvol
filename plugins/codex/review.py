"""Read exactly one Codex rollout without attaching hooks or invoking a model."""

import argparse
import os
from pathlib import Path
import re

from sievol.adapter import open_trace
from sievol.codex import CODEX
from sievol.report import single_report
from sievol.decision_view import view_options


def current():
    thread = os.environ.get("CODEX_THREAD_ID", "")
    if not re.fullmatch(
        r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", thread
    ):
        raise ValueError("No current Codex thread ID. Specify one rollout file.")
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    sessions = home / "sessions"
    matches = [
        path
        for path in sessions.glob(f"????/??/??/rollout-*-{thread}.jsonl*")
        if path.name.endswith((f"-{thread}.jsonl", f"-{thread}.jsonl.zst"))
        and not path.is_symlink()
        and path.is_file()
        and path.resolve().is_relative_to(sessions.resolve())
    ]
    if len(matches) != 1:
        raise ValueError("Expected exactly one current rollout. Specify one file.")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Read-only review. Sample checks, authorization and export are unavailable.",
    )
    parser.add_argument(
        "rollout",
        nargs="?",
        type=Path,
        help="One .jsonl or .jsonl.zst file. Defaults to the current thread.",
    )
    view_options(parser)
    args = parser.parse_args()
    try:
        path = args.rollout or current()
        if not path.is_file() or not path.name.endswith((".jsonl", ".jsonl.zst")):
            raise ValueError("Expected one .jsonl or .jsonl.zst file.")
        with open_trace(path) as stream:
            report = single_report(
                stream,
                adapter=CODEX,
                plugin=True,
                path=args.path,
                decision=args.decision,
                page=args.page,
            )
    except (OSError, UnicodeError, EOFError):
        parser.error("Cannot read the selected rollout.")
    except ValueError as exc:
        parser.error(str(exc))
    print(report)


if __name__ == "__main__":
    main()
