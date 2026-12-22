"""Optional DSH log replay. The Python-only decision report stays available."""

import io
import json
import os
import subprocess
from pathlib import Path

from .dsh import DshRuntimeUnavailable, analyze_decisions

REPLAY = Path(__file__).resolve().parents[1] / "tools/dsh-context.mjs"


def analyze_context(
    lines,
    *,
    report_unavailable=False,
    split_keys=False,
    replay_input=None,
    verify_source=False,
):
    # Both readers must inspect exactly the same export, even for a growing log.
    source = io.StringIO()
    report = analyze_decisions(lines, replay_input=source)
    if replay_input is not None:
        replay_input.write(source.getvalue())
    command = [os.environ.get("SIEVOL_NODE", "node"), str(REPLAY)]
    if verify_source:
        command.append("--verify-source")
    if split_keys:
        command.append("--split-keys")
    try:
        replay = subprocess.run(
            command,
            input=source.getvalue().encode("utf-8"),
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
        if report_unavailable and replay.returncode == 1:
            # Allow the candidate audit to list exclusions, never partial snapshots.
            return report
        raise ValueError(
            "DSH replay failed: use a complete, contiguous SessionEvent log "
            "without unsupported message projections"
        )
    snapshots = json.loads(replay.stdout)
    rows = report["transitions"]
    if len(snapshots) != len(rows):
        raise ValueError("DSH replay decision count mismatch")
    for row, snapshot in zip(rows, snapshots):
        seq = row["seq"]
        indices = snapshot.pop("declared_tool_indices")
        if (
            snapshot["before_seq"] != seq
            or len(indices) != len(row["action"]["requests"])
            or any(not 0 <= m["seq"] < seq for m in snapshot["messages"])
            or (
                snapshot["header_seq"] is not None
                and not 0 <= snapshot["header_seq"] < seq
            )
        ):
            raise ValueError("invalid DSH context boundary")
        row["evidence"]["declared_tool_indices"] = indices
        row["state"] = {
            **snapshot,
            "step_start_seq": row["state"]["step_start_seq"],
            "visibility": "replayed",
            "training_eligible": False,
        }
    report["context_replayed"] = True
    return report


def analyze_for_policy(lines, policy, *, replay_input=None):
    """Only objective-aware rules need the optional DSH prefix replay."""
    rules = policy.get("rules") if isinstance(policy, dict) else None
    if isinstance(rules, list) and any(
        isinstance(rule, dict) and rule.get("evaluator") == "objective_alignment"
        for rule in rules
    ):
        return analyze_context(
            lines, report_unavailable=True, replay_input=replay_input
        )
    return analyze_decisions(lines, replay_input=replay_input)
