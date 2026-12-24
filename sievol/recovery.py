"""Retrospective response patterns and cross-tool anomaly checks. Never attach labels to the policy input."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass

from .semantics import Intent
from .trajectory import observation_signals


@dataclass(frozen=True)
class _Step:
    result_seq: int
    arguments: bytes
    intent: Intent
    signals: tuple[str, ...]
    exit_code: int | None
    passed: bool
    is_shell: bool
    test_key: bytes | None

    @property
    def kinds(self):
        return {part.kind for part in self.intent.parts}


def _step(decision, row, starts, cuts, next_boundary):
    # Do not assign a whole decision's response to any one parallel sibling.
    if (
        len(decision.requests) != 1
        or decision.interrupted
        or not row["quality"]["execution_complete"]
        or decision.state.step_start_seq is None
    ):
        return None
    request = decision.requests[0]
    start = starts.get((decision.turn, decision.step, request.call_id))
    if (
        not start
        or not request.match
        or (not request.match.is_shell and request.intent.operation != "write")
        or start.match != request.match
    ):
        return None
    obs = row["observation"][0]
    if bisect_right(cuts, decision.seq) != bisect_right(cuts, obs["seq"]) or (
        next_boundary is not None and obs["seq"] >= next_boundary
    ):
        return None
    shell = obs.get("shell", {})
    signals = observation_signals(obs)
    return _Step(
        obs["seq"],
        request.match.arguments,
        request.intent,
        signals,
        shell.get("exit_code"),
        shell.get("test_summary") == "passed" and not signals,
        request.match.is_shell,
        request.match.test_key,
    )


def _response(first, step):
    if not step.is_shell:
        if first.test_key and "test_failed" in first.signals and not step.signals:
            return "modification"
        return None
    if step.arguments == first.arguments:
        return "retry"
    a, b = first.intent, step.intent
    if (
        a.program_key
        and b.program_key
        and len(a.files) == len(b.files) == 1
        and a.files[0].absolute
        and a.files[0].access != "destination"
        and a.files[0].identity == b.files[0].identity
        and a.files[0].access == b.files[0].access
    ):
        return (
            "adjustment_candidate"
            if a.program_key == b.program_key
            else "strategy_switch_candidate"
        )
    if step.kinds == {"diagnose"}:
        return "diagnosis_candidate"
    if step.kinds and step.kinds <= {"explore", "search", "inspect", "diagnose"}:
        return "inspection"
    if "modify" in step.kinds:
        return "modification"
    if step.kinds == {"verify"}:
        return "other_check"
    return None


MAX_FOLLOWUPS = 6


def shell_chains(decisions, rows, starts, cuts):
    """Follow only contiguous single-request steps up to the next signal or recheck."""
    steps = []
    for i, (decision, row) in enumerate(zip(decisions, rows, strict=True)):
        boundary = None
        if i + 1 < len(decisions):
            following = decisions[i + 1]
            boundary = following.state.step_start_seq or following.seq
        steps.append(_step(decision, row, starts, cuts, boundary))
    chains = []
    run = 0
    for i, first in enumerate(steps):
        if not first or not first.is_shell or not first.signals:
            run = 0
            continue
        prev = steps[i - 1] if i else None
        if (
            prev
            and prev.is_shell
            and rows[i - 1]["next_state"]
            and prev.arguments == first.arguments
            and prev.signals == first.signals
            and prev.exit_code == first.exit_code
        ):
            run += 1
        else:
            run = 1
        chain = dict(
            anchor_result_seq=first.result_seq,
            signals=list(first.signals),
            consecutive_count=run,
            loop_candidate=run >= 3,
            followups=[],
            outcome="unverified",
        )
        chains.append(chain)
        for j in range(i + 1, min(i + 1 + MAX_FOLLOWUPS, len(steps))):
            step = steps[j]
            if not rows[j - 1]["next_state"] or not step:
                break
            kind = _response(first, step)
            if not kind:
                break
            same_test = (
                first.test_key is not None
                and step.test_key == first.test_key
                and "test_failed" in first.signals
                and first.kinds == {"verify"}
            )
            if same_test:
                kind = "test_recheck"
                chain["test_match"] = (
                    "exact" if step.arguments == first.arguments else "display_only"
                )
                if step.passed:
                    chain["outcome"] = "recheck_passed"
                elif "test_failed" in step.signals:
                    chain["outcome"] = "recheck_failed"
            elif kind == "retry" and step.signals:
                chain["outcome"] = "retry_with_signal"
            chain["followups"].append(dict(result_seq=step.result_seq, kind=kind))
            if step.signals or kind in (
                "test_recheck",
                "retry",
                "other_check",
                "strategy_switch_candidate",
                "adjustment_candidate",
            ):
                break
    return chains


def _signal_change(before, after):
    """Absence is informative only when the same channel was actually observed."""
    signals = observation_signals(before)
    observed = observation_signals(after)
    shell = after.get("shell", {})
    cleared = set()
    if after["status"] == "no_error_reported":
        cleared.add("tool_error")
    if shell.get("exit_code") == 0:
        cleared.add("nonzero_exit")
    if (
        shell.get("test_summary") == "passed"
        and not observed
        and not shell.get("clipped_hint")
    ):
        cleared.add("test_failed")
    return {
        signal: "repeated"
        if signal in observed
        else "cleared"
        if signal in cleared
        else "unknown"
        for signal in signals
    }


def anomaly_rechecks(decisions, rows, starts, barriers, delayed):
    """Compare consecutive identical requests, without assuming intent or causation."""
    observations = {
        o["seq"]: o for row in rows for o in row["observation"] if o["seq"] is not None
    }
    terminal = {
        link["pending_result_seq"]: link["terminal_result_seq"] for link in delayed
    }
    positions = [d.seq for d in decisions]
    cuts = sorted([*barriers, *(d.seq for d in decisions if d.interrupted)])
    latest = {}
    generations = Counter()
    records = []
    for index, (decision, row) in enumerate(zip(decisions, rows, strict=True)):
        if decision.interrupted:
            continue
        if index and (
            decision.turn != decisions[index - 1].turn
            or decision.step != decisions[index - 1].step + 1
        ):
            latest.clear()
        segment = bisect_right(cuts, decision.seq)
        batch = {}
        # An unreadable interaction may itself be the next identical request.
        ambiguous = {
            r.name
            for r in decision.requests
            if not r.operation_ref
            and (not r.match or not r.match.arguments or r.arguments_valid is not True)
        }
        generations.update(ambiguous)
        for request, obs in zip(decision.requests, row["observation"], strict=True):
            if request.operation_ref or request.name in ambiguous:
                continue
            key = (
                segment,
                request.name,
                generations[request.name],
                request.match.arguments,
            )
            # Same-input siblings have no unique successor or predecessor.
            start = starts.get((decision.turn, decision.step, request.call_id))
            if key in batch or (start and start.match != request.match):
                batch[key] = None
                continue
            seq = terminal.get(obs["seq"], obs["seq"])
            batch[key] = observations.get(seq)
        for key, obs in batch.items():
            prior = latest.pop(key, None)
            if (
                not obs
                or obs["status"]
                not in ("result_only", "tool_error", "no_error_reported")
                or bisect_right(cuts, obs["seq"]) != segment
            ):
                continue
            if prior:
                origin, before = prior
                if before["seq"] >= decision.seq:
                    # A concurrent copy cannot be a recheck of this outcome.
                    continue
                changes = _signal_change(before, obs)
                if changes:
                    records.append(
                        dict(
                            from_decision_seq=origin,
                            from_result_seq=before["seq"],
                            to_decision_seq=decision.seq,
                            to_result_seq=obs["seq"],
                            intervening_outputs=index
                            - bisect_right(positions, before["seq"]),
                            signal_changes=changes,
                            new_signals=[
                                s for s in observation_signals(obs) if s not in changes
                            ],
                        )
                    )
            latest[key] = decision.seq, obs
    return records
