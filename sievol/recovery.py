"""Retrospective Bash response patterns. Never attach labels to the policy input."""

from bisect import bisect_right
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
