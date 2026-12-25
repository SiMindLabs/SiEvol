"""One model output per decision. Execution evidence is never model input."""

import hashlib
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from .feedback import unreviewed
from .paths import (
    HistoryBoundary,
    adjacent_file_hints,
    analyze_paths,
    delayed_results,
    review_paths,
)
from .recovery import anomaly_rechecks, shell_chains
from .resources import GoalSnapshot
from .semantics import UNMAPPED_TOOL, Attempt, Intent, MatchKey, annotate
from .trace import ToolAction, ToolObservation, index_execution
from .trajectory import SCHEMA, State, Trajectory, Transition, TurnEnd, link_transitions


@dataclass(frozen=True)
class StateRef:
    # The recorded step boundary can precede messages visible to the model.
    step_start_seq: int | None

    def as_dict(self, seq: int) -> State:
        return {
            "before_seq": seq,
            "step_start_seq": self.step_start_seq,
            "messages": [],
            "header_seq": None,
            "tool_count": None,
            "tool_scope": "unknown",
            "training_eligible": False,
            "visibility": "unverified"
            if self.step_start_seq is not None
            else "unknown",
            "snapshot_ref": None,
            "tools_ref": None,
        }


@dataclass(frozen=True)
class Request:
    block: int
    call_id: str
    name: str
    arguments_valid: bool | None  # None for tools with a non-JSON input contract.
    intent: Intent = UNMAPPED_TOOL
    match: MatchKey | None = None
    # Adapter-scoped opaque handle. Only a passive query may carry feedback back.
    operation_ref: str | None = None
    passive_query: bool = False
    declared_goal: GoalSnapshot | None = None
    # Exact input identity, independent of normalized targets and test scopes.
    input_key: bytes | None = None


@dataclass(frozen=True)
class Decision:
    seq: int
    turn: int
    step: int
    state: StateRef
    requests: tuple[Request, ...]
    interrupted: bool
    model_ref: str | None = None
    policy_ref: str | None = None


# A boundary may share the coordinate of the event it precedes.
ExecutionEvent = Decision | ToolAction | ToolObservation | HistoryBoundary | TurnEnd


def build_trajectory(
    lines: Iterable[str],
    *,
    source: str,
    decode: Callable[[Iterator[str]], Iterable[ExecutionEvent]],
) -> Trajectory:
    """Bind a single-pass event decoder to the complete original session."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("missing trajectory source")
    digest = hashlib.sha256()

    def original():
        for line in lines:
            digest.update(line.rstrip("\r\n").encode("utf-8") + b"\n")
            yield line

    stream = original()
    report = project_decisions(decode(stream))
    if next(stream, None) is not None:
        raise ValueError("decoder left unread session data")
    return {"source": source, "trace_id": "sha256:" + digest.hexdigest(), **report}


def _ordered(events: Iterable[ExecutionEvent]) -> Iterator[ExecutionEvent]:
    minimum = 0
    last_boundary = None
    closed = set()
    for event in events:
        if not isinstance(event, ExecutionEvent):
            raise ValueError("unknown execution event")
        seq = event.seq
        if type(seq) is not int or seq < minimum:
            raise ValueError("invalid execution event order")
        if isinstance(event, HistoryBoundary):
            if seq == last_boundary:
                raise ValueError("duplicate history boundary")
            last_boundary = minimum = seq
            yield event
            continue
        minimum = seq + 1
        if type(event.turn) is not int or event.turn < 0:
            raise ValueError(f"event {seq}: invalid turn")
        if event.turn in closed and isinstance(event, (Decision, TurnEnd)):
            raise ValueError(f"event {seq}: turn already ended")
        if isinstance(event, TurnEnd):
            closed.add(event.turn)
        if not isinstance(event, TurnEnd) or event.step is not None:
            if type(event.step) is not int or event.step < 0:
                raise ValueError(f"event {seq}: invalid step")
        if isinstance(event, Decision):
            start = event.state.step_start_seq
            if start is not None and (type(start) is not int or not 0 <= start < seq):
                raise ValueError(f"event {seq}: invalid step boundary")
            last = -1
            for request in event.requests:
                if type(request.block) is not int or request.block <= last:
                    raise ValueError(f"event {seq}: invalid request block order")
                _check_call_id(seq, request.call_id)
                last = request.block
        if isinstance(event, (ToolAction, ToolObservation)):
            _check_call_id(seq, event.call_id)
        yield event


def _check_call_id(seq, call_id):
    if not isinstance(call_id, str) or not call_id.strip():
        raise ValueError(f"event {seq}: missing call ID")


def _prior_attempts(
    previous: Decision | None, current: Decision, starts, results, cuts
):
    """Require a unique target, a matching execution and a result before this step."""
    boundary = current.state.step_start_seq
    if (
        previous is None
        or previous.interrupted
        or previous.state.step_start_seq is None
        or bisect_right(cuts, previous.seq) != bisect_right(cuts, current.seq)
        or previous.turn != current.turn
        or previous.step + 1 != current.step
        or boundary is None
    ):
        return {}
    targets = Counter(r.match.target for r in previous.requests if r.match)
    attempts = {}
    for request in previous.requests:
        match = request.match
        if match is None or match.target is None or targets[match.target] != 1:
            continue
        key = (previous.turn, previous.step, request.call_id)
        start = starts.get(key)
        result = results.get(key)
        if (
            start is not None
            and start.match == match
            and result is not None
            and result.seq < boundary
        ):
            attempts[match.target] = Attempt(
                request.name, request.intent.operation, match, result.seq, result.status
            )
    return attempts


def _request_refs(request, turn, groups):
    """Compare proposals using only this and earlier requests in the turn."""

    def ref(kind, value):
        return groups.setdefault((turn, kind, value), len(groups))

    intent = request.intent
    target = method = None
    if intent.program_key and len(intent.files) == len(intent.parts) == 1:
        file = intent.files[0]
        if file.absolute and intent.parts[0].kind in ("inspect", "modify"):
            target = ref("target", (file.identity, file.access))
            method = ref("method", (intent.program_key, file.rule))
    return dict(
        input_ref=ref("input", (request.name, request.input_key))
        if request.arguments_valid and request.input_key
        else None,
        target_ref=target,
        method_ref=method,
        shell_command=bool(request.match and request.match.is_shell),
    )


def project_decisions(events: Iterable[ExecutionEvent]):
    """Match only explicit request IDs in the same turn and step."""
    decisions = []
    barriers = []
    endings = {}

    def executions():
        for event in _ordered(events):
            if isinstance(event, HistoryBoundary):
                barriers.append(event.seq)
            elif isinstance(event, TurnEnd):
                if decisions and decisions[-1].turn == event.turn:
                    endings[decisions[-1].seq] = event
            elif isinstance(event, Decision):
                decisions.append(event)
            else:
                yield event

    starts, results = index_execution(executions())
    claimed = set()
    for decision in decisions:
        for request in decision.requests:
            key = (decision.turn, decision.step, request.call_id)
            if key in claimed:
                raise ValueError(f"event {decision.seq}: duplicate tool request")
            claimed.add(key)

    # Incomplete exports can contain execution evidence without the model output.
    unmatched = []
    for key in dict.fromkeys((*starts, *results)):
        if key not in claimed:
            start = starts.get(key)
            result = results.get(key)
            barriers.extend(e.seq for e in (start, result) if e)
            unmatched.append(
                {
                    "turn": key[0],
                    "step": key[1],
                    "start_seq": start.seq if start else None,
                    "result_seq": result.seq if result else None,
                    "status": result.status if result else "missing",
                }
            )
    barriers.sort()

    executed = []
    groups = {}
    proposals = {}
    rows: list[Transition] = []
    previous = None
    for decision in decisions:
        actions = []
        observations = []
        prior = _prior_attempts(previous, decision, starts, results, barriers)
        previous = decision
        for request in decision.requests:
            key = (decision.turn, decision.step, request.call_id)
            start = starts.get(key)
            result = results.get(key)
            if any(e.seq <= decision.seq for e in (start, result) if e):
                raise ValueError(f"event {decision.seq}: execution precedes request")
            if start and start.name != request.name:
                raise ValueError(f"event {start.seq}: tool name differs from request")
            match = request.match
            candidate = prior.get(match.target) if match else None
            status = "missing" if start else "no_start_record"
            actions.append(
                {
                    "type": "tool_call",
                    "name": request.name,
                    "block": request.block,
                    "semantics": annotate(
                        request.intent, request.name, match, candidate
                    ),
                    "arguments_valid_json": request.arguments_valid,
                }
            )
            observation = {
                "block": request.block,
                "start_seq": start.seq if start else None,
                "seq": result.seq if result else None,
                "status": result.status if result else status,
            }
            if result and result.shell:
                observation["shell"] = result.shell.evidence
            if (
                match
                and match.is_shell
                and (
                    not result
                    or not result.shell
                    or result.shell.empty
                    or result.shell.evidence.get("clipped_hint")
                )
            ):
                observation["display_incomplete"] = True
            observations.append(observation)
            if (
                start
                and result
                and request.arguments_valid
                and start.arguments_valid
                and request.input_key
                and request.input_key == start.input_key
            ):
                # Use only local equality references. Never serialize input digests.
                identity = (decision.turn, request.name, request.input_key)
                executed.append(
                    dict(
                        result_seq=result.seq,
                        request_ref=groups.setdefault(identity, len(groups)),
                        test_comparable=bool(match and match.test_key is not None),
                        display_incomplete=observation.get("display_incomplete", False),
                    )
                )
        rows.append(
            Transition(
                seq=decision.seq,
                state=decision.state.as_dict(decision.seq),
                action={
                    "type": "tool_calls" if actions else "message",
                    "requests": actions,
                },
                observation=observations,
                next_state=None,
                reward=None,
                done="unknown",
                metadata={
                    "turn": decision.turn,
                    "step": decision.step,
                    "model_ref": decision.model_ref,
                    "policy_ref": decision.policy_ref,
                },
                evidence={
                    "request_refs": [
                        _request_refs(req, decision.turn, proposals)
                        for req in decision.requests
                    ],
                    "declared_tool_indices": [None] * len(actions),
                    "turn_end_seq": None,
                    "turn_end_reason": None,
                },
                quality={
                    "interrupted": decision.interrupted,
                    "execution_complete": all(
                        obs["status"] in ("no_error_reported", "tool_error")
                        for obs in observations
                    )
                    if observations
                    else None,
                },
            )
        )

    link_transitions(rows, barriers, endings)
    delayed = delayed_results(decisions, results, barriers)
    return {
        "schema": SCHEMA,
        "context_replayed": False,
        **unreviewed(),
        "counts": {
            "decisions": len(rows),
            "requests": len(claimed),
            "starts": len(starts),
            "matched_starts": len(claimed.intersection(starts)),
            "unmatched": len(unmatched),
        },
        "transitions": rows,
        "unmatched_execution": unmatched,
        "path_analysis": {
            "executed_requests": executed,
            "delayed_results": delayed,
            "anomaly_rechecks": anomaly_rechecks(
                decisions, rows, starts, barriers, delayed
            ),
            **review_paths(decisions, results, barriers),
            **analyze_paths(decisions, starts, results, barriers),
            "shell_chains": shell_chains(decisions, rows, starts, barriers),
            "file_hint_links": adjacent_file_hints(decisions, rows, starts, results),
        },
    }
