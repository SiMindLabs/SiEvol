"""Source-neutral evidence for a single session. No inferred reward."""

from dataclasses import dataclass

from .resources import Resource
from .shell_result import ShellResult
from .semantics import MatchKey


@dataclass(frozen=True)
class ToolAction:
    seq: int
    turn: int
    step: int
    call_id: str
    name: str
    arguments_valid: bool
    match: MatchKey | None = None
    test_requested: bool = False
    input_key: bytes | None = None


@dataclass(frozen=True)
class Readback:
    """Digests of the target and a complete observed line sequence."""

    target: bytes
    lines: bytes


@dataclass(frozen=True)
class ToolObservation:
    seq: int
    turn: int
    step: int
    call_id: str
    status: str
    readback: Readback | None = None
    failure_signal: bytes | None = None
    outputs: tuple[Resource, ...] = ()
    shell: ShellResult | None = None
    # Lifecycle evidence stays internal. Never emit runtime handles in reports.
    pending_ref: str | None = None
    terminal: bool = False


def index_execution(events):
    actions = {}
    observations = {}
    for event in events:
        key = (event.turn, event.step, event.call_id)
        if isinstance(event, ToolAction):
            if key in actions or key in observations:
                raise ValueError(f"event {event.seq}: duplicate call")
            actions[key] = event
        else:
            if key in observations:
                raise ValueError(f"event {event.seq}: duplicate result")
            # A result-only log attests to a return, not to a recorded start.
            if event.status in ("not_started", "result_only"):
                if key in actions:
                    raise ValueError(f"event {event.seq}: call already started")
            elif key not in actions:
                raise ValueError(f"event {event.seq}: unmatched result")
            observations[key] = event

    return actions, observations


def project(events):
    actions, observations = index_execution(events)
    unstarted = [
        {"turn": event.turn, "step": event.step, "seq": event.seq}
        for event in observations.values()
        if event.status == "not_started"
    ]
    rows = []
    for key, action in actions.items():
        result = observations.get(key)
        status = result.status if result else "missing"
        rows.append(
            {
                "turn": action.turn,
                "step": action.step,
                "action": {
                    "type": "tool_call",
                    "name": action.name,
                    "seq": action.seq,
                    "arguments_valid_json": action.arguments_valid,
                },
                "observation": {
                    "seq": result.seq if result else None,
                    "status": status,
                },
            }
        )
    return rows, unstarted
